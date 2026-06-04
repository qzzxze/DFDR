import math
import torch
import torch.nn as nn
import einops
import copy
from tqdm import tqdm

try:
    from diffusion_predictor.Predictor_net import SinusoidalPosEmb, EMA
    from diffusion_predictor.Predictor_model import Diffusion
except Exception:
    class SinusoidalPosEmb(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            device = x.device
            half_dim = self.dim // 2
            emb = math.log(10000) / max(half_dim - 1, 1)
            emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
            emb = x[:, None].float() * emb[None, :]
            emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
            if self.dim % 2 == 1:
                emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
            return emb

    class EMA:
        def __init__(self, beta):
            self.beta = beta

        def update_model_average(self, ma_model, current_model):
            with torch.no_grad():
                for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
                    ma_params.data.mul_(self.beta).add_(current_params.data, alpha=1.0 - self.beta)

    class Diffusion(nn.Module):
        def __init__(self, config, state_dim, action_dim, model, **kwargs):
            super().__init__()
            self.config = config
            self.state_dim = state_dim
            self.action_dim = action_dim
            self.model = model
            self.T = int(config.get("T", 100))

        def loss_fn(self, x_tn, xn_pred, mask=None):
            return torch.mean((x_tn - xn_pred) ** 2)

        def loss(self, x, mask=None, t=None, weights=1.0, force_pattern="ambient"):
            b = x.shape[0]
            if t is None:
                t = torch.randint(0, self.T, (b,), device=x.device)
            noise = torch.randn_like(x)
            x_noisy = x + noise
            pred = self.model(x_noisy, t)
            return self.loss_fn(noise, pred, mask=mask)

class MDPCrossAttentionDiffusion(nn.Module):
    """
    MDP-guided cross-attention diffusion model.
    It uses separate query streams for state, action, and reward so the model can
    preserve modality-specific structure before cross-modal interaction.
    """
    def __init__(self, state_dim, action_dim, device, cond_dim=5, embed_dim=128, n_heads=4):
        super(MDPCrossAttentionDiffusion, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.reward_dim = 1
        self.device = device
        self.cond_dim = cond_dim  # context radius H
        self.seq_len = 2 * cond_dim + 1  # centered window length
        self.embed_dim = embed_dim
        
        # 1. Independent Embeddings
        self.emb_s = nn.Sequential(nn.Linear(self.state_dim, embed_dim), nn.Mish())
        self.emb_a = nn.Sequential(nn.Linear(self.action_dim, embed_dim), nn.Mish())
        self.emb_r = nn.Sequential(nn.Linear(self.reward_dim, embed_dim), nn.Mish())
        
        # 2. Time & Positional Encodings
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.Mish(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.pos_emb = nn.Embedding(self.seq_len, embed_dim)
        
        # 3. Local self-attention for modality-specific temporal features.
        # Each stream first models its own history before cross-stream fusion.
        self.self_attn_s = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim*2, batch_first=True)
        self.self_attn_a = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim*2, batch_first=True)
        self.self_attn_r = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim*2, batch_first=True)
        
        # 4. MDP-guided cross-attention for prior-informed fusion.
        # R Flow: Query=R, Key/Value=S,A (Reward is determined by state and action)
        self.cross_attn_r = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.ff_r = nn.Sequential(nn.Linear(embed_dim, embed_dim*2), nn.Mish(), nn.Linear(embed_dim*2, embed_dim))
        self.norm_r = nn.LayerNorm(embed_dim)
        
        # A Flow: Query=A, Key/Value=S (Action is determined by policy given state)
        self.cross_attn_a = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.ff_a = nn.Sequential(nn.Linear(embed_dim, embed_dim*2), nn.Mish(), nn.Linear(embed_dim*2, embed_dim))
        self.norm_a = nn.LayerNorm(embed_dim)
        
        # S Flow: Query=S, Key/Value=S,A (Next state is determined by current state and action)
        self.cross_attn_s = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.ff_s = nn.Sequential(nn.Linear(embed_dim, embed_dim*2), nn.Mish(), nn.Linear(embed_dim*2, embed_dim))
        self.norm_s = nn.LayerNorm(embed_dim)
        
        # 5. Decoupled Output Heads
        self.head_s = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Mish(), nn.Linear(embed_dim, self.state_dim))
        self.head_a = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Mish(), nn.Linear(embed_dim, self.action_dim))
        self.head_r = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Mish(), nn.Linear(embed_dim, self.reward_dim))

    def forward(self, x, time, mask=None):
        batch_size = x.shape[0]
        
        s = x[:, :, :self.state_dim]                   
        a = x[:, :, self.state_dim:self.state_dim+self.action_dim] 
        r = x[:, :, self.state_dim+self.action_dim:]   
        
        # Embed + Pos + Time
        pos = self.pos_emb(torch.arange(self.seq_len, device=self.device)).unsqueeze(0)
        t_emb = self.time_mlp(time).unsqueeze(1)
        
        token_s = self.emb_s(s) + pos + t_emb
        token_a = self.emb_a(a) + pos + t_emb
        token_r = self.emb_r(r) + pos + t_emb
        
        # Local Self-Attention
        feat_s = self.self_attn_s(token_s) # [B, L, E]
        feat_a = self.self_attn_a(token_a)
        feat_r = self.self_attn_r(token_r)
        
        # --- MDP-Guided Cross Attention ---
        
        # R Flow (r queries s and a)
        kv_r = torch.cat([feat_s, feat_a], dim=1) # [B, 2L, E]
        attn_out_r, _ = self.cross_attn_r(query=feat_r, key=kv_r, value=kv_r)
        out_r = self.norm_r(feat_r + attn_out_r)
        out_r = out_r + self.ff_r(out_r)
        
        # A Flow (a queries s)
        kv_a = feat_s # [B, L, E]
        # MultiheadAttention expects query, key, value
        # PyTorch returns (attn_output, attn_output_weights)
        attn_out_a, _ = self.cross_attn_a(query=feat_a, key=kv_a, value=kv_a)
        out_a = self.norm_a(feat_a + attn_out_a)
        out_a = out_a + self.ff_a(out_a)
        
        # S Flow (s queries s and a)
        kv_s = torch.cat([feat_s, feat_a], dim=1) # [B, 2L, E]
        attn_out_s, _ = self.cross_attn_s(query=feat_s, key=kv_s, value=kv_s)
        out_s = self.norm_s(feat_s + attn_out_s)
        out_s = out_s + self.ff_s(out_s)
        
        # --- Prediction ---
        pred_s = self.head_s(out_s)
        pred_a = self.head_a(out_a)
        pred_r = self.head_r(out_r)
        
        output = torch.cat([pred_s, pred_a, pred_r], dim=-1) 
        return output

class MultiHeadAmbientDiffusion(Diffusion):
    """
    Diffusion variant with a decoupled reconstruction loss.
    Dimension-aware weighting keeps action and reward terms from being dominated
    by the higher-dimensional state component.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_type = "l2_decoupled_weighted"
        
    def loss_fn(self, x_tn, xn_pred, mask=None):
        # x_tn and xn_pred both have shape [B, 2H+1, dim]
        obs_dim = self.state_dim
        act_dim = self.action_dim
        
        # Split the transition into state, action, and reward blocks.
        real_s = x_tn[:, :, :obs_dim]
        real_a = x_tn[:, :, obs_dim:obs_dim+act_dim]
        real_r = x_tn[:, :, obs_dim+act_dim:]
        
        pred_s = xn_pred[:, :, :obs_dim]
        pred_a = xn_pred[:, :, obs_dim:obs_dim+act_dim]
        pred_r = xn_pred[:, :, obs_dim+act_dim:]
        
        # Compute independent MSE terms for each modality.
        loss_s = torch.mean((pred_s - real_s) ** 2)
        loss_a = torch.mean((pred_a - real_a) ** 2)
        loss_r = torch.mean((pred_r - real_r) ** 2)
        
        # Weight the per-modality losses so lower-dimensional signals are not
        # drowned out by the state reconstruction term.
        weight_s = 1.0
        weight_a = (obs_dim / act_dim) * 2.0  # about 17/6 * 2 ~= 5.6
        weight_r = (obs_dim / 1.0) * 5.0      # about 17/1 * 5 ~= 85.0
        
        total_loss = (weight_s * loss_s) + (weight_a * loss_a) + (weight_r * loss_r)
        
        return total_loss

class MultiHeadDiffusionInstance(object):
    def __init__(self, state_dim, action_dim, device, config, df_mod="ambient"):
        self.model = MDPCrossAttentionDiffusion(state_dim=state_dim, action_dim=action_dim, device=device, 
                                           cond_dim=config['condition_length'], embed_dim=config['embed_dim']).to(device)
        self.predictor = MultiHeadAmbientDiffusion(config=config, state_dim=state_dim, action_dim=action_dim, model=self.model, df_mod=df_mod,
                                   beta_schedule=config['beta_schedule'], beta_mode=config["beta_training_mode"],
                                   n_timesteps=config['T'], predict_epsilon=config['predict_epsilon']).to(device)
        
        self.predictor_optimizer = torch.optim.Adam(self.predictor.parameters(), lr=config['lr'])
        self.n_timestep = config['T']
        self.step = 0
        self.step_start_ema = config['step_start_ema']
        self.ema = EMA(config['ema_decay'])
        self.ema_model = copy.deepcopy(self.predictor)
        self.update_ema_every = config['update_ema_every']
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.condition_step = config['condition_length']
        self.config = config

    def step_ema(self):
        if self.step < self.step_start_ema:
            return
        self.ema.update_model_average(self.ema_model, self.predictor)

    def train(self, replay_buffer, iterations, batch_size, force_pattern="ambient"):
        for itr in tqdm(range(iterations), desc=f"Training Multi-Head Ambient"):
            # Sample (we use the simple sampling logic directly)
            idxs = torch.randint(self.condition_step, replay_buffer.size - self.condition_step, size=(batch_size,))
            
            sn_list, an_list, rn_list = [], [], []
            for idx in idxs:
                slice_start = idx - self.condition_step
                slice_end = idx + self.condition_step + 1
                sn_list.append(replay_buffer.obs[slice_start:slice_end])
                an_list.append(replay_buffer.actions[slice_start:slice_end])
                rn_list.append(replay_buffer.rewards[slice_start:slice_end])
                
            sn = torch.stack(sn_list, dim=0)
            an = torch.stack(an_list, dim=0)
            rn = torch.stack(rn_list, dim=0)
            
            inputt = torch.cat([sn, an, rn], dim=-1).to(self.device)

            # mask is None for unsupervised training
            total_loss = self.predictor.loss(inputt, mask=None, t=None, weights=1.0, force_pattern=force_pattern)
            
            self.predictor_optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.predictor.parameters(), max_norm=1.0)
            self.predictor_optimizer.step()
            
            if self.step % self.update_ema_every == 0:
                self.step_ema()
            self.step += 1

class MaskedTransitionModel(nn.Module):
    def __init__(self, transition_dim, cond_dim=5, embed_dim=128, n_heads=4, n_layers=2):
        super(MaskedTransitionModel, self).__init__()
        self.transition_dim = transition_dim
        self.cond_dim = cond_dim
        self.seq_len = 2 * cond_dim + 1
        self.input_proj = nn.Sequential(
            nn.Linear(transition_dim * 2, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pos_emb = nn.Embedding(self.seq_len, embed_dim)
        self.output_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, transition_dim)
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, transition_dim))

    def forward(self, x, feature_mask):
        masked_x = x * feature_mask + self.mask_token * (1.0 - feature_mask)
        model_input = torch.cat([masked_x, feature_mask], dim=-1)
        hidden = self.input_proj(model_input)
        pos = self.pos_emb(torch.arange(self.seq_len, device=x.device)).unsqueeze(0)
        hidden = hidden + pos
        hidden = self.encoder(hidden)
        return self.output_head(hidden)

class MaskedModelingInstance(object):
    def __init__(self, state_dim, action_dim, device, config):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.reward_dim = 1
        self.transition_dim = state_dim + action_dim + self.reward_dim
        self.device = device
        self.condition_step = config['condition_length']
        self.mask_ratio = config.get('masked_ratio', 0.3)
        self.step = 0
        self.step_start_ema = config['step_start_ema']
        self.update_ema_every = config['update_ema_every']
        self.ema = EMA(config['ema_decay'])
        self.model = MaskedTransitionModel(
            transition_dim=self.transition_dim,
            cond_dim=self.condition_step,
            embed_dim=config['embed_dim']
        ).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config['lr'])
        self.ema_model = copy.deepcopy(self.model)

    def step_ema(self):
        if self.step < self.step_start_ema:
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def _build_random_feature_mask(self, x):
        random_keep = (torch.rand_like(x) > self.mask_ratio).float()
        all_masked = (random_keep.sum(dim=(1, 2), keepdim=True) == 0).float()
        random_keep = torch.where(
            all_masked.bool(),
            torch.ones_like(random_keep),
            random_keep
        )
        return random_keep

    def train(self, replay_buffer, iterations, batch_size):
        self.model.train()
        for _ in tqdm(range(iterations), desc="Training Masked Modeling"):
            idxs = torch.randint(self.condition_step, replay_buffer.size - self.condition_step, size=(batch_size,))
            sn_list, an_list, rn_list = [], [], []
            for idx in idxs:
                slice_start = idx - self.condition_step
                slice_end = idx + self.condition_step + 1
                sn_list.append(replay_buffer.obs[slice_start:slice_end])
                an_list.append(replay_buffer.actions[slice_start:slice_end])
                rn_list.append(replay_buffer.rewards[slice_start:slice_end])
            sn = torch.stack(sn_list, dim=0)
            an = torch.stack(an_list, dim=0)
            rn = torch.stack(rn_list, dim=0)
            x = torch.cat([sn, an, rn], dim=-1).to(self.device)
            feature_mask = self._build_random_feature_mask(x)
            pred = self.model(x, feature_mask)
            masked_pos = 1.0 - feature_mask
            sq_error = (pred - x) ** 2
            denom = masked_pos.sum().clamp_min(1.0)
            loss = (sq_error * masked_pos).sum() / denom
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            if self.step % self.update_ema_every == 0:
                self.step_ema()
            self.step += 1

    def score_elementwise(self, x, obs_dim, act_dim, cond_idx):
        self.ema_model.eval()
        with torch.no_grad():
            B, L, D = x.shape
            base_mask = torch.ones((B, L, D), device=x.device)
            mask_s = base_mask.clone()
            mask_s[:, cond_idx, :obs_dim] = 0.0
            pred_s = self.ema_model(x, mask_s)
            err_s = torch.mean((pred_s[:, cond_idx, :obs_dim] - x[:, cond_idx, :obs_dim]) ** 2, dim=-1)
            mask_a = base_mask.clone()
            mask_a[:, cond_idx, obs_dim:obs_dim+act_dim] = 0.0
            pred_a = self.ema_model(x, mask_a)
            err_a = torch.mean((pred_a[:, cond_idx, obs_dim:obs_dim+act_dim] - x[:, cond_idx, obs_dim:obs_dim+act_dim]) ** 2, dim=-1)
            mask_r = base_mask.clone()
            mask_r[:, cond_idx, obs_dim+act_dim:] = 0.0
            pred_r = self.ema_model(x, mask_r)
            err_r = torch.mean((pred_r[:, cond_idx, obs_dim+act_dim:] - x[:, cond_idx, obs_dim+act_dim:]) ** 2, dim=-1)
        return err_s, err_a, err_r

class DecoupledMaskedStream(nn.Module):
    def __init__(self, transition_dim, target_dim, cond_dim=5, embed_dim=128, n_heads=4, n_layers=2):
        super(DecoupledMaskedStream, self).__init__()
        self.transition_dim = transition_dim
        self.seq_len = 2 * cond_dim + 1
        self.input_proj = nn.Sequential(
            nn.Linear(transition_dim * 2, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pos_emb = nn.Embedding(self.seq_len, embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, transition_dim))
        self.out_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, target_dim)
        )

    def forward(self, x, feature_mask, cond_idx):
        masked_x = x * feature_mask + self.mask_token * (1.0 - feature_mask)
        h = torch.cat([masked_x, feature_mask], dim=-1)
        h = self.input_proj(h)
        h = h + self.pos_emb(torch.arange(self.seq_len, device=x.device)).unsqueeze(0)
        h = self.encoder(h)
        center = h[:, cond_idx, :]
        return self.out_head(center)

class DecoupledMaskedDynamicsModel(nn.Module):
    def __init__(self, state_dim, action_dim, cond_dim=5, embed_dim=128, n_layers=2, n_heads=4):
        super(DecoupledMaskedDynamicsModel, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.reward_dim = 1
        self.transition_dim = state_dim + action_dim + self.reward_dim
        self.cond_dim = cond_dim
        self.s_stream = DecoupledMaskedStream(
            transition_dim=self.transition_dim,
            target_dim=state_dim,
            cond_dim=cond_dim,
            embed_dim=embed_dim,
            n_layers=n_layers,
            n_heads=n_heads
        )
        self.a_stream = DecoupledMaskedStream(
            transition_dim=self.transition_dim,
            target_dim=action_dim * 2,  # Output mu and log_var for Heteroscedastic NLL
            cond_dim=cond_dim,
            embed_dim=embed_dim,
            n_layers=n_layers,
            n_heads=n_heads
        )
        self.r_stream = DecoupledMaskedStream(
            transition_dim=self.transition_dim,
            target_dim=1,
            cond_dim=cond_dim,
            embed_dim=embed_dim,
            n_layers=n_layers,
            n_heads=n_heads
        )
        self.dynamics_head = nn.Sequential(
            nn.Linear(state_dim + action_dim + 1, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, state_dim)
        )
        self.inverse_dynamics_head = nn.Sequential(
            nn.Linear(state_dim * 2, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, action_dim * 2)  # Output mu and log_var for Heteroscedastic NLL
        )
        self.action_disc_head = nn.Sequential(
            nn.Linear(state_dim + action_dim, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, embed_dim),
            nn.Mish(),
            nn.Linear(embed_dim, 1)
        )

    def forward_s(self, x, feature_mask):
        return self.s_stream(x, feature_mask, self.cond_dim)

    def forward_a(self, x, feature_mask):
        return self.a_stream(x, feature_mask, self.cond_dim)

    def forward_r(self, x, feature_mask):
        return self.r_stream(x, feature_mask, self.cond_dim)

    def forward_dynamics(self, s_t, a_t, r_t):
        return self.dynamics_head(torch.cat([s_t, a_t, r_t], dim=-1))

    def forward_inverse_dynamics(self, s_t, s_next):
        return self.inverse_dynamics_head(torch.cat([s_t, s_next], dim=-1))

    def forward_action_disc(self, s_t, a_t):
        return self.action_disc_head(torch.cat([s_t, a_t], dim=-1)).squeeze(-1)

class DecoupledMaskedDynamicsInstance(object):
    def __init__(self, state_dim, action_dim, device, config):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.reward_dim = 1
        self.transition_dim = state_dim + action_dim + self.reward_dim
        self.device = device
        self.condition_step = config['condition_length']
        self.step = 0
        self.step_start_ema = config['step_start_ema']
        self.update_ema_every = config['update_ema_every']
        self.ema = EMA(config['ema_decay'])
        self.lambda_dyn = config.get('lambda_dyn', 1.0)
        self.lambda_inv_a = config.get('lambda_inv_a', 0.5)
        self.lambda_disc = config.get('lambda_disc', 0.05)
        self.reward_dyn_weight = config.get('reward_dyn_weight', 1.0)
        self.action_dyn_weight = config.get('action_dyn_weight', 0.1)
        self.disc_score_weight = config.get('disc_score_weight', 0.08)
        self.forward_dyn_weight_a = config.get('forward_dyn_weight_a', 0.0)
        self.temporal_smoothness_weight = config.get('temporal_smoothness_weight', 0.0)
        self.use_pvalue_fusion = config.get('use_pvalue_fusion', True)
        self.sensitivity_gate_weight = config.get('sensitivity_gate_weight', 0.0)
        self.sensitivity_delta = config.get('sensitivity_delta', 0.05)
        self.sensitivity_temperature = config.get('sensitivity_temperature', 0.25)
        self.use_true_reward_for_dynamics_train = config.get('use_true_reward_for_dynamics_train', True)
        self.normalize_dyn_score = config.get('normalize_dyn_score', True)
        self.normalize_action_dyn_score = config.get('normalize_action_dyn_score', True)
        self.normalize_disc_score = config.get('normalize_disc_score', True)
        self.weight_s = config.get('weight_s', 1.0)
        self.weight_a = config.get('weight_a', 1.0)
        self.weight_r = config.get('weight_r', 1.0)
        self.model = DecoupledMaskedDynamicsModel(
            state_dim=state_dim,
            action_dim=action_dim,
            cond_dim=self.condition_step,
            embed_dim=config['embed_dim'],
            n_layers=config.get('n_layers', 2),
            n_heads=config.get('n_heads', 4)
        ).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config['lr'])
        self.ema_model = copy.deepcopy(self.model)
        self.disc_loss_fn = nn.BCEWithLogitsLoss()

    def step_ema(self):
        if self.step < self.step_start_ema:
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def _sample_windows(self, replay_buffer, batch_size):
        idxs = torch.randint(self.condition_step, replay_buffer.size - self.condition_step, size=(batch_size,))
        sn_list, an_list, rn_list = [], [], []
        for idx in idxs:
            slice_start = idx - self.condition_step
            slice_end = idx + self.condition_step + 1
            sn_list.append(replay_buffer.obs[slice_start:slice_end])
            an_list.append(replay_buffer.actions[slice_start:slice_end])
            rn_list.append(replay_buffer.rewards[slice_start:slice_end])
        sn = torch.stack(sn_list, dim=0)
        an = torch.stack(an_list, dim=0)
        rn = torch.stack(rn_list, dim=0)
        return torch.cat([sn, an, rn], dim=-1).to(self.device)

    def _make_center_mask(self, x, target):
        mask = torch.ones_like(x)
        c = self.condition_step
        if target == "s":
            mask[:, c, :self.state_dim] = 0.0
        elif target == "a":
            mask[:, c, self.state_dim:self.state_dim+self.action_dim] = 0.0
        else:
            mask[:, c, self.state_dim+self.action_dim:] = 0.0
        return mask

    def train(self, replay_buffer, iterations, batch_size):
        self.model.train()
        c = self.condition_step
        for _ in tqdm(range(iterations), desc="Training Decoupled Masked Dynamics"):
            x = self._sample_windows(replay_buffer, batch_size)
            s_t = x[:, c, :self.state_dim]
            a_t = x[:, c, self.state_dim:self.state_dim+self.action_dim]
            r_t = x[:, c, self.state_dim+self.action_dim:]
            s_next = x[:, c + 1, :self.state_dim]
            mask_s = self._make_center_mask(x, "s")
            mask_a = self._make_center_mask(x, "a")
            mask_r = self._make_center_mask(x, "r")
            pred_s = self.model.forward_s(x, mask_s)
            pred_a = self.model.forward_a(x, mask_a)
            pred_r = self.model.forward_r(x, mask_r)
            dyn_r = r_t if self.use_true_reward_for_dynamics_train else pred_r
            pred_s_next = self.model.forward_dynamics(s_t, a_t, dyn_r)
            pred_a_from_dyn = self.model.forward_inverse_dynamics(s_t, s_next)
            disc_pos_logit = self.model.forward_action_disc(s_t, a_t)
            disc_pos_target = torch.zeros_like(disc_pos_logit)
            loss_disc = self.disc_loss_fn(disc_pos_logit, disc_pos_target)
            if batch_size > 1:
                # Use global uniform random sampling for negative actions
                # instead of batch distance maximization to properly detect uniform noise.
                a_neg = torch.empty_like(a_t).uniform_(-1.0, 1.0)
                disc_neg_logit = self.model.forward_action_disc(s_t, a_neg)
                disc_neg_target = torch.ones_like(disc_neg_logit)
                loss_disc = loss_disc + self.disc_loss_fn(disc_neg_logit, disc_neg_target)
            loss_s = torch.mean((pred_s - s_t) ** 2)
            
            # Heteroscedastic NLL for a_t
            pred_a_mu = pred_a[..., :self.action_dim]
            pred_a_logvar = pred_a[..., self.action_dim:]
            loss_a = torch.mean(0.5 * torch.exp(-pred_a_logvar) * (pred_a_mu - a_t) ** 2 + 0.5 * pred_a_logvar)
            
            loss_r = torch.mean((pred_r - r_t) ** 2)
            loss_dyn = torch.mean((pred_s_next - s_next) ** 2)
            
            # Heteroscedastic NLL for inverse dynamics a_t
            pred_inv_a_mu = pred_a_from_dyn[..., :self.action_dim]
            pred_inv_a_logvar = pred_a_from_dyn[..., self.action_dim:]
            loss_inv_a = torch.mean(0.5 * torch.exp(-pred_inv_a_logvar) * (pred_inv_a_mu - a_t) ** 2 + 0.5 * pred_inv_a_logvar)
            
            total_loss = (self.weight_s * loss_s) + (self.weight_a * loss_a) + (self.weight_r * loss_r) + (self.lambda_dyn * loss_dyn) + (self.lambda_inv_a * loss_inv_a) + (self.lambda_disc * loss_disc)
            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            if self.step % self.update_ema_every == 0:
                self.step_ema()
            self.step += 1

    def score_elementwise(self, x, obs_dim, act_dim, cond_idx):
        self.ema_model.eval()
        with torch.no_grad():
            def tail_prob(v):
                n = v.shape[0]
                order = torch.argsort(v)
                ranks = torch.empty_like(order, dtype=torch.float32)
                ranks[order] = torch.arange(n, device=v.device, dtype=torch.float32)
                cdf = (ranks + 1.0) / (n + 1.0)
                return 1.0 - cdf

            mask_s = torch.ones_like(x)
            mask_s[:, cond_idx, :obs_dim] = 0.0
            pred_s = self.ema_model.forward_s(x, mask_s)
            err_s = torch.mean((pred_s - x[:, cond_idx, :obs_dim]) ** 2, dim=-1)
            mask_a = torch.ones_like(x)
            mask_a[:, cond_idx, obs_dim:obs_dim+act_dim] = 0.0
            pred_a = self.ema_model.forward_a(x, mask_a)
            pred_a_mu = pred_a[..., :act_dim]
            pred_a_logvar = pred_a[..., act_dim:]
            
            # Extract the specific frame for evaluation
            pred_a_mu_cond = pred_a_mu[:, cond_idx, :] if pred_a_mu.dim() == 3 else pred_a_mu
            pred_a_logvar_cond = pred_a_logvar[:, cond_idx, :] if pred_a_logvar.dim() == 3 else pred_a_logvar
            target_a_cond = x[:, cond_idx, obs_dim:obs_dim+act_dim]
            
            err_a = torch.mean(0.5 * torch.exp(-pred_a_logvar_cond) * (pred_a_mu_cond - target_a_cond) ** 2 + 0.5 * pred_a_logvar_cond, dim=-1)
            
            mask_r = torch.ones_like(x)
            mask_r[:, cond_idx, obs_dim+act_dim:] = 0.0
            pred_r = self.ema_model.forward_r(x, mask_r)
            err_r = torch.mean((pred_r - x[:, cond_idx, obs_dim+act_dim:]) ** 2, dim=-1)
            s_t = x[:, cond_idx, :obs_dim]
            a_t = x[:, cond_idx, obs_dim:obs_dim+act_dim]
            s_next_true = x[:, cond_idx + 1, :obs_dim]
            
            a_inv_pred = self.ema_model.forward_inverse_dynamics(s_t, s_next_true)
            pred_inv_a_mu = a_inv_pred[..., :act_dim]
            pred_inv_a_logvar = a_inv_pred[..., act_dim:]
            a_dyn_err = torch.mean(0.5 * torch.exp(-pred_inv_a_logvar) * (pred_inv_a_mu - a_t) ** 2 + 0.5 * pred_inv_a_logvar, dim=-1)
            disc_logit = self.ema_model.forward_action_disc(s_t, a_t)
            s_next_pred = self.ema_model.forward_dynamics(s_t, a_t, pred_r)
            dyn_err = torch.mean((s_next_pred - s_next_true) ** 2, dim=-1)
            
            if getattr(self, 'temporal_smoothness_weight', 0.0) > 0.0:
                a_prev = x[:, cond_idx - 1, obs_dim:obs_dim+act_dim]
                a_next = x[:, cond_idx + 1, obs_dim:obs_dim+act_dim]
                temporal_spike = torch.mean((2 * a_t - a_prev - a_next) ** 2, dim=-1)
            else:
                temporal_spike = None

            eps = 1e-8
            if getattr(self, 'sensitivity_gate_weight', 0.0) > 0.0:
                delta = max(float(self.sensitivity_delta), 1e-4)
                a_perturb = torch.clamp(a_t + delta * torch.randn_like(a_t), -1.0, 1.0)
                s_next_perturb = self.ema_model.forward_dynamics(s_t, a_perturb, pred_r)
                sensitivity = torch.mean((s_next_perturb - s_next_pred) ** 2, dim=-1) / (delta * delta + eps)
                sens_scale = torch.quantile(sensitivity, 0.9)
                sens_norm = sensitivity / (sens_scale + eps)
                gate = sens_norm / (sens_norm + float(self.sensitivity_temperature) + eps)
            else:
                gate = None

            # New: Explicitly use predicted log_var to down-weight uncertain action predictions
            # Instead of just relying on the NLL formula, we explicitly use inverse variance as precision weights
            inv_var_a = torch.exp(-torch.mean(pred_a_logvar_cond, dim=-1))
            inv_var_dyn_a = torch.exp(-torch.mean(pred_inv_a_logvar, dim=-1))
            
            # Normalize precision weights to avoid dominating the score
            w_a = inv_var_a / (torch.quantile(inv_var_a, 0.9) + eps)
            w_dyn_a = inv_var_dyn_a / (torch.quantile(inv_var_dyn_a, 0.9) + eps)

            if self.use_pvalue_fusion:
                # Modulate the terms by precision (confidence)
                err_term = -torch.log(tail_prob(err_a) + eps) * w_a
                dyn_term = -torch.log(tail_prob(a_dyn_err) + eps) * w_dyn_a
                disc_term = -torch.log(tail_prob(torch.relu(disc_logit)) + eps)
                
                score_a = err_term + self.action_dyn_weight * dyn_term + self.disc_score_weight * disc_term
                
                if getattr(self, 'forward_dyn_weight_a', 0.0) > 0.0:
                    fdyn_term = -torch.log(tail_prob(dyn_err) + eps)
                    score_a = score_a + self.forward_dyn_weight_a * fdyn_term
                if temporal_spike is not None:
                    spike_term = -torch.log(tail_prob(temporal_spike) + eps)
                    score_a = score_a + self.temporal_smoothness_weight * spike_term
                if gate is not None:
                    score_a = gate * score_a + (1.0 - gate) * self.sensitivity_gate_weight * score_a
            elif self.normalize_action_dyn_score:
                eps = 1e-8
                a_med = torch.quantile(err_a, 0.5)
                a_high = torch.quantile(err_a, 0.9)
                a_dyn_med = torch.quantile(a_dyn_err, 0.5)
                a_dyn_high = torch.quantile(a_dyn_err, 0.9)
                err_a_norm = (err_a - a_med) / (a_high - a_med + eps)
                a_dyn_norm = (a_dyn_err - a_dyn_med) / (a_dyn_high - a_dyn_med + eps)
                if self.normalize_disc_score:
                    disc_med = torch.quantile(disc_logit, 0.5)
                    disc_high = torch.quantile(disc_logit, 0.9)
                    disc_norm = (disc_logit - disc_med) / (disc_high - disc_med + eps)
                else:
                    disc_norm = disc_logit
                score_a = err_a_norm + self.action_dyn_weight * a_dyn_norm + self.disc_score_weight * torch.relu(disc_norm)
                if getattr(self, 'forward_dyn_weight_a', 0.0) > 0.0:
                    dyn_med_a = torch.quantile(dyn_err, 0.5)
                    dyn_high_a = torch.quantile(dyn_err, 0.9)
                    dyn_err_norm_a = (dyn_err - dyn_med_a) / (dyn_high_a - dyn_med_a + eps)
                    score_a = score_a + self.forward_dyn_weight_a * dyn_err_norm_a
                
                if getattr(self, 'temporal_smoothness_weight', 0.0) > 0.0:
                    spike_med = torch.quantile(temporal_spike, 0.5)
                    spike_high = torch.quantile(temporal_spike, 0.9)
                    spike_norm = (temporal_spike - spike_med) / (spike_high - spike_med + eps)
                    score_a = score_a + self.temporal_smoothness_weight * spike_norm
            else:
                score_a = err_a + self.action_dyn_weight * a_dyn_err + self.disc_score_weight * torch.relu(disc_logit)
                if getattr(self, 'forward_dyn_weight_a', 0.0) > 0.0:
                    score_a = score_a + self.forward_dyn_weight_a * dyn_err
                
                if getattr(self, 'temporal_smoothness_weight', 0.0) > 0.0:
                    score_a = score_a + self.temporal_smoothness_weight * temporal_spike
            if self.normalize_dyn_score:
                eps = 1e-8
                err_med = torch.quantile(err_r, 0.5)
                err_high = torch.quantile(err_r, 0.9)
                dyn_med = torch.quantile(dyn_err, 0.5)
                dyn_high = torch.quantile(dyn_err, 0.9)
                err_r_norm = (err_r - err_med) / (err_high - err_med + eps)
                dyn_err_norm = (dyn_err - dyn_med) / (dyn_high - dyn_med + eps)
                score_r = err_r_norm + self.reward_dyn_weight * dyn_err_norm
            else:
                score_r = err_r + self.reward_dyn_weight * dyn_err
        return err_s, score_a, score_r

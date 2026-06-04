import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TimestepEmbedder(nn.Module):
    """
    Timestep embedding used in DDPM/DiT.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        # t: [B]
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.frequency_embedding_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        t_emb = self.mlp(embedding)
        return t_emb

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_size = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_size),
            nn.GELU(),
            nn.Linear(mlp_hidden_size, hidden_size)
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        # x: [B, L, D]
        # c: [B, D] (conditioned on timestep)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Attention
        norm_x = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        # MLP
        norm_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp(norm_x)
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x

class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class TransitionDiT(nn.Module):
    """
    DiT tailored for RL transitions (S, A, R).
    Instead of patching an image, we treat the sequence of transitions as tokens.
    Input shape: [B, seq_len, transition_dim]
    """
    def __init__(self, transition_dim, seq_len, hidden_size=256, depth=4, num_heads=8):
        super().__init__()
        self.transition_dim = transition_dim
        self.seq_len = seq_len
        
        # Input embedding
        self.x_embedder = nn.Linear(transition_dim, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        
        # Absolute positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, hidden_size), requires_grad=True)
        
        # DiT Blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads) for _ in range(depth)
        ])
        
        # Output layer
        self.final_layer = FinalLayer(hidden_size, transition_dim)
        
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize (and freeze) pos_embed by sin/cos
        pos = torch.arange(self.seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.pos_embed.shape[-1], 2) * (-math.log(10000.0) / self.pos_embed.shape[-1]))
        pe = torch.zeros(self.seq_len, self.pos_embed.shape[-1])
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.pos_embed.data.copy_(pe.unsqueeze(0))

        # Initialize linear layers
        nn.init.normal_(self.x_embedder.weight, std=0.02)
        nn.init.constant_(self.x_embedder.bias, 0)
        
        # Zero-out adaLN modulation layers and final layer
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t):
        """
        x: [B, seq_len, transition_dim] (noisy data)
        t: [B] (timesteps)
        Returns predicted noise (epsilon) or x0: [B, seq_len, transition_dim]
        """
        # Embed x and add positional encoding
        x = self.x_embedder(x) + self.pos_embed  # [B, seq_len, hidden_size]
        
        # Embed timesteps
        c = self.t_embedder(t)  # [B, hidden_size]
        
        # Pass through DiT blocks
        for block in self.blocks:
            x = block(x, c)
            
        # Final layer to predict noise
        x = self.final_layer(x, c)  # [B, seq_len, transition_dim]
        return x

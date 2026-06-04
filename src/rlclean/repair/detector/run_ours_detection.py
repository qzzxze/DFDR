import os
import sys
import argparse
import random
import yaml
import torch
import numpy as np
import pickle
import copy
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for path in [PROJECT_ROOT, SRC_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rlclean.repair.detector.Ours_Predictor_net import MultiHeadDiffusionInstance, MaskedModelingInstance, DecoupledMaskedDynamicsInstance


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> str:
    if device_name == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        return "cpu"
    if device_name == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_name


class SimpleBuffer:
    def __init__(self, data_dict, cond_dim=5, device="cuda"):
        self.device = device
        self.cond_dim = cond_dim
        self.obs = []
        self.actions = []
        self.rewards = []
        self.next_obs = []
        self.terminals = []
        self.mask_s = []
        self.mask_a = []
        self.mask_r = []
        for traj in data_dict["trajectories"]:
            self.obs.append(traj["observations"])
            self.actions.append(traj["actions"])
            self.rewards.append(traj["rewards"])
            self.terminals.append(traj["terminals"])
            if "mask_s" in traj:
                self.mask_s.append(traj["mask_s"])
                self.mask_a.append(traj["mask_a"])
                self.mask_r.append(traj["mask_r"])
            no = np.zeros_like(traj["observations"])
            no[:-1] = traj["observations"][1:]
            no[-1] = traj["observations"][-1]
            self.next_obs.append(no)
        self.obs = torch.FloatTensor(np.concatenate(self.obs, axis=0)).to(device)
        self.actions = torch.FloatTensor(np.concatenate(self.actions, axis=0)).to(device)
        self.rewards = torch.FloatTensor(np.concatenate(self.rewards, axis=0)).reshape(-1, 1).to(device)
        self.next_obs = torch.FloatTensor(np.concatenate(self.next_obs, axis=0)).to(device)
        if len(self.mask_s) > 0:
            self.mask_s = torch.FloatTensor(np.concatenate(self.mask_s, axis=0)).to(device)
            self.mask_a = torch.FloatTensor(np.concatenate(self.mask_a, axis=0)).to(device)
            self.mask_r = torch.FloatTensor(np.concatenate(self.mask_r, axis=0)).to(device)
            self.mask_transition = torch.clamp(self.mask_s + self.mask_a + self.mask_r, 0, 1)
        self.obs_dim = self.obs.shape[-1]
        self.act_dim = self.actions.shape[-1]
        self.size = self.obs.shape[0]
        self.transitions = torch.cat([self.obs, self.actions, self.rewards], dim=-1)

    def sample(self, batch_size, condition_step):
        idxs = np.random.randint(condition_step, self.size - condition_step, size=batch_size)
        sn_list, an_list, rn_list = [], [], []
        for idx in idxs:
            s = idx - condition_step
            e = idx + condition_step + 1
            sn_list.append(self.obs[s:e])
            an_list.append(self.actions[s:e])
            rn_list.append(self.rewards[s:e])
        sn = torch.stack(sn_list, dim=0)
        an = torch.stack(an_list, dim=0)
        rn = torch.stack(rn_list, dim=0)
        return None, sn, None, an, None, rn, None, None, None, None

def _ensure_parent_dir(path):
    if path is None:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

def _resolve_element_zeta(cfg: dict, cli_val):
    if cli_val is not None:
        return float(cli_val), "cli"
    adg_cfg = cfg.get("adg", {})
    if "element_zeta" in adg_cfg:
        return float(adg_cfg["element_zeta"]), "cfg.adg.element_zeta"
    noise_injection = cfg.get("data", {}).get("noise_injection", {})
    if "s_prob" in noise_injection:
        return float(noise_injection["s_prob"]), "cfg.data.noise_injection.s_prob"
    print("Warning: element_zeta not found in config, fallback to 0.112")
    return 0.112, "default"

def build_batch_slices(buffer, start_idx, end_idx):
    sn_list, an_list, rn_list = [], [], []
    for idx in range(start_idx, end_idx):
        slice_start = idx - buffer.cond_dim
        slice_end = idx + buffer.cond_dim + 1
        sn_list.append(buffer.obs[slice_start:slice_end])
        an_list.append(buffer.actions[slice_start:slice_end])
        rn_list.append(buffer.rewards[slice_start:slice_end])
    sn = torch.stack(sn_list, dim=0)
    an = torch.stack(an_list, dim=0)
    rn = torch.stack(rn_list, dim=0)
    return torch.cat([sn, an, rn], dim=-1).to(buffer.device)

def calc_metrics(preds, gts, name):
    TP = torch.sum((preds == 1) & (gts == 1)).item()
    TN = torch.sum((preds == 0) & (gts == 0)).item()
    FP = torch.sum((preds == 1) & (gts == 0)).item()
    FN = torch.sum((preds == 0) & (gts == 1)).item()
    TPR = TP / (TP + FN + 1e-8)
    FPR = FP / (FP + TN + 1e-8)
    FNR = FN / (TP + FN + 1e-8)
    print(f"\n[{name} Detection]")
    print(f"TPR (Recall): {TPR * 100:.2f}% | FPR: {FPR * 100:.2f}% | FNR: {FNR * 100:.2f}%")
    print(f"Confusion Matrix: TP={TP}, TN={TN}, FP={FP}, FN={FN}")
    return {"TPR": TPR, "FPR": FPR, "FNR": FNR, "TP": TP, "TN": TN, "FP": FP, "FN": FN}

def evaluate_scores(all_preds_s, all_preds_a, all_preds_r, all_gts_s, all_gts_a, all_gts_r, element_zeta, save_path=None, meta=None):
    threshold_s = torch.quantile(all_preds_s, 1.0 - element_zeta)
    threshold_a = torch.quantile(all_preds_a, 1.0 - element_zeta)
    threshold_r = torch.quantile(all_preds_r, 1.0 - element_zeta)
    noisy_s = (all_preds_s > threshold_s).float()
    noisy_a = (all_preds_a > threshold_a).float()
    noisy_r = (all_preds_r > threshold_r).float()
    
    if save_path:
        import numpy as np
        _ensure_parent_dir(save_path)
        extra = {}
        if meta:
            for k, v in meta.items():
                extra[f"meta_{k}"] = v
        np.savez(save_path,
                 preds_s=all_preds_s.cpu().numpy(),
                 preds_a=all_preds_a.cpu().numpy(),
                 preds_r=all_preds_r.cpu().numpy(),
                 gts_s=all_gts_s.cpu().numpy(),
                 gts_a=all_gts_a.cpu().numpy(),
                 gts_r=all_gts_r.cpu().numpy(),
                 threshold_s=threshold_s.item(),
                 threshold_a=threshold_a.item(),
                 threshold_r=threshold_r.item(),
                 element_zeta=float(element_zeta),
                 **extra)
        print(f"Saved scores and thresholds to {save_path}")

    print(f"\nTotal Evaluated Transitions: {len(all_gts_s)}")
    print(f"Threshold S (Top {element_zeta*100:.1f}%): {threshold_s.item():.4f}")
    print(f"Threshold A (Top {element_zeta*100:.1f}%): {threshold_a.item():.4f}")
    print(f"Threshold R (Top {element_zeta*100:.1f}%): {threshold_r.item():.4f}")
    metrics_s = calc_metrics(noisy_s, all_gts_s, "State (s)")
    metrics_a = calc_metrics(noisy_a, all_gts_a, "Action (a)")
    metrics_r = calc_metrics(noisy_r, all_gts_r, "Reward (r)")
    min_tpr = min(metrics_s["TPR"], metrics_a["TPR"], metrics_r["TPR"])
    avg_tpr = (metrics_s["TPR"] + metrics_a["TPR"] + metrics_r["TPR"]) / 3.0
    max_fpr = max(metrics_s["FPR"], metrics_a["FPR"], metrics_r["FPR"])
    return {
        "S": metrics_s,
        "A": metrics_a,
        "R": metrics_r,
        "summary": {
            "min_tpr": min_tpr,
            "avg_tpr": avg_tpr,
            "max_fpr": max_fpr
        }
    }

def evaluate_diffusion_detection(detector, buffer, k_a, element_zeta=0.112, batch_size=256, save_path=None, meta=None):
    print(f"\n--- Evaluating Diffusion Detector Performance (k_a={k_a}) ---")
    detector.ema_model.eval()
    all_preds_s, all_preds_a, all_preds_r = [], [], []
    all_gts_s, all_gts_a, all_gts_r = [], [], []
    with torch.no_grad():
        for i in tqdm(range(buffer.cond_dim, buffer.size - buffer.cond_dim, batch_size)):
            batch_end = min(i + batch_size, buffer.size - buffer.cond_dim)
            actual_batch_size = batch_end - i
            input_slice = build_batch_slices(buffer, i, batch_end)
            timesteps = torch.full((actual_batch_size,), k_a, device=buffer.device, dtype=torch.long)
            noise_pred = detector.ema_model.model(input_slice, timesteps)
            center = noise_pred[:, buffer.cond_dim, :]
            pred_s = center[:, :buffer.obs_dim]
            pred_a = center[:, buffer.obs_dim:buffer.obs_dim+buffer.act_dim]
            pred_r = center[:, buffer.obs_dim+buffer.act_dim:]
            all_preds_s.append(torch.mean(pred_s ** 2, dim=-1))
            all_preds_a.append(torch.mean(pred_a ** 2, dim=-1))
            all_preds_r.append(torch.mean(pred_r ** 2, dim=-1))
            all_gts_s.append(buffer.mask_s[i:batch_end].squeeze(-1))
            all_gts_a.append(buffer.mask_a[i:batch_end].squeeze(-1))
            all_gts_r.append(buffer.mask_r[i:batch_end].squeeze(-1))
    all_preds_s = torch.cat(all_preds_s, dim=0)
    all_preds_a = torch.cat(all_preds_a, dim=0)
    all_preds_r = torch.cat(all_preds_r, dim=0)
    all_gts_s = torch.cat(all_gts_s, dim=0)
    all_gts_a = torch.cat(all_gts_a, dim=0)
    all_gts_r = torch.cat(all_gts_r, dim=0)
    return evaluate_scores(all_preds_s, all_preds_a, all_preds_r, all_gts_s, all_gts_a, all_gts_r, element_zeta, save_path=save_path, meta=meta)

def evaluate_masked_detection(detector, buffer, element_zeta=0.112, batch_size=256, save_path=None, meta=None):
    print("\n--- Evaluating Masked Modeling Detector Performance ---")
    all_preds_s, all_preds_a, all_preds_r = [], [], []
    all_gts_s, all_gts_a, all_gts_r = [], [], []
    with torch.no_grad():
        for i in tqdm(range(buffer.cond_dim, buffer.size - buffer.cond_dim, batch_size)):
            batch_end = min(i + batch_size, buffer.size - buffer.cond_dim)
            input_slice = build_batch_slices(buffer, i, batch_end)
            err_s, err_a, err_r = detector.score_elementwise(
                input_slice,
                obs_dim=buffer.obs_dim,
                act_dim=buffer.act_dim,
                cond_idx=buffer.cond_dim
            )
            all_preds_s.append(err_s)
            all_preds_a.append(err_a)
            all_preds_r.append(err_r)
            all_gts_s.append(buffer.mask_s[i:batch_end].squeeze(-1))
            all_gts_a.append(buffer.mask_a[i:batch_end].squeeze(-1))
            all_gts_r.append(buffer.mask_r[i:batch_end].squeeze(-1))
    all_preds_s = torch.cat(all_preds_s, dim=0)
    all_preds_a = torch.cat(all_preds_a, dim=0)
    all_preds_r = torch.cat(all_preds_r, dim=0)
    all_gts_s = torch.cat(all_gts_s, dim=0)
    all_gts_a = torch.cat(all_gts_a, dim=0)
    all_gts_r = torch.cat(all_gts_r, dim=0)
    return evaluate_scores(all_preds_s, all_preds_a, all_preds_r, all_gts_s, all_gts_a, all_gts_r, element_zeta, save_path=save_path, meta=meta)

def evaluate_decoupled_dynamics_detection(detector, buffer, element_zeta=0.112, batch_size=256, save_path=None, meta=None):
    print("\n--- Evaluating Decoupled Masked Dynamics Detector Performance ---")
    all_preds_s, all_preds_a, all_preds_r = [], [], []
    all_gts_s, all_gts_a, all_gts_r = [], [], []
    with torch.no_grad():
        for i in tqdm(range(buffer.cond_dim, buffer.size - buffer.cond_dim, batch_size)):
            batch_end = min(i + batch_size, buffer.size - buffer.cond_dim)
            input_slice = build_batch_slices(buffer, i, batch_end)
            err_s, err_a, err_r = detector.score_elementwise(
                input_slice,
                obs_dim=buffer.obs_dim,
                act_dim=buffer.act_dim,
                cond_idx=buffer.cond_dim
            )
            all_preds_s.append(err_s)
            all_preds_a.append(err_a)
            all_preds_r.append(err_r)
            all_gts_s.append(buffer.mask_s[i:batch_end].squeeze(-1))
            all_gts_a.append(buffer.mask_a[i:batch_end].squeeze(-1))
            all_gts_r.append(buffer.mask_r[i:batch_end].squeeze(-1))
    all_preds_s = torch.cat(all_preds_s, dim=0)
    all_preds_a = torch.cat(all_preds_a, dim=0)
    all_preds_r = torch.cat(all_preds_r, dim=0)
    all_gts_s = torch.cat(all_gts_s, dim=0)
    all_gts_a = torch.cat(all_gts_a, dim=0)
    all_gts_r = torch.cat(all_gts_r, dim=0)
    return evaluate_scores(all_preds_s, all_preds_a, all_preds_r, all_gts_s, all_gts_a, all_gts_r, element_zeta, save_path=save_path, meta=meta)

def run_decoupled_experiment(buffer, cfg, element_zeta, epochs, steps_per_epoch, batch_size, override=None, exp_name="single", save_path=None, meta=None, model_save_path=None):
    adg_cfg = cfg['adg']
    training_cfg = adg_cfg['training']
    effective = {
        "masked_ratio": adg_cfg.get('masked_ratio', 0.3),
        "lambda_dyn": adg_cfg.get('lambda_dyn', 0.2),
        "lambda_inv_a": adg_cfg.get('lambda_inv_a', 0.5),
        "lambda_disc": adg_cfg.get('lambda_disc', 0.05),
        "reward_dyn_weight": adg_cfg.get('reward_dyn_weight', 0.0),
        "action_dyn_weight": adg_cfg.get('action_dyn_weight', 0.1),
        "disc_score_weight": adg_cfg.get('disc_score_weight', 0.08),
        "forward_dyn_weight_a": adg_cfg.get('forward_dyn_weight_a', 0.0),
        "temporal_smoothness_weight": adg_cfg.get('temporal_smoothness_weight', 0.0),
        "use_pvalue_fusion": adg_cfg.get('use_pvalue_fusion', True),
        "sensitivity_gate_weight": adg_cfg.get('sensitivity_gate_weight', 0.0),
        "sensitivity_delta": adg_cfg.get('sensitivity_delta', 0.05),
        "sensitivity_temperature": adg_cfg.get('sensitivity_temperature', 0.25),
        "use_true_reward_for_dynamics_train": adg_cfg.get('use_true_reward_for_dynamics_train', True),
        "normalize_dyn_score": adg_cfg.get('normalize_dyn_score', True),
        "normalize_action_dyn_score": adg_cfg.get('normalize_action_dyn_score', True),
        "normalize_disc_score": adg_cfg.get('normalize_disc_score', True),
        "weight_s": adg_cfg.get('weight_s', 1.0),
        "weight_a": adg_cfg.get('weight_a', 1.0),
        "weight_r": adg_cfg.get('weight_r', 2.0),
        "lr": training_cfg['lr'],
    }
    if override is not None:
        effective.update(override)
    print(f"\n=== Running {exp_name} ===")
    print(
        "Config | "
        f"epochs={epochs}, lr={effective['lr']}, masked_ratio={effective['masked_ratio']}, "
        f"lambda_dyn={effective['lambda_dyn']}, lambda_inv_a={effective['lambda_inv_a']}, lambda_disc={effective['lambda_disc']}, "
        f"action_dyn_weight={effective['action_dyn_weight']}, disc_score_weight={effective['disc_score_weight']}, "
        f"forward_dyn_weight_a={effective['forward_dyn_weight_a']}, temporal_smoothness_weight={effective['temporal_smoothness_weight']}, "
        f"use_pvalue_fusion={effective['use_pvalue_fusion']}, sensitivity_gate_weight={effective['sensitivity_gate_weight']}, "
        f"sensitivity_delta={effective['sensitivity_delta']}, sensitivity_temperature={effective['sensitivity_temperature']}, reward_dyn_weight={effective['reward_dyn_weight']}, "
        f"weight_r={effective['weight_r']}"
    )
    dynamics_config = {
        "condition_length": adg_cfg['cond_dim'],
        "embed_dim": adg_cfg['embed_dim'],
        "n_layers": adg_cfg.get('n_layers', 2),
        "n_heads": adg_cfg.get('n_heads', 4),
        "lr": effective['lr'],
        "step_start_ema": 2000,
        "ema_decay": 0.995,
        "update_ema_every": 10,
        "lambda_dyn": effective['lambda_dyn'],
        "lambda_inv_a": effective['lambda_inv_a'],
        "lambda_disc": effective['lambda_disc'],
        "reward_dyn_weight": effective['reward_dyn_weight'],
        "action_dyn_weight": effective['action_dyn_weight'],
        "disc_score_weight": effective['disc_score_weight'],
        "forward_dyn_weight_a": effective['forward_dyn_weight_a'],
        "temporal_smoothness_weight": effective['temporal_smoothness_weight'],
        "use_pvalue_fusion": effective['use_pvalue_fusion'],
        "sensitivity_gate_weight": effective['sensitivity_gate_weight'],
        "sensitivity_delta": effective['sensitivity_delta'],
        "sensitivity_temperature": effective['sensitivity_temperature'],
        "use_true_reward_for_dynamics_train": effective['use_true_reward_for_dynamics_train'],
        "normalize_dyn_score": effective['normalize_dyn_score'],
        "normalize_action_dyn_score": effective['normalize_action_dyn_score'],
        "normalize_disc_score": effective['normalize_disc_score'],
        "weight_s": effective['weight_s'],
        "weight_a": effective['weight_a'],
        "weight_r": effective['weight_r'],
    }
    detector = DecoupledMaskedDynamicsInstance(buffer.obs_dim, buffer.act_dim, cfg['env']['device'], dynamics_config)
    for ep in range(epochs):
        print(f"Detector Epoch {ep+1}/{epochs}")
        detector.train(buffer, steps_per_epoch, batch_size)
    if model_save_path:
        _ensure_parent_dir(model_save_path)
        torch.save(
            {
                "method": "decoupled_masked_dynamics",
                "model_state_dict": detector.model.state_dict(),
                "ema_model_state_dict": detector.ema_model.state_dict(),
                "config": effective,
            },
            model_save_path,
        )
        print(f"Saved detector checkpoint to {model_save_path}")
    metrics = evaluate_decoupled_dynamics_detection(
        detector,
        buffer,
        element_zeta=element_zeta,
        batch_size=batch_size,
        save_path=save_path,
        meta=meta
    )
    metrics["exp_name"] = exp_name
    metrics["effective"] = effective
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/adg_denoise_independent.yaml')
    parser.add_argument('--method', type=str, default='decoupled_masked_dynamics', choices=['masked_modeling', 'mdp_diffusion', 'decoupled_masked_dynamics'])
    parser.add_argument('--sweep6', action='store_true')
    parser.add_argument('--sweep_action6', action='store_true')
    parser.add_argument('--out_dir', type=str, default='outputs/logs')
    parser.add_argument('--run_id', type=str, default='latest')
    parser.add_argument('--element_zeta', type=float, default=None)
    parser.add_argument('--dataset_path', type=str, default='')
    parser.add_argument('--model_save_path', type=str, default='')
    parser.add_argument('--profile', type=str, default='')
    parser.add_argument('--noise_key', type=str, default='')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    set_global_seed(int(args.seed))
    print(f"Using seed={args.seed}")
    
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    if args.profile and args.noise_key:
        with open(args.profile, 'r') as f:
            pf = yaml.safe_load(f)
        if "profiles" in pf and args.noise_key in pf["profiles"]:
            p = pf["profiles"][args.noise_key]
            cfg.setdefault("data", {})
            cfg["data"].setdefault("noise_injection", {})
            cfg["data"]["dataset_dir"] = p.get("dataset_dir", cfg["data"].get("dataset_dir", "data/raw"))
            cfg["data"]["noise_injection"].update(p.get("noise_injection", {}))
        
    device = resolve_device(cfg['env'].get('device', 'auto'))
    dataset_path = args.dataset_path if args.dataset_path else os.path.join(cfg['data']['dataset_dir'], cfg['data']['corrupted_dataset'])
    
    print(f"Loading corrupted dataset from {dataset_path}...")
    with open(dataset_path, 'rb') as f:
        data = pickle.load(f)
        
    buffer = SimpleBuffer(data, cond_dim=cfg['adg']['cond_dim'], device=device)
    
    adg_config = {
        "beta_schedule": "vp",
        "beta_training_mode": "all",
        "loss_type": "l2_decoupled", # Use decoupled loss
        "T": cfg['adg']['n_timesteps'],
        "tn_v_T": cfg['adg']['k_a'] / cfg['adg']['n_timesteps'],
        "condition_length": cfg['adg']['cond_dim'],
        "embed_dim": cfg['adg']['embed_dim'],
        "attack_element": "transition",
        "repeat_times": 10,
        "predict_epsilon": True,
        "lr": cfg['adg']['training']['lr'],
        "lr_decay": False,
        "gn": 1.0,
        "step_start_ema": 2000,
        "ema_decay": 0.995,
        "update_ema_every": 10,
        "max_timestep": cfg['adg']['training']['steps_per_epoch'] * cfg['adg']['training']['detector_epochs'],
        "gamma": 0.99,
        "tau": 0.005,
        "eta": 1.0,
        "max_q_backup": False,
        "non_markovian_step": 0,
        "T-scheme": "uniform",
        "detect_denoise_steps": cfg['adg']['k_a']
    }

    epochs = cfg['adg']['training']['detector_epochs']
    steps_per_epoch = cfg['adg']['training']['steps_per_epoch']
    batch_size = cfg['adg']['training']['batch_size']

    noise_injection = cfg.get('data', {}).get('noise_injection', {})
    element_zeta, element_zeta_source = _resolve_element_zeta(cfg, args.element_zeta)
    print(f"element_zeta={element_zeta} source={element_zeta_source}")
    os.makedirs(args.out_dir, exist_ok=True)
    meta = {
        "dataset_path": os.path.abspath(dataset_path),
        "config_path": os.path.abspath(args.config),
        "method": args.method,
        "cond_dim": int(cfg["adg"]["cond_dim"]),
        "element_zeta_source": element_zeta_source,
        "noise_type": str(noise_injection.get("noise_type", "")),
        "noise_injection_type": str(noise_injection.get("type", "")),
        "s_prob": float(noise_injection.get("s_prob", -1.0)) if "s_prob" in noise_injection else -1.0,
        "a_prob": float(noise_injection.get("a_prob", -1.0)) if "a_prob" in noise_injection else -1.0,
        "r_prob": float(noise_injection.get("r_prob", -1.0)) if "r_prob" in noise_injection else -1.0,
        "seed": int(args.seed),
    }
    if args.method == "mdp_diffusion":
        print("Initializing Multi-Head Ambient Detector (Ours)...")
        detector_ambient = MultiHeadDiffusionInstance(buffer.obs_dim, buffer.act_dim, device, adg_config, "ambient")
        for ep in range(epochs):
            print(f"Detector Epoch {ep+1}/{epochs}")
            detector_ambient.train(buffer, steps_per_epoch, batch_size, force_pattern="ambient")
        if args.model_save_path:
            _ensure_parent_dir(args.model_save_path)
            torch.save(
                {
                    "method": "mdp_diffusion",
                    "predictor_state_dict": detector_ambient.predictor.state_dict(),
                    "ema_model_state_dict": detector_ambient.ema_model.state_dict(),
                },
                args.model_save_path,
            )
            print(f"Saved detector checkpoint to {args.model_save_path}")
        evaluate_diffusion_detection(
            detector_ambient,
            buffer,
            k_a=cfg['adg']['k_a'],
            element_zeta=element_zeta,
            batch_size=batch_size,
            save_path=os.path.join(args.out_dir, f"{args.run_id}_diffusion_scores.npz"),
            meta=meta
        )
    elif args.method == "masked_modeling":
        print("Initializing Masked Modeling Detector (Ours)...")
        masked_config = {
            "condition_length": cfg['adg']['cond_dim'],
            "embed_dim": cfg['adg']['embed_dim'],
            "lr": cfg['adg']['training']['lr'],
            "step_start_ema": 2000,
            "ema_decay": 0.995,
            "update_ema_every": 10,
            "masked_ratio": cfg['adg'].get('masked_ratio', 0.3),
        }
        detector_masked = MaskedModelingInstance(buffer.obs_dim, buffer.act_dim, device, masked_config)
        for ep in range(epochs):
            print(f"Detector Epoch {ep+1}/{epochs}")
            detector_masked.train(buffer, steps_per_epoch, batch_size)
        if args.model_save_path:
            _ensure_parent_dir(args.model_save_path)
            torch.save(
                {
                    "method": "masked_modeling",
                    "model_state_dict": detector_masked.model.state_dict(),
                    "ema_model_state_dict": detector_masked.ema_model.state_dict(),
                },
                args.model_save_path,
            )
            print(f"Saved detector checkpoint to {args.model_save_path}")
        evaluate_masked_detection(
            detector_masked,
            buffer,
            element_zeta=element_zeta,
            batch_size=batch_size,
            save_path=os.path.join(args.out_dir, f"{args.run_id}_masked_scores.npz"),
            meta=meta
        )
    else:
        if args.sweep_action6:
            sweep_specs = [
                {"exp_name": "action_sweep_1_nodisc_base", "detector_epochs": 30, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.50, "lambda_disc": 0.00, "action_dyn_weight": 0.10, "disc_score_weight": 0.00, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 7e-5},
                {"exp_name": "action_sweep_2_disc_weak", "detector_epochs": 30, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.50, "lambda_disc": 0.02, "action_dyn_weight": 0.10, "disc_score_weight": 0.05, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 7e-5},
                {"exp_name": "action_sweep_3_disc_mid", "detector_epochs": 30, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.50, "lambda_disc": 0.05, "action_dyn_weight": 0.10, "disc_score_weight": 0.08, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 7e-5},
                {"exp_name": "action_sweep_4_disc_high", "detector_epochs": 30, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.50, "lambda_disc": 0.08, "action_dyn_weight": 0.10, "disc_score_weight": 0.12, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 7e-5},
                {"exp_name": "action_sweep_5_inv07_disc_mid", "detector_epochs": 30, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.70, "lambda_disc": 0.05, "action_dyn_weight": 0.12, "disc_score_weight": 0.08, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 7e-5},
                {"exp_name": "action_sweep_6_inv08_nodisc", "detector_epochs": 30, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.80, "lambda_disc": 0.00, "action_dyn_weight": 0.12, "disc_score_weight": 0.00, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 7e-5},
            ]
            all_results = []
            for spec in sweep_specs:
                override = copy.deepcopy(spec)
                run_epochs = int(override.pop("detector_epochs"))
                exp_name = override.pop("exp_name")
                metrics = run_decoupled_experiment(
                    buffer=buffer,
                    cfg=cfg,
                    element_zeta=element_zeta,
                    epochs=run_epochs,
                    steps_per_epoch=steps_per_epoch,
                    batch_size=batch_size,
                    override=override,
                    exp_name=exp_name
                )
                all_results.append(metrics)
            ranked = sorted(
                all_results,
                key=lambda x: (x["A"]["TPR"], x["summary"]["min_tpr"], -x["A"]["FPR"], x["summary"]["avg_tpr"]),
                reverse=True
            )
            print("\n=== Action Sweep6 Ranking (best first) ===")
            for i, item in enumerate(ranked, 1):
                print(
                    f"{i}. {item['exp_name']} | "
                    f"A-TPR={item['A']['TPR']*100:.2f}% A-FPR={item['A']['FPR']*100:.2f}% "
                    f"minTPR={item['summary']['min_tpr']*100:.2f}% avgTPR={item['summary']['avg_tpr']*100:.2f}%"
                )
            best = ranked[0]
            print("\n=== Selected Best Action Config ===")
            print(best["exp_name"])
            print(best["effective"])
        elif args.sweep6:
            sweep_specs = [
                {"exp_name": "sweep_1_balanced", "detector_epochs": 20, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.5, "action_dyn_weight": 0.10, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 1e-4},
                {"exp_name": "sweep_2_high_mask", "detector_epochs": 20, "masked_ratio": 0.50, "lambda_dyn": 0.20, "lambda_inv_a": 0.5, "action_dyn_weight": 0.10, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 1e-4},
                {"exp_name": "sweep_3_low_dyn", "detector_epochs": 20, "masked_ratio": 0.40, "lambda_dyn": 0.10, "lambda_inv_a": 0.5, "action_dyn_weight": 0.10, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 1e-4},
                {"exp_name": "sweep_4_mild_reward_dyn", "detector_epochs": 20, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.5, "action_dyn_weight": 0.10, "reward_dyn_weight": 0.05, "weight_r": 3.0, "lr": 1e-4},
                {"exp_name": "sweep_5_longer_lower_lr", "detector_epochs": 30, "masked_ratio": 0.40, "lambda_dyn": 0.20, "lambda_inv_a": 0.5, "action_dyn_weight": 0.10, "reward_dyn_weight": 0.00, "weight_r": 3.0, "lr": 7e-5},
                {"exp_name": "sweep_6_reward_focus", "detector_epochs": 20, "masked_ratio": 0.45, "lambda_dyn": 0.25, "lambda_inv_a": 0.6, "action_dyn_weight": 0.12, "reward_dyn_weight": 0.05, "weight_r": 4.0, "lr": 1e-4},
            ]
            all_results = []
            for spec in sweep_specs:
                override = copy.deepcopy(spec)
                run_epochs = int(override.pop("detector_epochs"))
                exp_name = override.pop("exp_name")
                metrics = run_decoupled_experiment(
                    buffer=buffer,
                    cfg=cfg,
                    element_zeta=element_zeta,
                    epochs=run_epochs,
                    steps_per_epoch=steps_per_epoch,
                    batch_size=batch_size,
                    override=override,
                    exp_name=exp_name
                )
                all_results.append(metrics)
            ranked = sorted(
                all_results,
                key=lambda x: (x["summary"]["min_tpr"], x["summary"]["avg_tpr"], -x["summary"]["max_fpr"]),
                reverse=True
            )
            print("\n=== Sweep6 Ranking (best first) ===")
            for i, item in enumerate(ranked, 1):
                print(
                    f"{i}. {item['exp_name']} | "
                    f"minTPR={item['summary']['min_tpr']*100:.2f}% "
                    f"avgTPR={item['summary']['avg_tpr']*100:.2f}% "
                    f"maxFPR={item['summary']['max_fpr']*100:.2f}%"
                )
            best = ranked[0]
            print("\n=== Selected Best Config ===")
            print(best["exp_name"])
            print(best["effective"])
        else:
            run_decoupled_experiment(
                buffer=buffer,
                cfg=cfg,
                element_zeta=element_zeta,
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                batch_size=batch_size,
                override=None,
                exp_name="single_decoupled_masked_dynamics",
                save_path=os.path.join(args.out_dir, f"{args.run_id}_decoupled_scores.npz"),
                meta=meta,
                model_save_path=args.model_save_path if args.model_save_path else None,
            )

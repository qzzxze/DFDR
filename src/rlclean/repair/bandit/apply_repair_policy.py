import os
import pickle
import argparse
import numpy as np
import torch
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for path in [PROJECT_ROOT, SRC_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rlclean.repair.bandit.data_utils import load_processed_dataset, flatten_trajectories, load_indices, restore_trajectories_with_repaired
from rlclean.repair.bandit.models import RepairPolicy


def _load_scores(scores_path, n):
    if scores_path is None or (not os.path.exists(scores_path)):
        z = np.zeros((n, 1), dtype=np.float32)
        return z, z, z
    d = np.load(scores_path)
    ps = np.asarray(d["preds_s"], dtype=np.float32).reshape(-1, 1)
    pa = np.asarray(d["preds_a"], dtype=np.float32).reshape(-1, 1)
    pr = np.asarray(d["preds_r"], dtype=np.float32).reshape(-1, 1)
    if len(ps) != n:
        z = np.zeros((n, 1), dtype=np.float32)
        return z, z, z
    def norm(x):
        p90 = np.percentile(x, 90) + 1e-8
        return x / p90
    return norm(ps), norm(pa), norm(pr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--indices", type=str, default="data/clean_subset_indices.npz")
    parser.add_argument("--scores", type=str, default="outputs/logs/latest_decoupled_scores.npz")
    parser.add_argument("--policy", type=str, default="models/repair/repair_policy.pt")
    parser.add_argument("--export-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    raw, trajectories = load_processed_dataset(args.dataset)
    flat = flatten_trajectories(trajectories)
    _, _, idx_payload = load_indices(args.indices)
    n = flat["noisy_obs"].shape[0]

    ps, pa, pr = _load_scores(args.scores, n)
    score = np.concatenate([ps, pa, pr], axis=1).astype(np.float32)
    pm_s = idx_payload.get("pred_mask_s", np.zeros((n,), dtype=np.float32)).reshape(-1, 1)
    pm_a = idx_payload.get("pred_mask_a", np.zeros((n,), dtype=np.float32)).reshape(-1, 1)
    pm_r = idx_payload.get("pred_mask_r", np.zeros((n,), dtype=np.float32)).reshape(-1, 1)
    pred_mask = np.concatenate([pm_s, pm_a, pm_r], axis=1).astype(np.float32)

    s = torch.from_numpy(flat["noisy_obs"]).float()
    a = torch.from_numpy(flat["noisy_act"]).float()
    r = torch.from_numpy(flat["noisy_rew"]).float()
    s2 = torch.from_numpy(flat["noisy_next"]).float()
    sc = torch.from_numpy(score).float()
    pm = torch.from_numpy(pred_mask).float()

    obs_dim = s.shape[1]
    act_dim = a.shape[1]
    device = torch.device(args.device)
    policy = RepairPolicy(obs_dim, act_dim).to(device)
    policy.load_state_dict(torch.load(args.policy, map_location=device))
    policy.eval()

    with torch.no_grad():
        out = policy(s.to(device), a.to(device), r.to(device), s2.to(device), sc.to(device), pm.to(device))
        repaired_s = out["s_hat"].cpu().numpy()
        repaired_a = out["a_hat"].cpu().numpy()
        repaired_r = out["r_hat"].cpu().numpy()

    repaired_traj = restore_trajectories_with_repaired(
        trajectories,
        repaired_s,
        repaired_a,
        repaired_r,
        flat["spans"],
    )
    os.makedirs(os.path.dirname(args.export_path), exist_ok=True)
    payload = {
        "config": raw.get("config", {}),
        "state_std": raw.get("state_std", None),
        "action_std": raw.get("action_std", None),
        "reward_std": raw.get("reward_std", None),
        "trajectories": repaired_traj,
    }
    with open(args.export_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved repaired dataset to {args.export_path}")


if __name__ == "__main__":
    main()

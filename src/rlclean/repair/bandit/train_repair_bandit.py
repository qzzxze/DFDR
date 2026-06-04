import os
import sys
import json
import pickle
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for path in [PROJECT_ROOT, SRC_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rlclean.repair.bandit.data_utils import load_processed_dataset, flatten_trajectories, load_indices, restore_trajectories_with_repaired
from rlclean.repair.bandit.models import DynamicsModel, InverseDynamicsModel, RewardModel, GaussianBehaviorModel, RepairPolicy, mse


def _align_rows(x, n):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.shape[0] == n:
        return x, x.shape[0]
    if x.shape[0] > n:
        return x[:n], n
    pad = np.zeros((n - x.shape[0], x.shape[1]), dtype=np.float32)
    return np.concatenate([x, pad], axis=0), x.shape[0]


def _align_rows_with_offset(x, n, offset):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    y = np.zeros((n, x.shape[1]), dtype=np.float32)
    src_start = max(0, -int(offset))
    dst_start = max(0, int(offset))
    usable = min(x.shape[0] - src_start, n - dst_start)
    if usable > 0:
        y[dst_start:dst_start + usable] = x[src_start:src_start + usable]
    return y


def _load_scores(scores_path, n, offset=0):
    if scores_path is None or (not os.path.exists(scores_path)):
        z = np.zeros((n, 1), dtype=np.float32)
        return z, z, z
    d = np.load(scores_path)
    ps_raw = np.asarray(d["preds_s"], dtype=np.float32).reshape(-1, 1)
    pa_raw = np.asarray(d["preds_a"], dtype=np.float32).reshape(-1, 1)
    pr_raw = np.asarray(d["preds_r"], dtype=np.float32).reshape(-1, 1)

    def norm_raw(x):
        p90 = np.percentile(x, 90) + 1e-8
        return x / p90

    ps = _align_rows_with_offset(norm_raw(ps_raw), n, offset)
    pa = _align_rows_with_offset(norm_raw(pa_raw), n, offset)
    pr = _align_rows_with_offset(norm_raw(pr_raw), n, offset)
    return ps, pa, pr


def _split_indices(idx, val_ratio, seed):
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx, dtype=np.int64)
    perm = rng.permutation(len(idx))
    n_val = int(len(idx) * val_ratio)
    return idx[perm[n_val:]], idx[perm[:n_val]]


def _load_judges(judge_dir, obs_dim, act_dim, device):
    dyn = DynamicsModel(obs_dim, act_dim).to(device)
    idm = InverseDynamicsModel(obs_dim, act_dim).to(device)
    rew = RewardModel(obs_dim, act_dim).to(device)
    beh = GaussianBehaviorModel(obs_dim, act_dim).to(device)
    dyn.load_state_dict(torch.load(os.path.join(judge_dir, "judge_dynamics.pt"), map_location=device))
    idm.load_state_dict(torch.load(os.path.join(judge_dir, "judge_idm.pt"), map_location=device))
    rew.load_state_dict(torch.load(os.path.join(judge_dir, "judge_reward.pt"), map_location=device))
    beh.load_state_dict(torch.load(os.path.join(judge_dir, "judge_behavior.pt"), map_location=device))
    dyn.eval()
    idm.eval()
    rew.eval()
    beh.eval()
    for m in (dyn, idm, rew, beh):
        for p in m.parameters():
            p.requires_grad_(False)
    return dyn, idm, rew, beh


def _compute_loss(batch, policy, judges, lambdas):
    s, a, r, s2, score_sar, mask_sar = batch
    dyn, idm, rew, beh = judges
    out = policy(s, a, r, s2, score_sar, mask_sar)
    sh, ah, rh, s2h = out["s_hat"], out["a_hat"], out["r_hat"], out["s2_hat"]

    l_dyn = mse(dyn(sh, ah), s2h)
    l_idm = mse(idm(sh, s2h), ah)
    l_rew = mse(rew(sh, ah, s2h), rh)
    l_beh = beh.nll(sh, ah)

    edit_s = (sh - s).abs().mean() + (s2h - s2).abs().mean()
    edit_a = (ah - a).abs().mean()
    edit_r = (rh - r).abs().mean()

    clean_prob = 1.0 - mask_sar
    protect_s = (clean_prob[:, 0:1] * (sh - s).abs().mean(dim=1, keepdim=True)).mean()
    protect_a = (clean_prob[:, 1:2] * (ah - a).abs().mean(dim=1, keepdim=True)).mean()
    protect_r = (clean_prob[:, 2:3] * (rh - r).abs().mean(dim=1, keepdim=True)).mean()

    loss = (
        lambdas["dyn"] * l_dyn
        + lambdas["idm"] * l_idm
        + lambdas["rew"] * l_rew
        + lambdas["beh"] * l_beh
        + lambdas["edit_s"] * edit_s
        + lambdas["edit_a"] * edit_a
        + lambdas["edit_r"] * edit_r
        + lambdas["protect_s"] * protect_s
        + lambdas["protect_a"] * protect_a
        + lambdas["protect_r"] * protect_r
    )
    metrics = {
        "loss": loss.item(),
        "dyn": l_dyn.item(),
        "idm": l_idm.item(),
        "rew": l_rew.item(),
        "beh": l_beh.item(),
        "edit_s": edit_s.item(),
        "edit_a": edit_a.item(),
        "protect_s": protect_s.item(),
        "protect_a": protect_a.item(),
    }
    return loss, metrics


def _eval(loader, policy, judges, lambdas, device):
    policy.eval()
    sums = None
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = [x.to(device) for x in batch]
            _, m = _compute_loss(batch, policy, judges, lambdas)
            if sums is None:
                sums = {k: 0.0 for k in m}
            bsz = batch[0].shape[0]
            for k, v in m.items():
                sums[k] += v * bsz
            n += bsz
    return {k: v / max(n, 1) for k, v in sums.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--indices", type=str, default="data/clean_subset_indices.npz")
    parser.add_argument("--scores", type=str, default="outputs/logs/latest_decoupled_scores.npz")
    parser.add_argument("--judge-dir", type=str, default="models/repair")
    parser.add_argument("--outdir", type=str, default="models/repair")
    parser.add_argument("--export-path", type=str, default="data/raw/walker2d-medium-v2_repair_bandit.pkl")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--lambda-dyn", type=float, default=1.0)
    parser.add_argument("--lambda-idm", type=float, default=1.0)
    parser.add_argument("--lambda-rew", type=float, default=0.5)
    parser.add_argument("--lambda-beh", type=float, default=0.2)
    parser.add_argument("--lambda-edit-s", type=float, default=0.05)
    parser.add_argument("--lambda-edit-a", type=float, default=0.05)
    parser.add_argument("--lambda-edit-r", type=float, default=0.05)
    parser.add_argument("--lambda-protect-s", type=float, default=2.0)
    parser.add_argument("--lambda-protect-a", type=float, default=2.0)
    parser.add_argument("--lambda-protect-r", type=float, default=2.0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    raw, trajectories = load_processed_dataset(args.dataset)
    flat = flatten_trajectories(trajectories)
    clean_idx, dirty_idx, idx_payload = load_indices(args.indices)
    n_total = flat["noisy_obs"].shape[0]
    if dirty_idx is None:
        dirty_idx = np.arange(n_total)
    dirty_idx = np.asarray(dirty_idx, dtype=np.int64)
    trn_idx, val_idx = _split_indices(dirty_idx, args.val_ratio, args.seed)

    score_offset = int(idx_payload.get("eval_start", idx_payload.get("cond_dim", 0)))
    ps, pa, pr = _load_scores(args.scores, n_total, offset=score_offset)
    score = np.concatenate([ps, pa, pr], axis=1).astype(np.float32)

    pm_s, _ = _align_rows(idx_payload.get("pred_mask_s", np.zeros((n_total,), dtype=np.float32)), n_total)
    pm_a, _ = _align_rows(idx_payload.get("pred_mask_a", np.zeros((n_total,), dtype=np.float32)), n_total)
    pm_r, _ = _align_rows(idx_payload.get("pred_mask_r", np.zeros((n_total,), dtype=np.float32)), n_total)
    pred_mask = np.concatenate([pm_s, pm_a, pm_r], axis=1).astype(np.float32)

    s = torch.from_numpy(flat["noisy_obs"]).float()
    a = torch.from_numpy(flat["noisy_act"]).float()
    r = torch.from_numpy(flat["noisy_rew"]).float()
    s2 = torch.from_numpy(flat["noisy_next"]).float()
    score_t = torch.from_numpy(score).float()
    pm_t = torch.from_numpy(pred_mask).float()

    trn_ds = TensorDataset(s[trn_idx], a[trn_idx], r[trn_idx], s2[trn_idx], score_t[trn_idx], pm_t[trn_idx])
    val_ds = TensorDataset(s[val_idx], a[val_idx], r[val_idx], s2[val_idx], score_t[val_idx], pm_t[val_idx])
    trn_loader = DataLoader(trn_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    device = torch.device(args.device)
    obs_dim = s.shape[1]
    act_dim = a.shape[1]
    policy = RepairPolicy(obs_dim, act_dim).to(device)

    lambdas = {
        "dyn": args.lambda_dyn,
        "idm": args.lambda_idm,
        "rew": args.lambda_rew,
        "beh": args.lambda_beh,
        "edit_s": args.lambda_edit_s,
        "edit_a": args.lambda_edit_a,
        "edit_r": args.lambda_edit_r,
        "protect_s": args.lambda_protect_s,
        "protect_a": args.lambda_protect_a,
        "protect_r": args.lambda_protect_r,
    }

    policy_path = os.path.join(args.outdir, "repair_policy.pt")
    best = {"loss": float("inf"), "epoch": -1}
    no_improve = 0

    if not args.export_only:
        judges = _load_judges(args.judge_dir, obs_dim, act_dim, device)
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
        for ep in range(1, args.epochs + 1):
            policy.train()
            for batch in trn_loader:
                batch = [x.to(device) for x in batch]
                opt.zero_grad(set_to_none=True)
                loss, _ = _compute_loss(batch, policy, judges, lambdas)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
                opt.step()

            val_m = _eval(val_loader, policy, judges, lambdas, device)
            print(
                f"Epoch {ep:03d} | loss={val_m['loss']:.6f} dyn={val_m['dyn']:.6f} "
                f"idm={val_m['idm']:.6f} rew={val_m['rew']:.6f} beh={val_m['beh']:.6f} "
                f"edit_s={val_m['edit_s']:.6f} edit_a={val_m['edit_a']:.6f} "
                f"protect_s={val_m['protect_s']:.6f} protect_a={val_m['protect_a']:.6f}"
            )
            if val_m["loss"] < (best["loss"] - args.min_delta):
                best = {"loss": val_m["loss"], "epoch": ep}
                no_improve = 0
                torch.save(policy.state_dict(), policy_path)
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping at epoch {ep}, best_epoch={best['epoch']}, best_loss={best['loss']:.6f}")
                    break

    if not os.path.exists(policy_path):
        raise FileNotFoundError(policy_path)

    policy.load_state_dict(torch.load(policy_path, map_location=device))
    policy.eval()
    repaired_s = np.empty_like(flat["noisy_obs"], dtype=np.float32)
    repaired_a = np.empty_like(flat["noisy_act"], dtype=np.float32)
    repaired_r = np.empty_like(flat["noisy_rew"], dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_total, args.batch_size):
            j = min(i + args.batch_size, n_total)
            sb = s[i:j].to(device)
            ab = a[i:j].to(device)
            rb = r[i:j].to(device)
            s2b = s2[i:j].to(device)
            scb = score_t[i:j].to(device)
            pmb = pm_t[i:j].to(device)
            out = policy(sb, ab, rb, s2b, scb, pmb)
            ms = pmb[:, 0:1]
            ma = pmb[:, 1:2]
            mr = pmb[:, 2:3]
            repaired_s[i:j] = (ms * out["s_hat"] + (1.0 - ms) * sb).cpu().numpy()
            repaired_a[i:j] = (ma * out["a_hat"] + (1.0 - ma) * ab).cpu().numpy()
            repaired_r[i:j] = (mr * out["r_hat"] + (1.0 - mr) * rb).cpu().numpy()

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

    meta = {
        "dataset": args.dataset,
        "indices": args.indices,
        "scores": args.scores,
        "judge_dir": args.judge_dir,
        "best": best,
        "export_path": args.export_path,
    }
    with open(os.path.join(args.outdir, "repair_train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Saved repair policy to {args.outdir}, exported repaired dataset to {args.export_path}")


if __name__ == "__main__":
    main()

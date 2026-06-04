import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for path in [PROJECT_ROOT, SRC_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rlclean.repair.bandit.data_utils import load_processed_dataset, flatten_trajectories, load_indices
from rlclean.repair.bandit.models import DynamicsModel, InverseDynamicsModel, RewardModel, GaussianBehaviorModel, mse


def _split_indices(n, val_ratio, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(n * val_ratio)
    val = perm[:n_val]
    trn = perm[n_val:]
    return trn, val


def _eval(models, loader, device):
    dyn, idm, rew, beh = models
    dyn.eval()
    idm.eval()
    rew.eval()
    beh.eval()
    loss_dyn, loss_idm, loss_rew, loss_beh, cnt = 0.0, 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for s, a, r, s2 in loader:
            s, a, r, s2 = s.to(device), a.to(device), r.to(device), s2.to(device)
            l_dyn = mse(dyn(s, a), s2)
            l_idm = mse(idm(s, s2), a)
            l_rew = mse(rew(s, a, s2), r)
            l_beh = beh.nll(s, a)
            b = s.shape[0]
            cnt += b
            loss_dyn += l_dyn.item() * b
            loss_idm += l_idm.item() * b
            loss_rew += l_rew.item() * b
            loss_beh += l_beh.item() * b
    return {
        "dyn_mse": loss_dyn / max(cnt, 1),
        "idm_mse": loss_idm / max(cnt, 1),
        "rew_mse": loss_rew / max(cnt, 1),
        "beh_nll": loss_beh / max(cnt, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--indices", type=str, default="data/clean_subset_indices.npz")
    parser.add_argument("--outdir", type=str, default="models/repair")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    _, trajectories = load_processed_dataset(args.dataset)
    flat = flatten_trajectories(trajectories)
    clean_idx, _, _ = load_indices(args.indices)
    if clean_idx is None:
        clean_idx = np.arange(flat["clean_obs"].shape[0])
    clean_idx = np.asarray(clean_idx, dtype=np.int64)

    s = torch.from_numpy(flat["clean_obs"][clean_idx]).float()
    a = torch.from_numpy(flat["clean_act"][clean_idx]).float()
    r = torch.from_numpy(flat["clean_rew"][clean_idx]).float()
    s2 = torch.from_numpy(flat["clean_next"][clean_idx]).float()

    obs_dim = s.shape[1]
    act_dim = a.shape[1]
    trn_idx, val_idx = _split_indices(len(clean_idx), args.val_ratio, args.seed)

    trn_ds = TensorDataset(s[trn_idx], a[trn_idx], r[trn_idx], s2[trn_idx])
    val_ds = TensorDataset(s[val_idx], a[val_idx], r[val_idx], s2[val_idx])
    trn_loader = DataLoader(trn_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    device = torch.device(args.device)
    dyn = DynamicsModel(obs_dim, act_dim).to(device)
    idm = InverseDynamicsModel(obs_dim, act_dim).to(device)
    rew = RewardModel(obs_dim, act_dim).to(device)
    beh = GaussianBehaviorModel(obs_dim, act_dim).to(device)

    opt_dyn = torch.optim.Adam(dyn.parameters(), lr=args.lr)
    opt_idm = torch.optim.Adam(idm.parameters(), lr=args.lr)
    opt_rew = torch.optim.Adam(rew.parameters(), lr=args.lr)
    opt_beh = torch.optim.Adam(beh.parameters(), lr=args.lr)

    best = {"score": float("inf"), "epoch": -1}
    history = []
    no_improve = 0

    for ep in range(1, args.epochs + 1):
        dyn.train()
        idm.train()
        rew.train()
        beh.train()
        for bs, ba, br, bs2 in trn_loader:
            bs, ba, br, bs2 = bs.to(device), ba.to(device), br.to(device), bs2.to(device)

            opt_dyn.zero_grad(set_to_none=True)
            loss_dyn = mse(dyn(bs, ba), bs2)
            loss_dyn.backward()
            opt_dyn.step()

            opt_idm.zero_grad(set_to_none=True)
            loss_idm = mse(idm(bs, bs2), ba)
            loss_idm.backward()
            opt_idm.step()

            opt_rew.zero_grad(set_to_none=True)
            loss_rew = mse(rew(bs, ba, bs2), br)
            loss_rew.backward()
            opt_rew.step()

            opt_beh.zero_grad(set_to_none=True)
            loss_beh = beh.nll(bs, ba)
            loss_beh.backward()
            opt_beh.step()

        val_metrics = _eval((dyn, idm, rew, beh), val_loader, device)
        score = val_metrics["dyn_mse"] + val_metrics["idm_mse"] + val_metrics["rew_mse"] + 0.1 * val_metrics["beh_nll"]
        row = {"epoch": ep, **val_metrics, "score": score}
        history.append(row)
        print(
            f"Epoch {ep:03d} | dyn={val_metrics['dyn_mse']:.6f} "
            f"idm={val_metrics['idm_mse']:.6f} rew={val_metrics['rew_mse']:.6f} "
            f"beh={val_metrics['beh_nll']:.6f} score={score:.6f}"
        )
        if score < (best["score"] - args.min_delta):
            best = {"score": score, "epoch": ep}
            no_improve = 0
            torch.save(dyn.state_dict(), os.path.join(args.outdir, "judge_dynamics.pt"))
            torch.save(idm.state_dict(), os.path.join(args.outdir, "judge_idm.pt"))
            torch.save(rew.state_dict(), os.path.join(args.outdir, "judge_reward.pt"))
            torch.save(beh.state_dict(), os.path.join(args.outdir, "judge_behavior.pt"))
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {ep}, best_epoch={best['epoch']}, best_score={best['score']:.6f}")
                break

    meta = {
        "dataset": args.dataset,
        "indices": args.indices,
        "obs_dim": int(obs_dim),
        "act_dim": int(act_dim),
        "best": best,
        "history_tail": history[-10:],
    }
    with open(os.path.join(args.outdir, "judge_train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Saved best judges to {args.outdir}, best_epoch={best['epoch']}, best_score={best['score']:.6f}")


if __name__ == "__main__":
    main()

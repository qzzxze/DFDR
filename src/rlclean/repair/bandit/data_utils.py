import pickle
import numpy as np


def _to_2d_reward(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return x


def _derive_next_obs(obs, traj):
    if "clean_next_observations" in traj:
        return np.asarray(traj["clean_next_observations"], dtype=np.float32)
    if "next_observations" in traj:
        return np.asarray(traj["next_observations"], dtype=np.float32)
    no = np.zeros_like(obs, dtype=np.float32)
    no[:-1] = obs[1:]
    no[-1] = obs[-1]
    return no


def load_processed_dataset(dataset_path):
    with open(dataset_path, "rb") as f:
        data = pickle.load(f)
    trajectories = data["trajectories"]
    return data, trajectories


def flatten_trajectories(trajectories):
    clean_obs, clean_act, clean_rew, clean_next = [], [], [], []
    noisy_obs, noisy_act, noisy_rew, noisy_next = [], [], [], []
    mask_s, mask_a, mask_r, terminals = [], [], [], []
    spans = []
    start = 0
    for traj in trajectories:
        co = np.asarray(traj["clean_observations"], dtype=np.float32)
        ca = np.asarray(traj["clean_actions"], dtype=np.float32)
        cr = _to_2d_reward(traj["clean_rewards"])
        cn = _derive_next_obs(co, traj)
        no = np.asarray(traj["observations"], dtype=np.float32)
        na = np.asarray(traj["actions"], dtype=np.float32)
        nr = _to_2d_reward(traj["rewards"])
        nn = _derive_next_obs(no, traj)
        ms = _to_2d_reward(traj["mask_s"])
        ma = _to_2d_reward(traj["mask_a"])
        mr = _to_2d_reward(traj["mask_r"])
        te = _to_2d_reward(traj["terminals"])
        n = co.shape[0]
        end = start + n
        spans.append((start, end))
        start = end
        clean_obs.append(co)
        clean_act.append(ca)
        clean_rew.append(cr)
        clean_next.append(cn)
        noisy_obs.append(no)
        noisy_act.append(na)
        noisy_rew.append(nr)
        noisy_next.append(nn)
        mask_s.append(ms)
        mask_a.append(ma)
        mask_r.append(mr)
        terminals.append(te)
    out = {
        "clean_obs": np.concatenate(clean_obs, axis=0),
        "clean_act": np.concatenate(clean_act, axis=0),
        "clean_rew": np.concatenate(clean_rew, axis=0),
        "clean_next": np.concatenate(clean_next, axis=0),
        "noisy_obs": np.concatenate(noisy_obs, axis=0),
        "noisy_act": np.concatenate(noisy_act, axis=0),
        "noisy_rew": np.concatenate(noisy_rew, axis=0),
        "noisy_next": np.concatenate(noisy_next, axis=0),
        "mask_s": np.concatenate(mask_s, axis=0),
        "mask_a": np.concatenate(mask_a, axis=0),
        "mask_r": np.concatenate(mask_r, axis=0),
        "terminals": np.concatenate(terminals, axis=0),
        "spans": spans,
    }
    return out


def load_indices(indices_path):
    data = np.load(indices_path)
    keys = set(data.files)
    clean = None
    dirty = None
    if "clean_train_indices" in keys:
        clean = data["clean_train_indices"]
    elif "clean_indices" in keys:
        clean = data["clean_indices"]
    if "dirty_denoise_indices" in keys:
        dirty = data["dirty_denoise_indices"]
    elif "dirty_indices" in keys:
        dirty = data["dirty_indices"]
    payload = {k: data[k] for k in data.files}
    return clean, dirty, payload


def restore_trajectories_with_repaired(trajectories, repaired_obs, repaired_act, repaired_rew, spans):
    new_trajs = []
    for traj, (s, e) in zip(trajectories, spans):
        t = dict(traj)
        t["observations"] = repaired_obs[s:e].astype(np.float32)
        t["actions"] = repaired_act[s:e].astype(np.float32)
        rew_src = np.asarray(traj["rewards"])
        rew_new = repaired_rew[s:e]
        if rew_src.ndim == 2:
            rew_new = rew_new.reshape(-1, 1)
        else:
            rew_new = rew_new.reshape(-1)
        t["rewards"] = rew_new.astype(np.float32)
        new_trajs.append(t)
    return new_trajs

import json
import os
import pickle
import numpy as np
from scipy.stats import wasserstein_distance
from typing import Dict, List, Tuple, Any

class ComprehensiveDatasetAudit:
    def __init__(self, clean_path: str, noisy_path: str, cleaned_path: str):
        self.clean_path = clean_path
        self.noisy_path = noisy_path
        self.cleaned_path = cleaned_path
        
        # Load datasets
        print("Loading datasets...")
        self.clean_data = self._load_trajs(self.clean_path)
        self.noisy_data = self._load_trajs(self.noisy_path)
        self.cleaned_data = self._load_trajs(self.cleaned_path)
        
        # Flatten datasets for global metrics
        self.clean_flat = self._flatten(self.clean_data)
        self.noisy_flat = self._flatten(self.noisy_data)
        self.cleaned_flat = self._flatten(self.cleaned_data)

    def _load_trajs(self, path: str) -> List[Dict[str, np.ndarray]]:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        
        if isinstance(obj, dict) and "trajectories" in obj:
            return obj["trajectories"]
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            # Try to infer trajectories from terminals/timeouts
            obs = obj["observations"]
            acts = obj["actions"]
            rews = obj["rewards"]
            terminals = obj.get("terminals", np.zeros(len(obs), dtype=bool))
            timeouts = obj.get("timeouts", np.zeros(len(obs), dtype=bool))
            
            dones = terminals | timeouts
            traj_ends = np.where(dones)[0]
            if len(traj_ends) == 0 or traj_ends[-1] != len(obs) - 1:
                traj_ends = np.append(traj_ends, len(obs) - 1)
            
            trajs = []
            start = 0
            for end in traj_ends:
                end_idx = end + 1
                t = {
                    "observations": obs[start:end_idx],
                    "actions": acts[start:end_idx],
                    "rewards": rews[start:end_idx],
                    "terminals": terminals[start:end_idx],
                    "timeouts": timeouts[start:end_idx],
                }
                trajs.append(t)
                start = end_idx
            return trajs
        raise TypeError(f"Unsupported dataset object type: {type(obj)}")

    def _flatten(self, trajs: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        obs = np.concatenate([t["observations"] for t in trajs], axis=0)
        act = np.concatenate([t["actions"] for t in trajs], axis=0)
        rew = np.concatenate([t["rewards"] for t in trajs], axis=0).reshape(-1)
        terminals = np.concatenate([t.get("terminals", np.zeros(len(t["observations"]))) for t in trajs], axis=0)
        timeouts = np.concatenate([t.get("timeouts", np.zeros(len(t["observations"]))) for t in trajs], axis=0)
        return {
            "observations": obs,
            "actions": act,
            "rewards": rew,
            "terminals": terminals,
            "timeouts": timeouts
        }

    def run_audit(self) -> Dict[str, Any]:
        report = {}
        
        print("Running Sanity & Alignment Check...")
        report['A_sanity'] = self._check_sanity()
        
        print("Calculating Microscopic Error & Gain...")
        report['B_micro_gain'] = self._calculate_micro_error()
        
        print("Calculating Out-of-Bounds & Macroscopic Distribution...")
        report['C_ood_dist'] = self._calculate_ood_and_dist()
        
        print("Calculating Temporal Smoothness...")
        report['D_temporal'] = self._calculate_temporal_smoothness()
        
        print("Calculating Dynamics & Value Consistency...")
        report['E_dynamics_value'] = self._calculate_dynamics_and_value()
        
        return report

    def _check_sanity(self) -> Dict[str, Any]:
        len_c = len(self.clean_flat['observations'])
        len_n = len(self.noisy_flat['observations'])
        len_cl = len(self.cleaned_flat['observations'])
        
        transitions_match = (len_c == len_n == len_cl)
        
        term_c = self.clean_flat['terminals']
        term_cl = self.cleaned_flat['terminals']
        term_match = np.array_equal(term_c, term_cl)
        
        return {
            "transitions_match": bool(transitions_match),
            "sample_count": int(len_cl),
            "terminals_intact": bool(term_match)
        }

    def _calculate_micro_error(self) -> Dict[str, Any]:
        metrics = {}
        for key in ['actions', 'observations', 'rewards']:
            c_data = self.clean_flat[key]
            n_data = self.noisy_flat[key]
            cl_data = self.cleaned_flat[key]
            
            if c_data.shape != n_data.shape or c_data.shape != cl_data.shape:
                print(f"Warning: Shape mismatch for {key}. Clean: {c_data.shape}, Noisy: {n_data.shape}, Cleaned: {cl_data.shape}. Cannot compute MSE directly.")
                min_len = min(len(c_data), len(n_data), len(cl_data))
                c_data, n_data, cl_data = c_data[:min_len], n_data[:min_len], cl_data[:min_len]
                
            mse_n = np.mean((c_data - n_data) ** 2)
            mse_cl = np.mean((c_data - cl_data) ** 2)
            
            gain = (mse_n - mse_cl) / (mse_n + 1e-8)
            
            metrics[f'{key}_mse_noisy'] = float(mse_n)
            metrics[f'{key}_mse_cleaned'] = float(mse_cl)
            metrics[f'{key}_gain'] = float(gain)
            
        return metrics

    def _calculate_ood_and_dist(self) -> Dict[str, Any]:
        c_act = self.clean_flat['actions']
        n_act = self.noisy_flat['actions']
        cl_act = self.cleaned_flat['actions']
        
        # OOD: Assuming physical bounds [-1, 1] as typical in MuJoCo
        # Alternatively, use min/max of clean data
        c_min = np.min(c_act, axis=0)
        c_max = np.max(c_act, axis=0)
        
        def get_ood_ratio(acts):
            # OOD if < c_min - 1e-3 or > c_max + 1e-3
            out = np.any((acts < c_min - 1e-3) | (acts > c_max + 1e-3), axis=1)
            return np.mean(out)
        
        ood_n = get_ood_ratio(n_act)
        ood_cl = get_ood_ratio(cl_act)
        
        # Wasserstein distance (flatten action dims)
        wd = wasserstein_distance(c_act.flatten(), cl_act.flatten())
        
        return {
            "action_ood_ratio_noisy": float(ood_n),
            "action_ood_ratio_cleaned": float(ood_cl),
            "action_wasserstein_dist": float(wd)
        }

    def _calculate_temporal_smoothness(self) -> Dict[str, Any]:
        def get_jerk(trajs):
            jerks = []
            for t in trajs:
                acts = t['actions']
                if len(acts) < 3:
                    continue
                # 2nd order difference: (a_t - a_{t-1}) - (a_{t-1} - a_{t-2}) = a_t - 2a_{t-1} + a_{t-2}
                diff2 = acts[2:] - 2 * acts[1:-1] + acts[:-2]
                jerks.append(np.mean(diff2 ** 2))
            if len(jerks) == 0:
                return 0.0
            return np.mean(jerks)
            
        jerk_c = get_jerk(self.clean_data)
        jerk_n = get_jerk(self.noisy_data)
        jerk_cl = get_jerk(self.cleaned_data)
        
        return {
            "action_jerk_clean": float(jerk_c),
            "action_jerk_noisy": float(jerk_n),
            "action_jerk_cleaned": float(jerk_cl)
        }

    def _calculate_dynamics_and_value(self) -> Dict[str, Any]:
        def get_returns(trajs):
            return [np.sum(t['rewards']) for t in trajs]
            
        ret_c = get_returns(self.clean_data)
        ret_n = get_returns(self.noisy_data)
        ret_cl = get_returns(self.cleaned_data)
        
        mean_ret_c = np.mean(ret_c)
        mean_ret_n = np.mean(ret_n)
        mean_ret_cl = np.mean(ret_cl)
        
        return {
            "mean_episode_return_clean": float(mean_ret_c),
            "mean_episode_return_noisy": float(mean_ret_n),
            "mean_episode_return_cleaned": float(mean_ret_cl)
        }

    def print_report(self, report: Dict[str, Any]):
        print("=" * 60)
        print("        COMPREHENSIVE DATASET AUDIT REPORT        ")
        print("=" * 60)
        
        A = report['A_sanity']
        print("[A] Sanity & Alignment")
        print(f"  - Transitions Match: {A['transitions_match']} ({A['sample_count']} samples)")
        print(f"  - Terminals Intact:  {A['terminals_intact']}")
        print()
        
        B = report['B_micro_gain']
        print("[B] Microscopic Error & Gain")
        print(f"  - Action MSE: {B['actions_mse_cleaned']:.4f} (Noisy: {B['actions_mse_noisy']:.4f}) -> Gain: {B['actions_gain']*100:+.2f}%")
        print(f"  - State MSE:  {B['observations_mse_cleaned']:.4f} (Noisy: {B['observations_mse_noisy']:.4f}) -> Gain: {B['observations_gain']*100:+.2f}%")
        print(f"  - Reward MSE: {B['rewards_mse_cleaned']:.4f} (Noisy: {B['rewards_mse_noisy']:.4f}) -> Gain: {B['rewards_gain']*100:+.2f}%")
        print()
        
        C = report['C_ood_dist']
        print("[C] Out-of-Bounds & Distribution")
        print(f"  - Action OOD Ratio:  {C['action_ood_ratio_cleaned']*100:.2f}% (Noisy: {C['action_ood_ratio_noisy']*100:.2f}%)")
        print(f"  - Action Wasserstein Distance: {C['action_wasserstein_dist']:.4f} (vs Clean GT)")
        print()
        
        D = report['D_temporal']
        print("[D] Temporal Smoothness")
        print(f"  - Action Jerk (2nd Diff): {D['action_jerk_cleaned']:.4f} (Clean GT: {D['action_jerk_clean']:.4f}, Noisy: {D['action_jerk_noisy']:.4f})")
        print()
        
        E = report['E_dynamics_value']
        print("[E] Dynamics & Value Consistency")
        print(f"  - Mean Episode Return: {E['mean_episode_return_cleaned']:.1f} (Clean GT: {E['mean_episode_return_clean']:.1f}, Noisy: {E['mean_episode_return_noisy']:.1f})")
        print("=" * 60)


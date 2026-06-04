import numpy as np
import os
import argparse
import yaml


def _scalar(v):
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            pass
    return v


def validate_cond_dim(npz_data, cli_cond_dim: int):
    if "meta_cond_dim" in npz_data.files:
        ref = int(_scalar(npz_data["meta_cond_dim"]))
        if int(cli_cond_dim) != ref:
            raise ValueError(f"cond_dim mismatch: cli={cli_cond_dim}, detector={ref}")
        return ref
    if "meta_config_path" in npz_data.files:
        cfg_path = str(_scalar(npz_data["meta_config_path"]))
        if cfg_path and os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            ref = int(cfg["adg"]["cond_dim"])
            if int(cli_cond_dim) != ref:
                raise ValueError(f"cond_dim mismatch: cli={cli_cond_dim}, detector={ref}")
            return ref
    return int(cli_cond_dim)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scores_path', type=str, default='outputs/logs/latest_decoupled_scores.npz')
    parser.add_argument('--keep_ratio', type=float, default=0.5, help='Fraction of dataset to keep as absolutely clean')
    parser.add_argument('--save_path', type=str, default='data/clean_subset_indices.npz')
    parser.add_argument('--selection', type=str, default='center', choices=['center', 'window'])
    parser.add_argument('--cond_dim', type=int, default=5)
    parser.add_argument('--denoise_ratio', type=float, default=0.3)
    args = parser.parse_args()

    if not os.path.exists(args.scores_path):
        print(f"Error: Scores file not found at {args.scores_path}")
        print("Please run 'python domain/ours/detector/run_ours_detection.py' first to generate the scores.")
        return

    print(f"Loading scores from {args.scores_path}...")
    data = np.load(args.scores_path)
    meta_payload = {}
    for k in data.files:
        if k.startswith("meta_"):
            meta_payload[k] = data[k]
    element_zeta = float(data["element_zeta"]) if "element_zeta" in data.files else None
    
    preds_s = data['preds_s']
    preds_a = data['preds_a']
    preds_r = data['preds_r']
    
    gts_s = data['gts_s']
    gts_a = data['gts_a']
    gts_r = data['gts_r']
    
    # GT overall: a transition is dirty if ANY of S, A, R is dirty
    gt_dirty_transition = (gts_s == 1) | (gts_a == 1) | (gts_r == 1)

    H = validate_cond_dim(data, int(args.cond_dim))
    if H < 0:
        raise ValueError("cond_dim must be >= 0")
    
    # To find the absolute cleanest transitions, we normalize the scores 
    # to account for different scales between S, A, and R.
    norm_s = preds_s / (np.percentile(preds_s, 90) + 1e-8)
    norm_a = preds_a / (np.percentile(preds_a, 90) + 1e-8)
    norm_r = preds_r / (np.percentile(preds_r, 90) + 1e-8)
    
    # A transition is only as clean as its most anomalous element
    transition_score = np.maximum(np.maximum(norm_s, norm_a), norm_r)
    
    total_samples = len(transition_score)

    if args.selection == "window" and H > 0:
        from numpy.lib.stride_tricks import sliding_window_view
        win = sliding_window_view(transition_score, 2 * H + 1)
        score_for_selection = win.max(axis=1)
        selectable_core_indices = np.arange(H, total_samples - H)
        gt_win = sliding_window_view(gt_dirty_transition.astype(np.uint8), 2 * H + 1)
        gt_for_purity = gt_win.max(axis=1).astype(bool)
    else:
        score_for_selection = transition_score
        selectable_core_indices = np.arange(total_samples)
        gt_for_purity = gt_dirty_transition
    selectable_indices = selectable_core_indices + H
    
    # Evaluate multiple keep_ratios to find the best balance
    ratios_to_test = [0.4, 0.5, 0.6, 0.7]
    if args.keep_ratio not in ratios_to_test:
        ratios_to_test.append(args.keep_ratio)
        ratios_to_test.sort()
        
    print("\n--- Purity Sweep ---")
    for ratio in ratios_to_test:
        threshold = np.percentile(score_for_selection, ratio * 100)
        selected_pos = np.where(score_for_selection <= threshold)[0]
        c_idx = selectable_core_indices[selected_pos]
        center_purity = np.sum(gt_dirty_transition[c_idx] == 0) / len(c_idx)
        if args.selection == "window" and H > 0:
            window_purity = np.sum(gt_for_purity[selected_pos] == 0) / len(c_idx)
            print(
                f"Keep Ratio {ratio*100:.0f}% -> Center Purity: {center_purity*100:.2f}% | "
                f"Window Purity: {window_purity*100:.2f}% | Clean Samples: {len(c_idx)}"
            )
        else:
            print(f"Keep Ratio {ratio*100:.0f}% -> Purity: {center_purity*100:.2f}% | Clean Samples: {len(c_idx)}")
    
    print(f"\n--- Final Selection (Keep Ratio: {args.keep_ratio*100:.0f}%) ---")
    strict_threshold = np.percentile(score_for_selection, args.keep_ratio * 100)
    selected_pos = np.where(score_for_selection <= strict_threshold)[0]
    clean_core_indices = selectable_core_indices[selected_pos]
    dirty_core_indices = np.setdiff1d(selectable_core_indices, clean_core_indices, assume_unique=False)
    clean_indices = clean_core_indices + H
    dirty_indices = dirty_core_indices + H
    
    print(f"Total transitions evaluated: {total_samples}")
    print(f"Selected {len(clean_indices)} samples.")
    
    truly_clean_in_subset = np.sum(gt_dirty_transition[clean_core_indices] == 0)
    leaked_anomalies = np.sum(gt_dirty_transition[clean_core_indices] == 1)
    center_purity = truly_clean_in_subset / len(clean_indices)
    
    print(f"Truly Clean: {truly_clean_in_subset}")
    print(f"Leaked Anomalies (False Negatives): {leaked_anomalies}")
    print(f"Center Purity: {center_purity * 100:.2f}%")
    if args.selection == "window" and H > 0:
        window_purity = np.sum(gt_for_purity[selected_pos] == 0) / len(clean_indices)
        print(f"Window Purity: {window_purity * 100:.2f}%")
    
    truly_dirty_in_dirty_subset = np.sum(gt_dirty_transition[dirty_core_indices] == 1)
    clean_thrown_away = np.sum(gt_dirty_transition[dirty_core_indices] == 0)
    
    print(f"\n--- Dirty Subset (Needs Denoising) ---")
    print(f"Size: {len(dirty_indices)} samples")
    print(f"Truly Dirty Caught: {truly_dirty_in_dirty_subset}")
    print(f"Clean Thrown Away (False Positives): {clean_thrown_away}")
    
    print(f"\n--- Denoise Subset (Operational) ---")
    denoise_threshold = np.percentile(score_for_selection, (1.0 - args.denoise_ratio) * 100)
    denoise_pos = np.where(score_for_selection > denoise_threshold)[0]
    denoise_core_indices = selectable_core_indices[denoise_pos]
    denoise_indices = denoise_core_indices + H
    print(f"Denoise Samples: {len(denoise_indices)}")
    op_truly_dirty = np.sum(gt_dirty_transition[denoise_core_indices] == 1)
    op_clean_in_denoise = np.sum(gt_dirty_transition[denoise_core_indices] == 0)
    print(f"Operational Dirty Caught: {op_truly_dirty}")
    print(f"Operational Clean Included: {op_clean_in_denoise}")

    # Save indices and the element-wise masks for the dirty subset
    # The element-wise masks will tell the DDPM *which* elements to resample!
    save_dir = os.path.dirname(os.path.abspath(args.save_path))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # For the dirty subset, we also want to save our PREDICTED masks (not GT masks)
    # We use the standard element_zeta threshold for this (e.g. top 11.2% are noisy)
    # Wait, the thresholds are saved in the npz file!
    thresh_s = data['threshold_s']
    thresh_a = data['threshold_a']
    thresh_r = data['threshold_r']
    
    pred_mask_s_core = (preds_s > thresh_s).astype(np.float32)
    pred_mask_a_core = (preds_a > thresh_a).astype(np.float32)
    pred_mask_r_core = (preds_r > thresh_r).astype(np.float32)
    full_len = total_samples + 2 * H
    pred_mask_s = np.zeros((full_len,), dtype=np.float32)
    pred_mask_a = np.zeros((full_len,), dtype=np.float32)
    pred_mask_r = np.zeros((full_len,), dtype=np.float32)
    pred_mask_s[H:H + total_samples] = pred_mask_s_core
    pred_mask_a[H:H + total_samples] = pred_mask_a_core
    pred_mask_r[H:H + total_samples] = pred_mask_r_core
    
    np.savez(args.save_path, 
             clean_indices=clean_indices, 
             dirty_indices=dirty_indices,
             clean_train_indices=clean_indices,
             dirty_denoise_indices=denoise_indices,
             pred_mask_s=pred_mask_s,
             pred_mask_a=pred_mask_a,
             pred_mask_r=pred_mask_r,
             element_zeta=element_zeta if element_zeta is not None else -1.0,
             selection=args.selection,
             cond_dim=H,
             denoise_ratio=args.denoise_ratio,
             eval_start=H,
             eval_end=H + total_samples - 1,
             **meta_payload)
             
    print(f"\nSaved indices and predicted masks to {args.save_path}")

if __name__ == "__main__":
    main()

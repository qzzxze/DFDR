# DRDF Command Templates

This file keeps only generic command templates. It intentionally avoids dataset-specific batch loops, personal environment names, `nohup`, and fixed GPU IDs.

## 1. Detector Training And Scoring

```bash
python src/rlclean/repair/detector/run_ours_detection.py \
  --config <DETECTOR_CONFIG> \
  --method decoupled_masked_dynamics \
  --dataset_path <NOISY_DATASET_PKL> \
  --element_zeta <ELEMENT_ZETA> \
  --out_dir <DETECTOR_OUT_DIR> \
  --run_id <RUN_ID> \
  --model_save_path <DETECTOR_CKPT_PATH> \
  --seed <SEED>
```

Inputs:

- `<DETECTOR_CONFIG>`: for example `configs/detector_halfcheetah.yaml`
- `<NOISY_DATASET_PKL>`: prepared noisy dataset `.pkl`

Outputs:

- score npz
- detector checkpoint

## 2. Clean / Repair Subset Splitting

```bash
python src/rlclean/repair/detector/filter_and_check.py \
  --scores_path <SCORES_NPZ> \
  --keep_ratio <KEEP_RATIO> \
  --selection <SELECTION_MODE> \
  --cond_dim <COND_DIM> \
  --denoise_ratio <DENOISE_RATIO> \
  --save_path <INDICES_NPZ>
```

Outputs:

- clean indices
- repair indices
- predicted element masks

## 3. Judge Training

```bash
python src/rlclean/repair/bandit/train_judges.py \
  --dataset <NOISY_DATASET_PKL> \
  --indices <INDICES_NPZ> \
  --outdir <JUDGE_DIR> \
  --epochs <EPOCHS> \
  --batch-size <BATCH_SIZE> \
  --lr <LR> \
  --val-ratio <VAL_RATIO> \
  --seed <SEED> \
  --device <DEVICE>
```

Outputs:

- `judge_dynamics.pt`
- `judge_idm.pt`
- `judge_reward.pt`
- `judge_behavior.pt`

## 4. Repair Policy Training And Cleaned Dataset Export

```bash
python src/rlclean/repair/bandit/train_repair_bandit.py \
  --dataset <NOISY_DATASET_PKL> \
  --indices <INDICES_NPZ> \
  --scores <SCORES_NPZ> \
  --judge-dir <JUDGE_DIR> \
  --outdir <REPAIR_OUT_DIR> \
  --export-path <CLEANED_DATASET_PKL> \
  --epochs <EPOCHS> \
  --batch-size <BATCH_SIZE> \
  --lr <LR> \
  --val-ratio <VAL_RATIO> \
  --seed <SEED> \
  --device <DEVICE>
```

If you only want to export a cleaned dataset with a pre-trained policy:

```bash
python src/rlclean/repair/bandit/apply_repair_policy.py \
  --dataset <NOISY_DATASET_PKL> \
  --indices <INDICES_NPZ> \
  --scores <SCORES_NPZ> \
  --policy <REPAIR_POLICY_CKPT> \
  --export-path <CLEANED_DATASET_PKL> \
  --device <DEVICE>
```

## 5. Cleaned Dataset Audit

```bash
python scripts/run_dataset_audit.py \
  --clean <CLEAN_GT_PKL> \
  --noisy <NOISY_DATASET_PKL> \
  --cleaned <CLEANED_DATASET_PKL> \
  --output <AUDIT_OUT_DIR>
```

Outputs:

- `audit_report_*.json`

## Suggested Placeholders

- `<DEVICE>`: `cuda` / `cpu` / `mps`
- `<ELEMENT_ZETA>`: element-wise anomaly ratio threshold
- `<KEEP_RATIO>`: fraction kept as the clean subset
- `<DENOISE_RATIO>`: fraction sent to the repair subset
- `<SELECTION_MODE>`: `center` or `window`

## Recommended Order

1. detector training and scoring
2. subset filtering
3. judge training
4. repair policy training / cleaned dataset export
5. dataset audit

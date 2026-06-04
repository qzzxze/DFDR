# DRDF

`DRDF` is the open-source release of the core data-cleaning pipeline used in our paper workflow. The repository focuses on the practical path from anomaly detection over noisy offline RL datasets to subset filtering, judge training, repair policy learning, cleaned dataset export, and final dataset auditing.

## Scope

Included:

- detector training and element-wise scoring
- clean / repair subset selection
- judge training
- repair policy training and cleaned dataset export
- cleaned dataset auditing

Not included:

- downstream offline RL policy training
- paper drafts, experiment logs, and plotting scripts
- ablation-only scripts
- builders that generate noisy data directly from raw datasets

## Expected Input

This repository starts from a **prepared noisy dataset `.pkl` file**. Each dataset file is expected to provide the following fields:

- `trajectories`
- `clean_observations`
- `clean_actions`
- `clean_rewards`
- `observations`
- `actions`
- `rewards`
- `mask_s`
- `mask_a`
- `mask_r`
- `terminals`

In other words, `DRDF` covers the core filtering-to-cleaning workflow rather than the data corruption generation stage.

## Repository Layout

```text
DRDF/
├── README.md
├── COMMANDS.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── detector_minimal.yaml
│   ├── detector_halfcheetah.yaml
│   └── detector_walker2d.yaml
├── scripts/
│   └── run_dataset_audit.py
└── src/
    └── rlclean/
        ├── repair/
        │   ├── detector/
        │   └── bandit/
        └── pipeline/
            └── validation/
```

## Pipeline Overview

1. Train a detector on the noisy dataset and produce element-wise anomaly scores.
2. Split the dataset into clean and repair subsets based on the scores, and export predicted masks.
3. Train judges on the clean subset.
4. Train a repair policy with the noisy dataset, detector scores, and predicted masks.
5. Export the cleaned dataset.
6. Audit the clean, noisy, and cleaned datasets together.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Or install the package in editable mode:

```bash
pip install -e .
```

Then follow the generic command templates in `COMMANDS.md`:

1. detector training and scoring
2. subset filtering
3. judge training
4. repair policy training and cleaned dataset export
5. dataset audit

## Configs

- `configs/detector_minimal.yaml`: minimal detector example
- `configs/detector_halfcheetah.yaml`: example for `halfcheetah`
- `configs/detector_walker2d.yaml`: example for `walker2d`

If you run without CUDA, set `env.device` to `auto` or `cpu`. The detector entry script also falls back automatically when CUDA is unavailable.

## Outputs

Typical artifacts include:

- detector scores: `*.npz`
- clean / repair indices: `*.npz`
- judge checkpoints: `judge_*.pt`
- repair policy checkpoint: `repair_policy.pt`
- cleaned dataset: `*.pkl`
- audit report: `audit_report_*.json`

## Notes

- The internal Python package name remains `rlclean` to avoid unnecessary import churn.
- This repository is intended to be the minimal public release for reproducing the paper's dataset processing pipeline.

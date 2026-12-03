# Reproduction workflows

## Independent-fold v2

All nine full folds completed eight stages. Each command starts from scratch in a unique `runs/independent/foldXX/<run-id>/` directory. No warm start, shared Gate, scaler or fitted cache is used. Shared raw data is read-only.

```bash
python -m pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES=0 python scripts/train_fold.py 0
CUDA_VISIBLE_DEVICES=1 python scripts/train_fold.py 1
python scripts/train_fold.py 0 --dry-run
```

A small `--smoke` option checks wiring only. Full runs use train/validation/test lengths 2016/252/252; fold `f` starts at index `60 + 252*f`. All folds use identical hyperparameters, upstream seed 20261130 and conditional-stage seed 20261201. The manifest records exact arguments, source/data hashes, environment, dates and stage completion.

Stages: Market → 128 scenarios → risk-budget teacher → Direct V3 BC → on-policy BC → local Gate / Rolling FM / NFT → fresh-process replay → baselines. NFT continuation uses Gate B and complete training-only branches. All nine archived current runs passed fresh-process daily replay and date coverage checks.

## Restore completed runs

Download `fintailflow-independent-folds-v0.2.0.tar.gz` and `SHA256SUMS` from the v0.2.0 Release. Verify the checksum, then extract at the repository root; entries are under `runs/independent/`. Prepare the data described in `data/README.md`.

```bash
sha256sum -c SHA256SUMS --ignore-missing
tar -xzf fintailflow-independent-folds-v0.2.0.tar.gz
PYTHONPATH=src python scripts/evaluate_fold.py runs/independent/fold00/<run-id> --data data/etf10_daily_returns.csv
PYTHONPATH=src python scripts/summarize_results.py
```

The data SHA is checked against the original run manifest. Old absolute paths remain in original metadata for provenance; the replay entry point accepts relocated data. Relative artifact hashes and Release checksums preserve the original weights.

## Sampling-seed appendix

All nine folds have a five-offset sampling experiment with single and mean128 execution. The summary is `results/independent/supplementary_sampling_seeds.csv`; raw comparison summaries and observed configuration are under each fold's `sampling_seeds/`. These experiments keep training checkpoints fixed.

## Multimodal research branch

Only the maintained fold00 multimodal v2/SFT experiment and its historical initialization dependencies remain. To restore its binary assets, extract `fintailflow-multimodal-dependencies-v0.2.0.tar.gz` at the repository root, prepare the historical data snapshot, then run:

```bash
python scripts/manage_artifacts.py restore-links
python scripts/manage_artifacts.py verify
```

`scripts/run_cpre_multimodal.py`, `run_multimodal_sft.py`, `evaluate_multimodal_seeds.py` and the diagnostic scripts remain. The imported historical C-pre helper modules are retained for this dependency; they are not the current training interface. Four-fold legacy launchers and obsolete Fold0 Gate training entry points were removed.

Optional diagnostic plots require `python -m pip install matplotlib`.

## Validation

```bash
PYTHONPATH=src python -m pytest tests
```

The suite passed 60 tests after the cleanup. `results/independent/verification.json` records verification of all nine completed runs. Hardware and library changes may affect numerical precision; fixed seeds alone do not guarantee cross-platform bit equality.

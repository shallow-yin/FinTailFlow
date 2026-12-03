# Independent-fold v2 results

Nine completed non-smoke runs, folds 00–08. Each fold uses 2016 training, 252 validation and 252 test dates with a 60-day history window. The `fold_manifest.csv` identifies the exact source run.

`summary_by_fold.csv` contains 72 rows: 9 folds × 8 distinct methods. `summary_mean.csv` is the arithmetic mean of fold metrics, not pooled or concatenated portfolio performance. Net returns include 10 bps one-sided turnover costs.

Each fold directory preserves original daily results, summaries, training histories, reward audits and manifest/configuration evidence. `verification.json` records exact fresh-process replay, date coverage, NFT training-boundary checks and display-label mapping.

The raw baseline emits both Direct V3 BC and Direct V3 NFT, although both are the same on-policy BC state with NFT iteration zero. The duplicate is excluded from the main table; the retained display label is `On-policy Direct V3 BC`. Original files are unchanged.

Rebuild with `PYTHONPATH=src python scripts/summarize_results.py` after restoring the nine run bundles. The supplementary sampling-seed table contains five seed offsets per fold, four arms and single/mean128 execution. It is a fixed-checkpoint sampling study, not independent training-seed replication; it does not change the main table.

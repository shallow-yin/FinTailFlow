# Historical note

This document is retained as research history. Current commands and results are in the root README and docs/WORKFLOWS.md; paths or instructions below may refer to removed legacy artifacts.

# C-pre: historical folds 0/1/4/8 versus rebuilt folds 2/3/5/6/7

Source of truth: `artifacts/cpre_all_folds/README.md`,
`annualized_by_fold.csv`, `combined_summary_mean.csv`,
`excess_vs_equal_by_fold.csv`, and the per-fold C-pre and baseline CSVs.
All returns below are annualized **net** returns on 252-day development-test
windows. The groups contain different dates, so their difference is not a
controlled training ablation.

| Group | Folds | C-pre | Equal Weight | C-pre minus Equal | C-pre wins vs Equal |
| --- | --- | ---: | ---: | ---: | ---: |
| archived | 0/1/4/8 | 13.42% | 8.29% | +5.13 pp | 4/4 |
| rebuilt | 2/3/5/6/7 | 3.62% | 4.65% | -1.02 pp | 1/5 |
| all | 0–8 | 7.98% | 6.27% | +1.71 pp | 5/9 |

The raw group gap is 9.80 pp. Equal Weight itself differs by 3.65 pp between
these date sets. The remaining 6.15 pp gap in C-pre excess return means market
conditions alone, as represented by Equal Weight, do not explain the result.
Fold 5 is an especially weak period: C-pre -14.18%, Equal Weight -9.47%, EWMA
Teacher -7.14%. Folds 2, 3, and 6 also trail Equal Weight. The original four
folds therefore overstated the method's consistency: the nine-fold result is
5/9 wins, and its mean +1.71 pp excess is descriptive, not a significance
claim.

## Protocol and provenance checks

- The archived 0/1/4/8 C-pre checkpoint SHA256s match the recorded values in
  `artifacts/cpre_continue/foldXX/provenance.json`. Replaying their original
  single-sample daily path reproduces dates, gross return, cost, net return,
  and turnover with maximum absolute differences below 1e-9. The historical
  evaluation rows are thus reproducible from the archived weights.
- Rebuilt folds 2/3/5/6/7 were trained later because their original artifacts
  did not exist. They were re-evaluated with `sample_plans_conditional`, matching
  the archived evaluation path. Comparing the first training-script summary
  with the conditional re-evaluation changes C-pre annualized return by less
  than 0.35 pp in each of those five folds. This path correction does not
  account for the 9.80 pp group gap.
- Saved configs use the same seed (20261201), 2016 training days, 252 test
  days, two NFT iterations, eight NFT candidates, 20-day branch, and 10 bps
  cost. Fold 0 alone used 32 proposal/scoring scenarios and omitted an explicit
  `train_start` (the historical script default was 60); folds 1–8 used 64 and
  explicit rolling offsets. Report fold 0 separately in strict comparisons.
- The exact source revision and launch command for the archived training are
  unavailable: the key experiment scripts were untracked at the time. A
  same-fold, same-code retraining pair is needed to isolate training-code drift
  from market-window effects. The present records do not support assigning
  the 6.15 pp relative gap to a single cause.

## Decision for future reporting

Use all nine folds as the headline result. Keep the original four-fold table
as a historical subset, label fold 0's scenario-count difference, and compare
every method on matching dates, cost, execution path, and seed. Store a run
manifest with source commit and dirty diff hash, command, config, dataset and
cache hashes, checkpoint SHA256, evaluation protocol, and per-fold CSV paths.
Do not promote a result from selected folds alone.

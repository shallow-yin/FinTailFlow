# Historical protocol audit and corrected-fold contract

Status: the following findings describe the archived nine-fold C-pre runs. All nine independent-fold v2 runs have now completed and passed replay/date checks. Their results are in results/independent/. Historical weights were not repaired by reorganizing files; obsolete folds01-08 were removed.

## Confirmed historical issues

1. `scripts/run_conditional_rolling_strict.py::collect_student` and `evaluate_arm` called `closed_loop_residual_nft.model_candidate`, which used `sample_plans`. Conditional rolling adapters were trained with `condition_with_rolling` but bypassed in these rollout calls.
2. Stage4 generated conditional first-step candidates, then `candidate_rewards → rollout_branch` continued through generic sampling and `gate_mode=none`. This differed from deployment with Gate B.
3. The now-removed historical `scripts/train_clbc_gate_fold0.py` used the same first 32 scenarios for both candidate generation and utility labels, omitted `state.revise(candidate)`, supplied zero prediction-error feedback, and fitted statistics on a 64-scenario panel. Other-fold execution used 128 scenarios with the frozen Fold0 statistics.
4. The old C-pre trainer loaded `train_days + branch_days` observations. Stage4 checked branch bounds against that extended array. All nine archived candidate-reward tables contained a selected state at local index 2015; its 20-day branch consumed 19 validation dates. This is validation contamination, not evidence of test-gradient leakage.
5. Historical Fold0 used 32/32 proposal/scoring scenarios; other folds used 64/64. The difference affected training states and rewards, not only evaluation precision.
6. The old NFT checkpoint embedded Gate C although C-pre is NFT + Gate B. Separate Gate B checkpoints are required for correct historical loading.
7. Some rebuilt-fold combined daily CSVs concatenated multiple arms without a method column. Use named per-method daily files; never infer one portfolio trajectory from the concatenated file.

## Risks and limits

Historical 0148 and rebuilt 23567 were trained at different times and with different code paths. Reverse-recovered source did not reproduce every upstream on-policy BC training detail. Their differences are not established causal evidence for any single modeling hypothesis.

Market/scenario/test date and asset alignment checks found no mismatch in the archived nine folds. Market scaling was training-only, and lagged risk/error features were causal. This does not excuse the separate NFT validation-boundary issue.

Multimodal v2 retains a C-pre initialization and must be reported with its inherited provenance limitations. Its existing development-test reports are not a fresh untouched holdout after subsequent design changes.

## Independent-fold v2 acceptance contract

- Fresh Market, scenario cache, teacher, BC, Gate/feature encoders/scaler, Rolling FM and NFT for every run.
- Same hyperparameters and stage order for all folds; only chronological fold windows differ.
- Disjoint 64 proposal and 64 scoring scenarios; all Gate feature extraction uses 128 scenarios.
- Same causal prediction-error features and remaining-plan updates in bootstrap, Gate training, student rollout, NFT continuation and inference.
- Conditional rolling sampling in all conditional-policy paths.
- NFT branches execute the frozen fold-local Gate B and stay wholly inside training dates.
- Explicit NFT + Gate B checkpoint pairing, no test-based checkpoint selection.
- Independent output directories and deterministic seed initialization, including FM noise and time sampling.

Old C-pre NFT checkpoints require retraining for clean validation isolation. The requested new pipeline also retrains upstream stages so that the fold independence contract can be demonstrated without historical dependencies.

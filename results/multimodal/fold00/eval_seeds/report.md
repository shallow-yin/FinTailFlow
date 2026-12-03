# fold00 revised multimodal experiment: 5-seed backtest

Status: completed. One fold, 252-day development test. Evaluation seeds only
change candidate noise and Random selection; they are not new market samples.
Deployment selection uses validation only.

## Results (mean across 5 seeds)

| Variant | Execution | Val objective | Test ann. | Test Sharpe | Test CVaR | Turnover |
|---|---|---:|---:|---:|---:|---:|
| A: C-pre | Mean128 | 0.10598 | 6.67% | 0.938 | -1.094% | 0.45% |
| A: C-pre | Random | 0.10603 | 6.43% | 0.903 | -1.103% | 1.32% |
| B0: single-teacher FM | Mean128 | 0.10723 | 5.73% | 0.824 | -1.103% | 0.42% |
| B0: single-teacher FM | Random | **0.10851** | 5.53% | 0.794 | -1.108% | 1.26% |
| BC: closed-loop | Mean128 | 0.10381 | 6.39% | 0.918 | -1.085% | 0.45% |
| BC: closed-loop | Random | 0.10301 | 6.17% | 0.882 | -1.092% | 1.42% |
| Multimodal BC | Mean128 | 0.08992 | 1.43% | 0.360 | -0.634% | 1.52% |
| Multimodal BC | Random | 0.07088 | -0.32% | -0.046 | -0.754% | 10.01% |
| Multimodal + NFT r1 | Mean128 | 0.09021 | 1.44% | 0.362 | -0.635% | 1.51% |
| Multimodal + NFT r1 | Random | 0.07116 | -0.31% | -0.043 | -0.755% | 10.00% |
| Multimodal + NFT r2 | Mean128 | 0.09026 | 1.43% | 0.360 | -0.635% | 1.50% |
| Multimodal + NFT r2 | Random | 0.07117 | -0.29% | -0.041 | -0.755% | 9.96% |

Validation-selected deployment across all candidates: **B0 single-teacher FM +
Random** (validation objective 0.10851), test 5.53%, Sharpe 0.794. A:C-pre
Mean has test 6.67% but a slightly lower validation objective; it is reported,
not selected post hoc.

For the multimodal checkpoints, validation selects **Mean128** (0.0899/0.0902
vs Random 0.0709/0.0712). Test 1.43%.

## NFT effect

NFT r1/r2 versus the multimodal BC, same execution:

- Mean128 test return: +0.01 to +0.02 pp; validation objective +0.0003.
- Random test return: +0.01 to +0.03 pp; validation objective +0.0003.
- Random test return remains about -0.3%; the distribution's average economic
  value is not improved.

The NFT audit shows weak differentiation:

- reward mean 8.1e-5 / 9.3e-5
- reward std 5.9e-4
- positive reward fraction 55.5% / 57.4%
- BC-relative mean 6.9e-5 / 1.9e-4

With `nft_bc_scale=0.01`, probabilities are barely above 0.5. Two iterations
with 32 states and 8 candidates move the policy very little.

## Multimodality diagnostics

- Distinct top-3 combinations: 49 vs 11 for the original FM.
- Pairwise first-day L1: 0.997 vs 0.102.
- HHI first-day mean: 0.317 vs 0.136.
- Generated utility mean: -1.13% vs -4.05%.
- Generated best: -0.27% vs -3.55%.
- Teacher gap mean: -0.62%; 22.3% of generated plans within 10 bps of the
  teacher best.

The flow learned the teacher distribution far better than the original FM, but
that did not translate into better long-run realized returns.

## Conditioning audit

Fixed validation states (24) and one shared noise bank (64 draws per state).
If the policy ignores its condition, changing the state or shuffling the
condition would not move the plan beyond the within-state noise dispersion.

| Checkpoint | Within-state L1 | Between-state L1 | Between/Within | State eta² | Shuffle L1 | Shuffle/Between | Shuffle matches destination |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 single-teacher FM | 0.0925 | 0.1675 | 1.81 | 0.796 | 0.1068 | 0.638 | 1.00 |
| Multimodal BC | 0.9265 | 0.0930 | 0.100 | 0.0042 | 0.0844 | 0.908 | 1.00 |
| Multimodal NFT r2 | 0.9208 | 0.0935 | 0.102 | 0.0044 | 0.0846 | 0.905 | 1.00 |

Interpretation:

- The condition is **not ignored**: changing the state moves the same-noise
  plan, the shuffled condition moves the plan toward the destination state's
  plan, and the destination match fraction is 1.0.
- But for the multimodal policy the condition effect is about ten times
  smaller than the noise-driven mode dispersion. State explains only ~0.4% of
  first-day plan variance, versus ~80% for B0.
- NFT r2 does not increase condition guidance; eta² moves from 0.0042 to
  0.0044.
- Component shocks: for multimodal, feedback flip is 0.226 L1 and holdings
  shift 0.060 L1, both small relative to within-state noise 0.92. The policy
  receives a weak state-dependent tilt, but the sampled mode is dominated by
  the initial noise.

This explains the Random/Mean gap: Random samples the wide noise-driven mode
distribution, which is only weakly steered by the market state; Mean averages
the modes into a diversified, lower-variance plan.

## Conclusion

The revised constraints fixed the BIL concentration, and the flow learned
diverse, teacher-like modes. However:

1. Both Random and Mean128 underperform C-pre and B0 on the development test.
2. Random is worse than Mean for the multimodal policy (-0.32% vs 1.43%),
   so the distribution's average mode is poor; Mean benefits mainly from
   averaging/diversification.
3. NFT r1/r2 do not materially improve either execution; the reward signal is
   too weak at the current 2-iteration budget.
4. Validation selection does not choose any multimodal checkpoint.

Do not extend to 20 seeds or four folds yet. More seeds will tighten Monte
Carlo intervals but cannot close a roughly 5 pp gap. Before further training,
audit the mapping from the five-day scenario utility to long-run realized
returns (for example, a teacher-oracle backtest through the same gate and
execution), and treat a larger NFT budget as a new pre-registered experiment.

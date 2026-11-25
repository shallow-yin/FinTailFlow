# Policy Flow comparison plan

Policy Flow should be evaluated on the same MarketFlow scenarios and the same one-day rolling execution dates. The comparison ladder is:

1. Equal Weight: fixed (1/10) allocation, a low-variance reference.
2. Risk Parity or inverse-volatility weights: a risk-based reference without learned rewards.
3. Scenario optimizer: optimize expected return and a risk penalty under the generated MarketFlow scenarios, including turnover and transaction costs.
4. Policy Flow without Reward: supervised or reference-policy initialized policy head.
5. Policy Flow with Reward: the same policy head fine-tuned with net return, CVaR, drawdown, turnover and cost terms.
6. Residual Policy Flow: the reward-trained policy with rolling residual logit updates.

The MarketFlow is shared across policy rows and is detached at the PolicyFlow boundary. This makes the ablation answer whether improvements come from the policy, the market scenarios, or the residual execution rule.

Every policy is scored on net portfolio return, Net Sharpe, CVaR, maximum drawdown, turnover and transaction cost. A policy is compared by one-day executed returns; the five-day MarketFlow path supplies the planning context and is re-generated when the plan expires or is corrected.

## First controlled policy experiments

The historical deterministic-policy experiments freeze `artifacts/market_tcn_h5.pt`, train the policy layer on the final 500 validation dates, charge 10 basis points per unit of one-way turnover, and evaluate one-day execution on consecutive 100-date test blocks. All methods within a block reuse the same MarketFlow scenarios. This checkpoint predates the H=5 split-boundary correction and is retained only for audit.

On the first block, 2011-01-13 through 2011-06-07, the scenario optimizer reached a 1.54 Net Sharpe and the supervised Policy Flow reached 1.61, versus 0.43 for Equal Weight. Direct reward fine-tuning collapsed to a 99.5% average allocation in one industry and produced a -1.40 Net Sharpe. This run is retained in `artifacts/policy_comparison_summary.csv` as a diagnostic of unconstrained reward optimization.

The revised reward protocol adds a KL anchor to the supervised policy and uses a chronological 400/100 reward-train/reward-validation split with early stopping. It was evaluated on the next untouched block, 2011-06-08 through 2011-10-27. The supervised Policy Flow led with a 0.73 Net Sharpe, followed by the anchored reward policy at 0.55 and the scenario optimizer at 0.43. The residual logit update had a -0.14 Net Sharpe. Full results are in `artifacts/policy_comparison_confirm_summary.csv`.

Both experiments above use a deterministic policy head and direct differentiable utility optimization. Their reward rows are diagnostic baselines and do not implement DiffusionNFT.

## DiffusionNFT policy experiment

The DiffusionNFT experiment replaces the deterministic head with a conditional rectified-flow policy over centered portfolio logits. The condition combines the detached MarketFlow mean/volatility state and the previous portfolio. Supervised flow matching first learns scenario-optimizer weights. Online reinforcement then follows the forward-process DiffusionNFT algorithm: an EMA old policy generates candidate clean logits, black-box portfolio rewards produce within-date optimality probabilities, and implicit positive and negative velocity objectives update the current policy. A fixed pretrained velocity penalty limits drift.

The first NFT run uses a third untouched block, 2011-10-28 through 2012-03-22. The generative policy without reward reached a 0.35 Net Sharpe, the Scenario Optimizer reached 0.85, and the DiffusionNFT policy reached 0.86. NFT moved the policy away from a 95.8% average Utilities allocation toward the broader defensive allocation used by the optimizer. The selected checkpoint was iteration 25 based on the preceding reward-validation block.

The NFT and optimizer daily returns are statistically indistinguishable on this 100-date block. Their paired mean daily difference is approximately zero, with paired t-test p=0.9995. A five-day moving-block bootstrap gives an annualized mean-difference interval of roughly -7.65% to 5.16%. The result supports recovery toward the reference policy, not stable outperformance.

## Leakage-free rerun

The current default checkpoint is `artifacts/market_tcn_h5_clean.pt`. MarketFlow training now keeps every complete five-day target path inside its chronological split, producing 18,372 training samples and 3,951 validation samples. Policy flow-matching pretraining uses only the first 400 policy dates. The following 100 dates are reserved for NFT checkpoint selection and are not used for supervised teacher imitation.

On the fresh confirmation block from 2012-03-23 through 2012-08-14, the Scenario Optimizer reached a 1.42 Net Sharpe, the generative policy without reward reached 0.56, and the DiffusionNFT policy reached 0.27. NFT checkpoint iteration 40 improved reward-validation utility but did not transfer to the confirmation period. The clean result is recorded in `artifacts/policy_nft_clean_comparison_summary.csv` and supersedes the earlier NFT result for current model assessment.

## PolicyFlow Scenario Conditioning v2

The conditioning ablation keeps the clean MarketFlow checkpoint, scenario-optimizer labels, 400/100 policy train/validation dates, 2012-03-23 through 2012-08-14 test dates, optimizer budget, transaction cost, and policy flow architecture fixed. Five policy seeds are evaluated. The experiment reads only the first 22,787 CSV rows and records 2012-08-14 as its final accessed date, so the protected 2012-08-15 onward holdout remains unread.

`MeanStdPolicy` uses the current 20-dimensional scenario mean and standard deviation. `RiskFeaturePolicy` adds the covariance lower triangle, per-asset 5% VaR, and per-asset 5% expected shortfall. `ScenarioSetPolicy` applies a shared DeepSets element encoder to each complete five-day, ten-asset path and mean-pools across scenarios. All encoders produce the same 64-dimensional condition embedding before concatenating previous weights.

Across five seeds, RiskFeaturePolicy gives the best decision results with 5.84% mean annualized net return and 0.45 Net Sharpe. MeanStdPolicy reaches 3.39% and 0.29. ScenarioSetPolicy reaches 3.80% and 0.32 despite obtaining the lowest validation flow-matching loss. ScenarioSetPolicy does not improve on MeanStdPolicy and underperforms RiskFeaturePolicy by about 1.94 annualized percentage points in paired daily returns. The ScenarioSet versus RiskFeature Wilcoxon p-value is 0.0025 and its five-day block-bootstrap interval is -3.03% to -1.03% annualized.

All three learned policies remain far from the test-period Scenario Optimizer, with mean L1 weight errors near 1.467. The optimizer reaches 19.33% annualized net return and 1.42 Net Sharpe. Complete scenario conditioning therefore has no demonstrated incremental decision value in the present encoder and training formulation. Reward and residual policy changes are intentionally excluded from this ablation.

These 100-date blocks are development experiments. They show that the MarketFlow risk state can support a useful amortized policy, while direct reward and cumulative residual updates require stronger stability controls before a final long-period claim.

# Dual-flow interfaces

FinTailFlow exposes two independent modules for ablation studies.

`MarketFlow` receives a standardized history with shape `[batch, time, 10]` and generates joint return scenarios. Its `encoder` argument selects the baseline `mlp`, a short-history `tcn`, or `long_tcn` using the 20/60/252-day branches. The rectified-flow interpolation and MSE objective stay unchanged.

`PolicyFlow` receives a `MarketOutput` containing scenarios, a detached risk state, and the condition. It returns simplex portfolio weights and exposes `residual_update` for rolling plan corrections. The market output is detached at this boundary, so policy training cannot send reward gradients into MarketFlow.

`DiffusionPolicyFlow` is the generative policy used by the DiffusionNFT experiment. It models centered portfolio logits with a conditional rectified-flow velocity field. Its condition contains the detached MarketFlow risk state and previous portfolio weights. DiffusionNFT updates this velocity field from black-box rewards through implicit positive and negative forward-process objectives while MarketFlow remains frozen.

Example:

```python
market = MarketFlow(encoder="mlp", window=60)
market_output = market.sample(history, scenarios=500)
policy = PolicyFlow()
weights = policy(market_output)
```

The current CLI can train the market ablations with `--encoder mlp|tcn|long_tcn`. The long encoder requires `--window 252`.

The first controlled 100-date ablation is recorded in `artifacts/market_encoder_ablation.csv`. It uses the same seed, optimizer, objective, scenario count, test dates, and baseline methods for every encoder. The TCN is currently the best candidate by Energy Score and Mean CRPS; the long TCN gives the strongest Variogram Score among the three flow encoders. These are selection results, not a final claim, because the comparison uses the first 100 held-out dates.

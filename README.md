# FinTailFlow

Minimal first-week pipeline for conditional rectified-flow scenarios on the daily Fama--French 10 Industry portfolios.

This repository is organized as a research-grade, extensible Python package. The layout follows the layered style used by production quantitative systems: ingestion and temporal preprocessing live under `src/fintailflow/data`, models under `models`, risk metrics under `evaluation`, and experiment defaults under `config`. Top-level scripts are compatibility shims; new experiments should import the package or use the console commands.

```text
FinTailFlow/
├── data/                 # local datasets (ignored by git)
├── src/fintailflow/
│   ├── config/           # typed experiment settings
│   ├── data/             # FF10 download, parsing, windows, splits
│   ├── models/           # conditional flow model and sampler
│   ├── evaluation/       # Energy Score, VaR, historical simulation
│   └── cli.py            # stable command-line entry points
├── tests/                # fast unit tests
├── docs/                 # architecture and experiment notes
├── artifacts/            # checkpoints/reports, ignored by git
└── examples/             # future notebooks and demos
```

```powershell
uv sync
# Optional reference implementation (the included model is self-contained):
# uv pip install "torchcfm @ git+https://github.com/atong01/conditional-flow-matching.git"
uv run python prepare_data.py
uv run python train_cfm.py --epochs 20
uv run python evaluate.py --checkpoint artifacts/cfm.pt
```

Equivalent package commands are `uv run fintailflow-prepare`, `uv run fintailflow-train`, and `uv run fintailflow-evaluate`.

Market and policy modules are exposed independently for ablation studies. Train the original market baseline with `--encoder mlp`, the short-history TCN with `--encoder tcn`, or the 20/60/252-day encoder with `--encoder long_tcn --window 252`. The `PolicyFlow` interface consumes detached `MarketOutput` objects and can be evaluated independently before reward optimization is added.

The data script downloads the official Ken French ZIP, cleans it, and writes `data/ff10_daily.csv`. Splits are chronological (70/15/15), and scaler statistics are fit on training data only. `train_cfm.py` uses the interpolation `x_tau=(1-tau)x0+tau*x1`; `evaluate.py` generates 500 conditional scenarios and reports Energy Score and 95% VaR coverage against historical simulation.

## Five-day planning and daily replanning

`TrajectoryPolicyFlow` consumes a complete generated scenario panel, the
current drifted holdings, and yesterday's unexecuted plan.  It outputs a
long-only `[5, 10]` weight trajectory.  The backtest executes only the first
target, applies its transaction cost, updates holdings using the realized
return, then obtains a new scenario panel and a corrected plan.  Future
realized returns are never provided to a decision.  Its scenario-optimizer
teacher is self-financing: each scenario updates its own drifted holdings and
prices every later rebalance from those holdings.

Run the learned trajectory-policy experiment with a frozen H=5 MarketFlow
checkpoint:

```powershell
.venv\Scripts\python.exe -m fintailflow.experiments.trajectory_policy_compare `
  --checkpoint artifacts/market_tcn_h5_clean.pt `
  --scenarios 500 --out artifacts/trajectory_policy_comparison.csv
```

Run the paired decision-value protocol.  It holds test dates, Monte-Carlo
count, optimizer settings, constraints, and costs fixed across: A (H=1 single
weight), B (H=5 single weight scored on cumulative five-day risk), and C
(H=5 five-day trajectory with daily receding-horizon execution).

```powershell
.venv\Scripts\python.exe -m fintailflow.experiments.horizon_policy_compare `
  --h1-checkpoint artifacts/ablation_tcn.pt `
  --h5-checkpoint artifacts/market_tcn_h5_clean.pt `
  --scenarios 500 --test-days 100 `
  --out artifacts/horizon_policy_comparison.csv
```

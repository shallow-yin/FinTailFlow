"""Paired A/B/C decision-value test for one- versus five-day MarketFlow.

All methods use the same held-out dates, transaction accounting, long-only
optimizer, and number of Monte-Carlo scenarios.  A tests H=1 information, B
tests whether H=5 helps even with one current portfolio, and C tests whether
an H=5 portfolio trajectory improves on B under daily receding-horizon
execution.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import load_ff10
from ..models import VectorField, sample_euler
from .trajectory import (
    execute_first_target,
    optimize_fixed_weight_policy,
    optimize_trajectory_policy,
)
from .trajectory_policy_compare import summary


def load_market(path: str, device: torch.device) -> tuple[dict, VectorField]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assets = len(checkpoint["cols"])
    model = VectorField(
        int(checkpoint["L"]) * assets,
        assets * int(checkpoint.get("horizon", 1)),
        encoder=checkpoint.get("encoder", "mlp"),
        window=int(checkpoint["L"]),
        assets=assets,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    return checkpoint, model.eval()


def scenarios_for_day(
    model: VectorField, checkpoint: dict, raw: np.ndarray, index: int,
    count: int, flow_steps: int, device: torch.device,
) -> np.ndarray:
    horizon = int(checkpoint.get("horizon", 1))
    assets, window = raw.shape[1], int(checkpoint["L"])
    mean, scale = checkpoint["mu"].numpy(), checkpoint["sd"].numpy()
    condition = torch.from_numpy(((raw - mean) / scale)[index - window:index]).to(device)
    with torch.no_grad():
        sample = sample_euler(model, condition, count, flow_steps, assets * horizon)
    return sample.cpu().numpy().reshape(count, horizon, assets) * scale + mean


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--h1-checkpoint", default="artifacts/ablation_tcn.pt")
    parser.add_argument("--h5-checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--test-days", type=int, default=100)
    parser.add_argument("--scenarios", type=int, default=500)
    parser.add_argument("--flow-steps", type=int, default=40)
    parser.add_argument("--optimizer-steps", type=int, default=80)
    parser.add_argument("--optimizer-lr", type=float, default=.08)
    parser.add_argument("--cvar-alpha", type=float, default=.05)
    parser.add_argument("--cvar-weight", type=float, default=.10)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", default="artifacts/horizon_policy_comparison.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.scenarios < 2 or args.test_days < 1:
        raise ValueError("--scenarios must be at least 2 and --test-days positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    h1, model1 = load_market(args.h1_checkpoint, device)
    h5, model5 = load_market(args.h5_checkpoint, device)
    if int(h1.get("horizon", 1)) != 1 or int(h5.get("horizon", 1)) < 2:
        raise ValueError("provide an H=1 checkpoint and an H>=2 checkpoint")
    if h1["cols"] != h5["cols"]:
        raise ValueError("checkpoints must use the same asset ordering")
    frame = load_ff10(Path(args.data))
    raw = frame[h1["cols"]].to_numpy(np.float32)
    start = max(int(h1["val_end"]), int(h5["val_end"]), int(h1["L"]), int(h5["L"]), 250)
    stop = min(len(raw) - int(h5["horizon"]) + 1, start + args.test_days)
    indices = np.arange(start, stop)
    if not len(indices):
        raise ValueError("no complete paired H=5 test paths are available")
    cost = args.transaction_cost_bps / 10_000
    equal = np.full(raw.shape[1], 1 / raw.shape[1])
    holdings = {"A: H1 single weight": equal.copy(), "B: H5 weekly-risk single weight": equal.copy(), "C: H5 trajectory rolling": equal.copy()}
    rows: list[dict[str, object]] = []
    for index in indices:
        paths1 = scenarios_for_day(model1, h1, raw, index, args.scenarios, args.flow_steps, device)
        paths5 = scenarios_for_day(model5, h5, raw, index, args.scenarios, args.flow_steps, device)
        plans = {
            "A: H1 single weight": optimize_fixed_weight_policy(paths1, holdings["A: H1 single weight"], cvar_weight=args.cvar_weight, transaction_cost=cost, alpha=args.cvar_alpha, steps=args.optimizer_steps, learning_rate=args.optimizer_lr, device=device)[None],
            "B: H5 weekly-risk single weight": optimize_fixed_weight_policy(paths5, holdings["B: H5 weekly-risk single weight"], cvar_weight=args.cvar_weight, transaction_cost=cost, alpha=args.cvar_alpha, steps=args.optimizer_steps, learning_rate=args.optimizer_lr, device=device)[None],
            "C: H5 trajectory rolling": optimize_trajectory_policy(paths5, holdings["C: H5 trajectory rolling"], cvar_weight=args.cvar_weight, transaction_cost=cost, alpha=args.cvar_alpha, steps=args.optimizer_steps, learning_rate=args.optimizer_lr, device=device),
        }
        for name, plan in plans.items():
            gross, trade_cost, net, next_holdings = execute_first_target(holdings[name], plan[0], raw[index], cost)
            holdings[name] = next_holdings
            rows.append({"date": frame.date.iloc[index].date().isoformat(), "index": int(index), "method": name, "gross_return": gross, "turnover": trade_cost / cost if cost else 0., "transaction_cost": trade_cost, "net_return": net, "market_horizon": 1 if name.startswith("A:") else int(h5["horizon"]), "action_horizon": len(plan)})
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    metrics = summary(rows, args.cvar_alpha)
    metrics.to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    output.with_name(f"{output.stem}_config.json").write_text(pd.Series(vars(args)).to_json(indent=2) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

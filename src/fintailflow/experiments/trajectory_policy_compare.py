"""Evaluate a five-day portfolio plan with daily causal replanning.

This is experiment C from the H=1/H=5 protocol: MarketFlow supplies an H-day
scenario set, the teacher and learned policy emit an H-day weight plan, and
the backtest executes only the first target.  No realized future return enters
a decision condition.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import load_ff10
from ..models import TrajectoryPolicyFlow, VectorField, sample_euler, shift_plan
from .trajectory import execute_first_target, optimize_trajectory_policy


def sample_paths(
    model: VectorField, standardized: np.ndarray, indices: np.ndarray,
    mean: np.ndarray, scale: np.ndarray, window: int, horizon: int,
    assets: int, scenarios: int, steps: int, device: torch.device,
) -> np.ndarray:
    """Sample a fixed causal scenario panel, one panel per decision date."""
    output: list[np.ndarray] = []
    with torch.no_grad():
        for index in indices:
            condition = torch.from_numpy(standardized[index - window:index]).to(device)
            generated = sample_euler(model, condition, scenarios, steps, assets * horizon)
            output.append(generated.cpu().numpy().reshape(scenarios, horizon, assets) * scale + mean)
    return np.stack(output)


def fit_policy(
    paths: np.ndarray, targets: np.ndarray, holdings_history: np.ndarray,
    *, hidden: int, epochs: int, learning_rate: float, device: torch.device,
) -> TrajectoryPolicyFlow:
    """Imitate trajectory teachers using only generated scenario paths."""
    _, _, horizon, assets = paths.shape
    policy = TrajectoryPolicyFlow(assets=assets, horizon=horizon, hidden=hidden).to(device)
    scenarios = torch.from_numpy(paths).float().to(device)
    teacher = torch.from_numpy(targets).float().to(device)
    holdings = torch.from_numpy(holdings_history).float().to(device)
    # During offline imitation, yesterday's teacher plan is the allowed old plan.
    prior = torch.empty_like(teacher)
    prior[0] = holdings[0, None].expand(horizon, -1)
    prior[1:, :-1] = teacher[:-1, 1:]
    prior[1:, -1] = teacher[:-1, -1]
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate, weight_decay=1e-4)
    for _ in range(epochs):
        prediction = policy(scenarios, holdings, prior)
        loss = -(teacher * torch.log(prediction.clamp_min(1e-8))).sum(dim=-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return policy.eval()


def summary(rows: list[dict[str, object]], alpha: float) -> pd.DataFrame:
    data = pd.DataFrame(rows)
    result = []
    for name, frame in data.groupby("method", sort=False):
        net = frame.net_return.to_numpy(float)
        count = max(1, math.ceil(alpha * len(net)))
        wealth = np.cumprod(1 + net)
        peak = np.maximum.accumulate(wealth)
        if len(net) >= 5:
            five_day_returns = np.prod(
                np.lib.stride_tricks.sliding_window_view(1 + net, 5), axis=1
            ) - 1
            five_day_tail = max(1, math.ceil(alpha * len(five_day_returns)))
            five_day_cvar = float(
                np.partition(five_day_returns, five_day_tail - 1)[:five_day_tail].mean()
            )
        else:
            five_day_cvar = np.nan
        result.append({
            "method": name,
            "days": len(net),
            "annualized_net_return": float(wealth[-1] ** (252 / len(net)) - 1),
            "net_sharpe": float(np.sqrt(252) * net.mean() / net.std(ddof=1)) if len(net) > 1 and net.std(ddof=1) else np.nan,
            "cvar_5": float(np.partition(net, count - 1)[:count].mean()),
            "five_day_cvar_5": five_day_cvar,
            "maximum_drawdown": float(np.max(1 - wealth / np.maximum(peak, 1e-12))),
            "average_turnover": float(frame.turnover.mean()),
            "total_transaction_cost": float(frame.transaction_cost.sum()),
        })
    return pd.DataFrame(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--policy-train-days", type=int, default=300)
    parser.add_argument("--test-days", type=int, default=100)
    parser.add_argument("--scenarios", type=int, default=500, help="Identical count for train, test, and teacher.")
    parser.add_argument("--flow-steps", type=int, default=40)
    parser.add_argument("--optimizer-steps", type=int, default=80)
    parser.add_argument("--optimizer-lr", type=float, default=0.08)
    parser.add_argument("--policy-epochs", type=int, default=300)
    parser.add_argument("--policy-lr", type=float, default=3e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--cvar-alpha", type=float, default=.05)
    parser.add_argument("--cvar-weight", type=float, default=.10)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", default="artifacts/trajectory_policy_comparison.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.scenarios < 2 or args.policy_train_days < 2 or args.test_days < 1:
        raise ValueError("scenario count, policy training days, and test days must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    horizon = int(checkpoint.get("horizon", 1))
    if horizon < 2:
        raise ValueError("trajectory planning requires a MarketFlow checkpoint with horizon >= 2")
    frame = load_ff10(Path(args.data))
    raw = frame[checkpoint["cols"]].to_numpy(np.float32)
    assets, window = raw.shape[1], int(checkpoint["L"])
    mean, scale = checkpoint["mu"].numpy(), checkpoint["sd"].numpy()
    standardized = (raw - mean) / scale
    model = VectorField(window * assets, horizon * assets, encoder=checkpoint.get("encoder", "mlp"), window=window, assets=assets).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    validation_end = int(checkpoint["val_end"])
    # A decision at i consumes generated returns i..i+H-1.  Keep all teacher
    # paths inside validation, including on the final selected training date.
    train_stop = validation_end - horizon + 1
    train_start = max(int(checkpoint["train_end"]), window, 250, train_stop - args.policy_train_days)
    train_indices = np.arange(train_start, train_stop)
    test_indices = np.arange(validation_end, min(len(raw) - horizon + 1, validation_end + args.test_days))
    if not len(train_indices) or not len(test_indices):
        raise ValueError("not enough complete H-day paths in the requested split")
    print(f"sampling fixed {args.scenarios}-scenario panels: train={len(train_indices)} test={len(test_indices)}")
    train_paths = sample_paths(model, standardized, train_indices, mean, scale, window, horizon, assets, args.scenarios, args.flow_steps, device)
    test_paths = sample_paths(model, standardized, test_indices, mean, scale, window, horizon, assets, args.scenarios, args.flow_steps, device)
    equal = np.full(assets, 1 / assets, dtype=np.float32)
    cost = args.transaction_cost_bps / 10_000
    train_targets = []
    train_holdings = []
    held = equal.copy()
    for paths, index in zip(train_paths, train_indices):
        train_holdings.append(held.copy())
        plan = optimize_trajectory_policy(paths, held, cvar_weight=args.cvar_weight, transaction_cost=cost, alpha=args.cvar_alpha, steps=args.optimizer_steps, learning_rate=args.optimizer_lr, device=device)
        train_targets.append(plan)
        held = execute_first_target(held, plan[0], raw[index], cost)[-1]
    policy = fit_policy(train_paths, np.stack(train_targets), np.stack(train_holdings), hidden=args.hidden, epochs=args.policy_epochs, learning_rate=args.policy_lr, device=device)
    teacher_path = Path(args.out).with_name(f"{Path(args.out).stem}_teacher_labels.npz")
    np.savez_compressed(
        teacher_path,
        indices=train_indices,
        holdings=np.stack(train_holdings),
        plans=np.stack(train_targets),
    )
    rows: list[dict[str, object]] = []
    methods = {"Trajectory Scenario Optimizer": None, "Trajectory Policy Flow": policy}
    for name, learned in methods.items():
        held = equal.copy()
        prior: torch.Tensor | None = None
        for paths, index in zip(test_paths, test_indices):
            if learned is None:
                plan = optimize_trajectory_policy(paths, held, cvar_weight=args.cvar_weight, transaction_cost=cost, alpha=args.cvar_alpha, steps=args.optimizer_steps, learning_rate=args.optimizer_lr, device=device)
            else:
                with torch.no_grad():
                    plan = learned(torch.from_numpy(paths[None]).float().to(device), torch.from_numpy(held[None]).float().to(device), prior).squeeze(0).cpu().numpy()
            gross, trade_cost, net, held = execute_first_target(held, plan[0], raw[index], cost)
            rows.append({"date": frame.date.iloc[index].date().isoformat(), "index": int(index), "method": name, "gross_return": gross, "turnover": trade_cost / cost if cost else 0., "transaction_cost": trade_cost, "net_return": net, "planned_horizon": horizon, "plan_day_1_concentration": float(plan[0].max())})
            prior = shift_plan(torch.from_numpy(plan).float().to(device)).unsqueeze(0)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    daily = pd.DataFrame(rows)
    daily.to_csv(output, index=False)
    metrics = summary(rows, args.cvar_alpha)
    metrics.to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    output.with_name(f"{output.stem}_config.json").write_text(pd.Series(vars(args)).to_json(indent=2) + "\n", encoding="utf-8")
    torch.save(
        {
            "model": "TrajectoryPolicyFlow",
            "state_dict": policy.state_dict(),
            "assets": assets,
            "horizon": horizon,
            "hidden": args.hidden,
            "embedding_dim": 64,
            "market_checkpoint": args.checkpoint,
            "teacher_labels": str(teacher_path),
            "strict_self_financing_teacher": True,
            "seed": args.seed,
        },
        output.with_name(f"{output.stem}_model.pt"),
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

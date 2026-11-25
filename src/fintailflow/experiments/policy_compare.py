"""Controlled policy-layer comparison on fixed MarketFlow scenarios.

The market checkpoint stays frozen. A supervised policy first imitates a
scenario optimizer on validation dates, then a copy is fine-tuned with a
portfolio reward. Every policy is finally executed on the same held-out dates.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import load_ff10
from ..models import MarketOutput, PolicyFlow, VectorField


@dataclass
class PolicyTrainingResult:
    supervised_loss: float
    reward_loss: float
    reward_utility: float
    reward_validation_utility: float
    reward_selected_epoch: int


def market_output_from_states(states: torch.Tensor) -> MarketOutput:
    empty = states.new_empty((0,))
    return MarketOutput(scenarios=empty, risk_state=states, condition=empty)


def sample_scenario_panel(
    model: VectorField,
    standardized: np.ndarray,
    indices: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    window: int,
    horizon: int,
    assets: int,
    scenarios: int,
    steps: int,
    date_batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one reusable scenario panel and its detached risk states."""
    raw_batches: list[np.ndarray] = []
    state_batches: list[np.ndarray] = []
    mean_tensor = torch.as_tensor(mean, device=device)
    scale_tensor = torch.as_tensor(scale, device=device)

    with torch.no_grad():
        for start in range(0, len(indices), date_batch_size):
            batch_indices = indices[start : start + date_batch_size]
            conditions = np.stack(
                [standardized[index - window : index] for index in batch_indices]
            )
            condition = torch.from_numpy(conditions).to(device)
            condition = condition.repeat_interleave(scenarios, dim=0)
            sample = torch.randn(
                len(batch_indices) * scenarios,
                assets * horizon,
                device=device,
            )
            for step in range(steps):
                time = torch.full(
                    (len(sample), 1),
                    (step + 0.5) / steps,
                    device=device,
                )
                sample = sample + model(sample, time, condition) / steps

            standardized_paths = sample.reshape(
                len(batch_indices), scenarios, horizon, assets
            )
            risk_mean = standardized_paths.mean(dim=(1, 2))
            risk_std = standardized_paths.std(dim=(1, 2))
            states = torch.cat([risk_mean, risk_std], dim=1)
            raw_paths = standardized_paths * scale_tensor + mean_tensor
            state_batches.append(states.cpu().numpy())
            raw_batches.append(raw_paths.cpu().numpy())

    return np.concatenate(state_batches), np.concatenate(raw_batches)


def optimize_scenario_policy(
    paths: np.ndarray,
    previous_weights: np.ndarray,
    cvar_weight: float,
    transaction_cost: float,
    alpha: float,
    steps: int,
    learning_rate: float,
    device: torch.device,
) -> np.ndarray:
    """Long-only mean-CVaR optimizer with sequential turnover costs."""
    returns = torch.as_tensor(
        paths.reshape(-1, paths.shape[-1]), dtype=torch.float32, device=device
    )
    previous = torch.as_tensor(previous_weights, dtype=torch.float32, device=device)
    logits = torch.log(previous.clamp_min(1e-8)).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    tail_count = max(1, math.ceil(alpha * len(returns)))

    for _ in range(steps):
        weights = torch.softmax(logits, dim=-1)
        portfolio_returns = returns @ weights
        tail_mean = torch.topk(
            portfolio_returns, tail_count, largest=False
        ).values.mean()
        turnover = 0.5 * torch.abs(weights - previous).sum()
        utility = (
            portfolio_returns.mean()
            + cvar_weight * tail_mean
            - transaction_cost * turnover
        )
        optimizer.zero_grad()
        (-utility).backward()
        optimizer.step()

    return torch.softmax(logits.detach(), dim=-1).cpu().numpy()


def scenario_policy_sequence(
    paths: np.ndarray,
    initial_weights: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    weights = []
    previous = initial_weights.copy()
    for daily_paths in paths:
        previous = optimize_scenario_policy(
            daily_paths,
            previous,
            cvar_weight=args.scenario_cvar_weight,
            transaction_cost=args.transaction_cost_bps / 10_000,
            alpha=args.cvar_alpha,
            steps=args.optimizer_steps,
            learning_rate=args.optimizer_lr,
            device=device,
        )
        weights.append(previous)
    return np.stack(weights)


def train_supervised_policy(
    states: torch.Tensor,
    targets: torch.Tensor,
    assets: int,
    hidden: int,
    epochs: int,
    learning_rate: float,
) -> tuple[PolicyFlow, list[dict[str, float]]]:
    policy = PolicyFlow(assets=assets, hidden=hidden).to(states.device)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    market = market_output_from_states(states)
    history = []

    for epoch in range(1, epochs + 1):
        prediction = policy(market)
        loss = -(targets * torch.log(prediction.clamp_min(1e-8))).sum(dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(
            {"stage": "supervised", "epoch": epoch, "loss": float(loss.detach())}
        )

    return policy, history


def portfolio_reward(
    weights: torch.Tensor,
    realized_returns: torch.Tensor,
    initial_weights: torch.Tensor,
    transaction_cost: float,
    alpha: float,
    cvar_weight: float,
    drawdown_weight: float,
    turnover_weight: float,
    reference_weights: torch.Tensor | None = None,
    kl_weight: float = 0.0,
) -> torch.Tensor:
    previous = torch.cat([initial_weights.unsqueeze(0), weights[:-1]], dim=0)
    turnover = 0.5 * torch.abs(weights - previous).sum(dim=1)
    gross_returns = (weights * realized_returns).sum(dim=1)
    net_returns = gross_returns - transaction_cost * turnover
    tail_count = max(1, math.ceil(alpha * len(net_returns)))
    tail_mean = torch.topk(net_returns, tail_count, largest=False).values.mean()
    wealth = torch.cumprod((1 + net_returns).clamp_min(1e-4), dim=0)
    running_peak = torch.cummax(wealth, dim=0).values
    max_drawdown = (1 - wealth / running_peak.clamp_min(1e-8)).max()
    utility = (
        252 * net_returns.mean()
        + cvar_weight * math.sqrt(252) * tail_mean
        - drawdown_weight * max_drawdown
        - turnover_weight * turnover.mean()
    )
    if reference_weights is not None:
        policy_log = torch.log(weights.clamp_min(1e-8))
        reference_log = torch.log(reference_weights.clamp_min(1e-8))
        kl_divergence = (weights * (policy_log - reference_log)).sum(dim=1).mean()
        utility = utility - kl_weight * kl_divergence
    return utility


def train_reward_policy(
    supervised_policy: PolicyFlow,
    states: torch.Tensor,
    realized_returns: torch.Tensor,
    initial_weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[PolicyFlow, list[dict[str, float]]]:
    policy = copy.deepcopy(supervised_policy)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.reward_lr, weight_decay=1e-4
    )
    validation_days = min(args.reward_validation_days, len(states) - 1)
    train_end = len(states) - validation_days
    train_states = states[:train_end]
    validation_states = states[train_end:]
    train_returns = realized_returns[:train_end]
    validation_returns = realized_returns[train_end:]
    with torch.no_grad():
        reference_weights = supervised_policy(market_output_from_states(states))
    train_reference = reference_weights[:train_end]
    validation_reference = reference_weights[train_end:]
    train_market = market_output_from_states(train_states)
    validation_market = market_output_from_states(validation_states)
    history = []
    best_validation_utility = -float("inf")
    best_state = copy.deepcopy(policy.state_dict())
    stale = 0

    for epoch in range(1, args.reward_epochs + 1):
        train_weights = policy(train_market)
        train_utility = portfolio_reward(
            train_weights,
            train_returns,
            initial_weights,
            transaction_cost=args.transaction_cost_bps / 10_000,
            alpha=args.cvar_alpha,
            cvar_weight=args.reward_cvar_weight,
            drawdown_weight=args.reward_drawdown_weight,
            turnover_weight=args.reward_turnover_weight,
            reference_weights=train_reference,
            kl_weight=args.reward_kl_weight,
        )
        loss = -train_utility
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        optimizer.step()

        with torch.no_grad():
            train_weights = policy(train_market)
            validation_weights = policy(validation_market)
            validation_utility = portfolio_reward(
                validation_weights,
                validation_returns,
                train_weights[-1],
                transaction_cost=args.transaction_cost_bps / 10_000,
                alpha=args.cvar_alpha,
                cvar_weight=args.reward_cvar_weight,
                drawdown_weight=args.reward_drawdown_weight,
                turnover_weight=args.reward_turnover_weight,
                reference_weights=validation_reference,
                kl_weight=args.reward_kl_weight,
            )
        history.append(
            {
                "stage": "reward",
                "epoch": epoch,
                "loss": float(loss.detach()),
                "utility": float(train_utility.detach()),
                "validation_utility": float(validation_utility),
            }
        )

        validation_value = float(validation_utility)
        if validation_value > best_validation_utility + 1e-7:
            best_validation_utility = validation_value
            best_state = copy.deepcopy(policy.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.reward_patience:
                break

    policy.load_state_dict(best_state)
    return policy, history


def inverse_volatility_sequence(paths: np.ndarray) -> np.ndarray:
    volatility = paths.reshape(len(paths), -1, paths.shape[-1]).std(axis=1)
    inverse = 1 / np.maximum(volatility, 1e-8)
    return inverse / inverse.sum(axis=1, keepdims=True)


def residual_policy_sequence(
    policy: PolicyFlow,
    states: torch.Tensor,
    initial_weights: torch.Tensor,
    gate: float,
) -> np.ndarray:
    previous_logits = torch.log(initial_weights.clamp_min(1e-8)).unsqueeze(0)
    weights = []
    for state in states:
        market = market_output_from_states(state)
        previous_logits = policy.residual_update(previous_logits, market, gate=gate)
        weights.append(torch.softmax(previous_logits, dim=-1).squeeze(0))
    return torch.stack(weights).detach().cpu().numpy()


def maximum_drawdown(returns: np.ndarray) -> float:
    wealth = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(wealth)
    return float(np.max(1 - wealth / np.maximum(peak, 1e-12)))


def evaluate_policies(
    dates: pd.Series,
    realized_returns: np.ndarray,
    policies: dict[str, np.ndarray],
    initial_weights: np.ndarray,
    transaction_cost: float,
    alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    summaries = []
    for name, weights in policies.items():
        previous = np.vstack([initial_weights, weights[:-1]])
        turnover = 0.5 * np.abs(weights - previous).sum(axis=1)
        cost = transaction_cost * turnover
        gross = np.sum(weights * realized_returns, axis=1)
        net = gross - cost
        tail_count = max(1, math.ceil(alpha * len(net)))
        cvar = float(np.partition(net, tail_count - 1)[:tail_count].mean())
        volatility = float(np.std(net, ddof=1))
        sharpe = float(np.sqrt(252) * np.mean(net) / volatility) if volatility else np.nan
        annual_return = float(np.prod(1 + net) ** (252 / len(net)) - 1)
        summaries.append(
            {
                "method": name,
                "days": len(net),
                "annualized_net_return": annual_return,
                "annualized_volatility": volatility * np.sqrt(252),
                "net_sharpe": sharpe,
                "cvar_5": cvar,
                "maximum_drawdown": maximum_drawdown(net),
                "average_turnover": float(turnover.mean()),
                "total_transaction_cost": float(cost.sum()),
            }
        )
        for index, date in enumerate(dates):
            row = {
                "date": date.date().isoformat(),
                "method": name,
                "gross_return": gross[index],
                "turnover": turnover[index],
                "transaction_cost": cost[index],
                "net_return": net[index],
            }
            row.update(
                {f"weight_{asset + 1}": value for asset, value in enumerate(weights[index])}
            )
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def save_wealth_plot(daily: pd.DataFrame, output: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output.parent.parent / ".matplotlib"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    figure, axis = plt.subplots(figsize=(10, 5))
    for method, frame in daily.groupby("method", sort=False):
        wealth = (1 + frame.net_return.to_numpy()).cumprod()
        axis.plot(pd.to_datetime(frame.date), wealth, label=method)
    axis.set_ylabel("Net wealth")
    axis.set_title("Held-out policy comparison")
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--policy-train-days", type=int, default=500)
    parser.add_argument("--test-days", type=int, default=100)
    parser.add_argument("--test-offset", type=int, default=0)
    parser.add_argument("--train-scenarios", type=int, default=128)
    parser.add_argument("--test-scenarios", type=int, default=500)
    parser.add_argument("--flow-steps", type=int, default=40)
    parser.add_argument("--date-batch-size", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--supervised-epochs", type=int, default=300)
    parser.add_argument("--supervised-lr", type=float, default=3e-3)
    parser.add_argument("--reward-epochs", type=int, default=300)
    parser.add_argument("--reward-lr", type=float, default=5e-4)
    parser.add_argument("--reward-validation-days", type=int, default=100)
    parser.add_argument("--reward-patience", type=int, default=40)
    parser.add_argument("--reward-kl-weight", type=float, default=0.10)
    parser.add_argument("--optimizer-steps", type=int, default=80)
    parser.add_argument("--optimizer-lr", type=float, default=0.08)
    parser.add_argument("--scenario-cvar-weight", type=float, default=0.10)
    parser.add_argument("--reward-cvar-weight", type=float, default=0.20)
    parser.add_argument("--reward-drawdown-weight", type=float, default=0.20)
    parser.add_argument("--reward-turnover-weight", type=float, default=0.05)
    parser.add_argument("--cvar-alpha", type=float, default=0.05)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--residual-gate", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", default="artifacts/policy_comparison.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.policy_train_days < 2:
        raise ValueError("--policy-train-days must be at least 2")
    if not 0 < args.reward_validation_days < args.policy_train_days:
        raise ValueError(
            "--reward-validation-days must be between 1 and policy-train-days - 1"
        )
    if args.test_offset < 0:
        raise ValueError("--test-offset cannot be negative")
    if not 0 < args.cvar_alpha < 1:
        raise ValueError("--cvar-alpha must be between 0 and 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device_name = args.device
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data))
    raw = frame[checkpoint["cols"]].to_numpy(np.float32)
    assets = raw.shape[1]
    window = int(checkpoint["L"])
    horizon = int(checkpoint.get("horizon", 1))
    mean = checkpoint["mu"].numpy()
    scale = checkpoint["sd"].numpy()
    standardized = (raw - mean) / scale
    model = VectorField(
        window * assets,
        assets * horizon,
        encoder=checkpoint.get("encoder", "mlp"),
        window=window,
        assets=assets,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    validation_end = int(checkpoint["val_end"])
    validation_start = max(int(checkpoint["train_end"]), window, 250)
    policy_start = max(validation_start, validation_end - args.policy_train_days)
    train_indices = np.arange(policy_start, validation_end)
    test_start = validation_end + args.test_offset
    test_end = min(len(raw), test_start + args.test_days)
    test_indices = np.arange(test_start, test_end)
    if not len(train_indices) or not len(test_indices):
        raise ValueError("policy training or held-out test range is empty")

    print(
        f"device={device} policy_train_dates={len(train_indices)} "
        f"test_dates={len(test_indices)}"
    )
    train_states_np, train_paths = sample_scenario_panel(
        model,
        standardized,
        train_indices,
        mean,
        scale,
        window,
        horizon,
        assets,
        args.train_scenarios,
        args.flow_steps,
        args.date_batch_size,
        device,
    )
    test_states_np, test_paths = sample_scenario_panel(
        model,
        standardized,
        test_indices,
        mean,
        scale,
        window,
        horizon,
        assets,
        args.test_scenarios,
        args.flow_steps,
        args.date_batch_size,
        device,
    )

    equal_weight = np.full(assets, 1 / assets, dtype=np.float32)
    print("optimizing scenario-policy targets")
    train_targets_np = scenario_policy_sequence(
        train_paths, equal_weight, args, device
    )
    train_states = torch.from_numpy(train_states_np).float().to(device)
    train_targets = torch.from_numpy(train_targets_np).float().to(device)
    train_realized = torch.from_numpy(raw[train_indices]).float().to(device)
    initial_weights = torch.from_numpy(equal_weight).to(device)

    supervised_policy, supervised_history = train_supervised_policy(
        train_states,
        train_targets,
        assets=assets,
        hidden=args.hidden,
        epochs=args.supervised_epochs,
        learning_rate=args.supervised_lr,
    )
    reward_policy, reward_history = train_reward_policy(
        supervised_policy,
        train_states,
        train_realized,
        initial_weights,
        args,
    )

    test_states = torch.from_numpy(test_states_np).float().to(device)
    test_market = market_output_from_states(test_states)
    with torch.no_grad():
        supervised_weights = supervised_policy(test_market).cpu().numpy()
        reward_weights = reward_policy(test_market).cpu().numpy()
    scenario_weights = scenario_policy_sequence(test_paths, equal_weight, args, device)
    residual_weights = residual_policy_sequence(
        reward_policy,
        test_states,
        initial_weights,
        gate=args.residual_gate,
    )
    policies = {
        "Equal Weight": np.repeat(equal_weight[None], len(test_indices), axis=0),
        "Inverse Volatility": inverse_volatility_sequence(test_paths),
        "Scenario Optimizer": scenario_weights,
        "Policy Flow without Reward": supervised_weights,
        "Policy Flow with Reward": reward_weights,
        "Residual Policy Flow": residual_weights,
    }

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    daily, summary = evaluate_policies(
        frame.date.iloc[test_indices],
        raw[test_indices],
        policies,
        equal_weight,
        transaction_cost=args.transaction_cost_bps / 10_000,
        alpha=args.cvar_alpha,
    )
    daily.to_csv(output, index=False)
    summary_path = output.with_name(f"{output.stem}_summary.csv")
    summary.to_csv(summary_path, index=False)
    history = pd.DataFrame(supervised_history + reward_history)
    history.to_csv(output.with_name(f"{output.stem}_training_history.csv"), index=False)
    save_wealth_plot(daily, output.with_name(f"{output.stem}_wealth.png"))

    selected_reward = max(
        reward_history, key=lambda row: row["validation_utility"]
    )
    training_result = PolicyTrainingResult(
        supervised_loss=supervised_history[-1]["loss"],
        reward_loss=selected_reward["loss"],
        reward_utility=selected_reward["utility"],
        reward_validation_utility=selected_reward["validation_utility"],
        reward_selected_epoch=int(selected_reward["epoch"]),
    )
    torch.save(
        {
            "supervised_policy": supervised_policy.state_dict(),
            "reward_policy": reward_policy.state_dict(),
            "market_checkpoint": args.checkpoint,
            "assets": assets,
            "hidden": args.hidden,
            "policy_train_start": int(train_indices[0]),
            "policy_train_end": int(train_indices[-1]) + 1,
            "test_start": int(test_indices[0]),
            "test_end": int(test_indices[-1]) + 1,
            "seed": args.seed,
        },
        output.with_name(f"{output.stem}_models.pt"),
    )
    output.with_name(f"{output.stem}_config.json").write_text(
        json.dumps({**vars(args), **asdict(training_result)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

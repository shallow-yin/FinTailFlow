"""Hold-everything-fixed PolicyFlow training-history ablation.

Only the number of policy training dates varies.  The validation block,
holdout test dates, frozen MarketFlow checkpoint, scenario counts, teacher
optimizer, PolicyFlow architecture, condition encoder, and transaction costs
are all shared across the four runs.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..models import VectorField
from .policy_compare import (
    evaluate_policies,
    optimize_scenario_policy,
    sample_scenario_panel,
    scenario_policy_sequence,
)
from .policy_conditioning_v2 import (
    POLICY_MODES,
    causal_policy_sequence,
    representation_for_mode,
    teacher_conditioned_weights,
    train_policy,
)


def _l1(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.abs(prediction - target).sum(dim=1).mean())


def teacher_forced_condition_errors(
    policy: torch.nn.Module,
    representation: torch.Tensor,
    previous_teacher: torch.Tensor,
    teacher: torch.Tensor,
    *,
    samples: int,
    steps: int,
    seed: int,
) -> tuple[float, float]:
    """Measure condition value with identical teacher state and flow noise."""
    actual = teacher_conditioned_weights(
        policy, representation, previous_teacher, samples, steps, seed
    )
    permutation_generator = torch.Generator(device=representation.device)
    permutation_generator.manual_seed(seed)
    permutation = torch.randperm(
        len(representation), generator=permutation_generator, device=representation.device
    )
    shuffled = teacher_conditioned_weights(
        policy, representation[permutation], previous_teacher, samples, steps, seed
    )
    return _l1(actual, teacher), _l1(shuffled, teacher)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--training-days", default="400,1000,2500,5000")
    parser.add_argument("--validation-days", type=int, default=100)
    parser.add_argument("--test-offset", type=int, default=300)
    parser.add_argument("--test-days", type=int, default=100)
    parser.add_argument("--holdout-offset", type=int, default=400)
    parser.add_argument("--holdout-start", default="2012-08-15")
    parser.add_argument("--mode", choices=tuple(POLICY_MODES.values()), default="scenario_set")
    parser.add_argument("--train-scenarios", type=int, default=128)
    parser.add_argument("--test-scenarios", type=int, default=500)
    parser.add_argument("--market-flow-steps", type=int, default=40)
    parser.add_argument("--date-batch-size", type=int, default=8)
    parser.add_argument("--policy-hidden", type=int, default=128)
    parser.add_argument("--condition-embedding-dim", type=int, default=64)
    parser.add_argument("--policy-flow-steps", type=int, default=20)
    parser.add_argument("--evaluation-samples", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--target-logit-noise", type=float, default=0.05)
    parser.add_argument("--cvar-alpha", type=float, default=0.05)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.)
    parser.add_argument("--optimizer-steps", type=int, default=80)
    parser.add_argument("--optimizer-lr", type=float, default=.08)
    parser.add_argument("--scenario-cvar-weight", type=float, default=.10)
    parser.add_argument("--market-seed", type=int, default=20261123)
    parser.add_argument("--seeds", default="20261123,20261124,20261125,20261126,20261127")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", default="artifacts/policy_history_ablation_runs.csv")
    parser.add_argument("--on-policy-teacher", action="store_true", help="Re-solve the cost-aware teacher from PolicyFlow's own causal holdings.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    lengths = sorted({int(value) for value in args.training_days.split(",")})
    if not lengths or min(lengths) < 2:
        raise ValueError("--training-days must contain integers >= 2")
    if args.validation_days < 1 or args.test_days < 1:
        raise ValueError("validation and test periods must be positive")
    seeds = [int(value) for value in args.seeds.split(",")]
    if not seeds:
        raise ValueError("at least one policy seed is required")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device_name = args.device
    device = torch.device(device_name)
    random.seed(args.market_seed)
    np.random.seed(args.market_seed)
    torch.manual_seed(args.market_seed)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    validation_end = int(checkpoint["val_end"])
    test_start = validation_end + args.test_offset
    test_end = test_start + args.test_days
    protected_start = validation_end + args.holdout_offset
    if test_end > protected_start:
        raise ValueError("requested test rows enter the protected final holdout")
    frame = pd.read_csv(args.data, parse_dates=["date"], nrows=test_end).sort_values("date").reset_index(drop=True)
    if len(frame) != test_end or frame.date.iloc[-1] >= pd.Timestamp(args.holdout_start):
        raise ValueError("requested rows reach or exceed the protected final holdout")
    raw = frame[checkpoint["cols"]].to_numpy(np.float32)
    assets, horizon, window = raw.shape[1], int(checkpoint.get("horizon", 1)), int(checkpoint["L"])
    max_length = max(lengths)
    history_start = validation_end - args.validation_days - max_length
    if history_start < window:
        raise ValueError("not enough pre-validation history for requested training-days")
    all_indices = np.arange(history_start, validation_end)
    test_indices = np.arange(test_start, test_end)
    mean, scale = checkpoint["mu"].numpy(), checkpoint["sd"].numpy()
    standardized = (raw - mean) / scale
    market = VectorField(window * assets, horizon * assets, encoder=checkpoint.get("encoder", "mlp"), window=window, assets=assets).to(device)
    market.load_state_dict(checkpoint["model"])
    market.eval()
    print(f"sampling fixed panels: max_train={len(all_indices)} validation={args.validation_days} test={len(test_indices)}")
    all_mean_std, all_raw_paths = sample_scenario_panel(market, standardized, all_indices, mean, scale, window, horizon, assets, args.train_scenarios, args.market_flow_steps, args.date_batch_size, device)
    test_mean_std, test_raw_paths = sample_scenario_panel(market, standardized, test_indices, mean, scale, window, horizon, assets, args.test_scenarios, args.market_flow_steps, args.date_batch_size, device)
    all_representation = representation_for_mode(args.mode, all_mean_std, (all_raw_paths - mean) / scale, args.cvar_alpha)
    test_representation = torch.from_numpy(representation_for_mode(args.mode, test_mean_std, (test_raw_paths - mean) / scale, args.cvar_alpha)).float().to(device)
    equal = np.full(assets, 1 / assets, dtype=np.float32)
    initial = torch.from_numpy(equal).to(device)
    print("building one shared held-out teacher")
    test_teacher_np = scenario_policy_sequence(test_raw_paths, equal, args, device)
    test_teacher = torch.from_numpy(test_teacher_np).float().to(device)
    test_previous_teacher = torch.from_numpy(np.vstack([equal, test_teacher_np[:-1]])).float().to(device)
    rows: list[dict[str, object]] = []
    daily_rows: list[pd.DataFrame] = []
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    for length in lengths:
        # Every run ends at the same date: N train dates followed by the same
        # fixed validation block.  This makes N the only temporal difference.
        begin = len(all_indices) - args.validation_days - length
        end = len(all_indices)
        indices = all_indices[begin:end]
        raw_paths = all_raw_paths[begin:end]
        representation = torch.from_numpy(all_representation[begin:end]).float().to(device)
        print(f"building labels for training_days={length} ({len(indices)} dates incl. validation)")
        teacher_np = scenario_policy_sequence(raw_paths, equal, args, device)
        teacher = torch.from_numpy(teacher_np).float().to(device)
        previous = torch.from_numpy(np.vstack([equal, teacher_np[:-1]])).float().to(device)
        for seed in seeds:
            print(f"training mode={args.mode} training_days={length} seed={seed}")
            policy, _, diagnostics = train_policy("HistoryAblation", args.mode, representation, previous, teacher, assets, horizon, seed, args)
            causal = causal_policy_sequence(policy, test_representation, initial, args.evaluation_samples, args.policy_flow_steps, seed + 4_000)
            causal_l1 = _l1(causal, test_teacher)
            forced_l1, shuffled_l1 = teacher_forced_condition_errors(policy, test_representation, test_previous_teacher, test_teacher, samples=args.evaluation_samples, steps=args.policy_flow_steps, seed=seed + 5_000)
            on_policy_l1 = np.nan
            on_policy_teacher = None
            if args.on_policy_teacher:
                # The policy is executed causally.  At each date the teacher
                # is re-solved from that same policy-held portfolio, then the
                # policy target is used to update the next day's holdings.
                policy_holdings = equal.copy()
                teacher_rows = []
                for day, index in enumerate(test_indices):
                    target_teacher = optimize_scenario_policy(
                        test_raw_paths[day],
                        policy_holdings,
                        cvar_weight=args.scenario_cvar_weight,
                        transaction_cost=args.transaction_cost_bps / 10_000,
                        alpha=args.cvar_alpha,
                        steps=args.optimizer_steps,
                        learning_rate=args.optimizer_lr,
                        device=device,
                    )
                    teacher_rows.append(target_teacher)
                    realized = raw[index]
                    target_policy = causal[day].detach().cpu().numpy()
                    gross = float(target_policy @ realized)
                    if 1.0 + gross <= 0:
                        policy_holdings = target_policy
                    else:
                        policy_holdings = target_policy * (1.0 + realized) / (1.0 + gross)
                        policy_holdings /= policy_holdings.sum()
                on_policy_teacher = torch.from_numpy(np.stack(teacher_rows)).float().to(device)
                on_policy_l1 = _l1(causal, on_policy_teacher)
            daily, metrics = evaluate_policies(frame.date.iloc[test_indices], raw[test_indices], {"PolicyFlow": causal.cpu().numpy()}, equal, transaction_cost=args.transaction_cost_bps / 10_000, alpha=args.cvar_alpha)
            weights = causal.cpu().numpy()
            row = metrics.iloc[0].to_dict()
            row.pop("method", None)
            row.update({
                "mode": args.mode,
                "training_days": length,
                "seed": seed,
                "causal_teacher_policy_l1": causal_l1,
                "teacher_forced_l1": forced_l1,
                "shuffled_condition_l1": shuffled_l1,
                "shuffled_minus_actual_l1": shuffled_l1 - forced_l1,
                "on_policy_teacher_l1": on_policy_l1,
                "average_max_industry_weight": float(weights.max(axis=1).mean()),
                "peak_industry_weight": float(weights.max()),
                "effective_assets": float(np.mean(1 / np.sum(weights**2, axis=1))),
                **diagnostics,
            })
            rows.append(row)
            daily.insert(1, "training_days", length)
            daily.insert(2, "seed", seed)
            daily_rows.append(daily)

    runs = pd.DataFrame(rows)
    runs.to_csv(output, index=False)
    metric_columns = [
        "causal_teacher_policy_l1", "on_policy_teacher_l1", "teacher_forced_l1", "shuffled_condition_l1", "shuffled_minus_actual_l1",
        "annualized_net_return", "net_sharpe", "cvar_5", "maximum_drawdown", "average_turnover",
        "total_transaction_cost", "average_max_industry_weight", "peak_industry_weight", "effective_assets",
    ]
    summary = runs.groupby("training_days")[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    pd.concat(daily_rows, ignore_index=True).to_csv(output.with_name(f"{output.stem}_daily.csv"), index=False)
    output.with_name(f"{output.stem}_config.json").write_text(json.dumps({**vars(args), "training_days": lengths, "test_dates": [frame.date.iloc[test_start].date().isoformat(), frame.date.iloc[test_end - 1].date().isoformat()], "validation_dates": [frame.date.iloc[validation_end - args.validation_days].date().isoformat(), frame.date.iloc[validation_end - 1].date().isoformat()]}, indent=2) + "\n", encoding="utf-8")
    print(pd.read_csv(output.with_name(f"{output.stem}_summary.csv")).to_string(index=False))


if __name__ == "__main__":
    main()

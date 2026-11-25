"""Fair ablation of PolicyFlow scenario-conditioning encoders.

MarketFlow, teacher weights, data splits, costs, and test dates are shared by
all policy variants. The final holdout beginning 2012-08-15 is never read.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..models import ScenarioConditionedPolicyFlow, VectorField
from .policy_compare import (
    evaluate_policies,
    inverse_volatility_sequence,
    sample_scenario_panel,
    scenario_policy_sequence,
)


POLICY_MODES = {
    "MeanStdPolicy": "mean_std",
    "RiskFeaturePolicy": "risk_features",
    "ScenarioSetPolicy": "scenario_set",
}


def risk_features(
    standardized_paths: np.ndarray,
    mean_std: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Mean/std, covariance triangle, per-asset VaR, and per-asset ES."""
    dates, scenarios, horizon, assets = standardized_paths.shape
    flattened = standardized_paths.reshape(dates, scenarios * horizon, assets)
    centered = flattened - flattened.mean(axis=1, keepdims=True)
    covariance = np.einsum("bni,bnj->bij", centered, centered)
    covariance /= max(flattened.shape[1] - 1, 1)
    triangle = np.tril_indices(assets)
    covariance_triangle = covariance[:, triangle[0], triangle[1]]
    var = np.quantile(flattened, alpha, axis=1)
    tail_count = max(1, math.ceil(alpha * flattened.shape[1]))
    expected_shortfall = np.sort(flattened, axis=1)[:, :tail_count].mean(axis=1)
    return np.concatenate(
        [mean_std, covariance_triangle, var, expected_shortfall], axis=1
    ).astype(np.float32)


def representation_for_mode(
    mode: str,
    mean_std: np.ndarray,
    standardized_paths: np.ndarray,
    alpha: float,
) -> np.ndarray:
    if mode == "mean_std":
        return mean_std.astype(np.float32)
    if mode == "risk_features":
        return risk_features(standardized_paths, mean_std, alpha)
    if mode == "scenario_set":
        return standardized_paths.astype(np.float32)
    raise ValueError(f"unknown mode: {mode}")


def fixed_flow_matching_loss(
    policy: ScenarioConditionedPolicyFlow,
    representation: torch.Tensor,
    previous_weights: torch.Tensor,
    target_weights: torch.Tensor,
    noise: torch.Tensor,
    time: torch.Tensor,
) -> float:
    with torch.no_grad():
        clean = policy.weights_to_logits(target_weights)
        noised = (1 - time) * noise + time * clean
        target_velocity = clean - noise
        condition = policy.encode_condition(representation, previous_weights)
        prediction = policy(noised, time, condition)
        return float((prediction - target_velocity).square().mean())


def teacher_conditioned_weights(
    policy: ScenarioConditionedPolicyFlow,
    representation: torch.Tensor,
    previous_weights: torch.Tensor,
    samples: int,
    steps: int,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=representation.device)
    generator.manual_seed(seed)
    with torch.no_grad():
        condition = policy.encode_condition(representation, previous_weights)
        return policy.sample_weights(
            condition,
            samples=samples,
            steps=steps,
            generator=generator,
        ).mean(dim=1)


def causal_policy_sequence(
    policy: ScenarioConditionedPolicyFlow,
    representation: torch.Tensor,
    initial_weights: torch.Tensor,
    samples: int,
    steps: int,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=representation.device)
    generator.manual_seed(seed)
    previous = initial_weights
    weights = []
    with torch.no_grad():
        for date_representation in representation:
            condition = policy.encode_condition(
                date_representation.unsqueeze(0), previous.unsqueeze(0)
            )
            candidates = policy.sample_weights(
                condition,
                samples=samples,
                steps=steps,
                generator=generator,
            )
            previous = candidates.mean(dim=1).squeeze(0)
            weights.append(previous)
    return torch.stack(weights)


def train_policy(
    name: str,
    mode: str,
    representation: torch.Tensor,
    previous_targets: torch.Tensor,
    target_weights: torch.Tensor,
    assets: int,
    horizon: int,
    seed: int,
    args: argparse.Namespace,
) -> tuple[
    ScenarioConditionedPolicyFlow,
    list[dict[str, float | int | str]],
    dict[str, float | int],
]:
    torch.manual_seed(seed)
    policy = ScenarioConditionedPolicyFlow(
        mode=mode,
        assets=assets,
        horizon=horizon,
        hidden=args.policy_hidden,
        condition_embedding_dim=args.condition_embedding_dim,
    ).to(representation.device)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    train_end = len(representation) - args.validation_days
    train_generator = torch.Generator(device=representation.device)
    train_generator.manual_seed(seed + 1_000)
    validation_generator = torch.Generator(device=representation.device)
    validation_generator.manual_seed(seed + 2_000)
    validation_targets = policy.weights_to_logits(target_weights[train_end:])
    validation_noise = torch.randn(
        validation_targets.shape,
        generator=validation_generator,
        device=representation.device,
    )
    validation_time = torch.rand(
        len(validation_targets),
        1,
        generator=validation_generator,
        device=representation.device,
    )
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(policy.state_dict())
    stale = 0

    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(
            train_end, generator=train_generator, device=representation.device
        )
        total_loss = 0.0
        count = 0
        policy.train()
        for start in range(0, train_end, args.batch_size):
            indices = order[start : start + args.batch_size]
            clean = policy.weights_to_logits(target_weights[indices])
            if args.target_logit_noise:
                clean = clean + args.target_logit_noise * torch.randn(
                    clean.shape,
                    generator=train_generator,
                    device=clean.device,
                )
                clean = clean - clean.mean(dim=-1, keepdim=True)
            noise = torch.randn(
                clean.shape,
                generator=train_generator,
                device=clean.device,
            )
            time = torch.rand(
                len(clean),
                1,
                generator=train_generator,
                device=clean.device,
            )
            noised = (1 - time) * noise + time * clean
            target_velocity = clean - noise
            condition = policy.encode_condition(
                representation[indices], previous_targets[indices]
            )
            prediction = policy(noised, time, condition)
            loss = (prediction - target_velocity).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            count += len(indices)

        policy.eval()
        validation_loss = fixed_flow_matching_loss(
            policy,
            representation[train_end:],
            previous_targets[train_end:],
            target_weights[train_end:],
            validation_noise,
            validation_time,
        )
        history.append(
            {
                "model": name,
                "seed": seed,
                "epoch": epoch,
                "train_fm_loss": total_loss / count,
                "validation_fm_loss": validation_loss,
            }
        )
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(policy.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    policy.load_state_dict(best_state)
    policy.eval()
    validation_prediction = teacher_conditioned_weights(
        policy,
        representation[train_end:],
        previous_targets[train_end:],
        samples=args.evaluation_samples,
        steps=args.policy_flow_steps,
        seed=seed + 3_000,
    )
    validation_l1 = float(
        torch.abs(validation_prediction - target_weights[train_end:]).sum(dim=1).mean()
    )
    diagnostics = {
        "best_epoch": best_epoch,
        "validation_fm_loss": best_loss,
        "validation_reference_l1": validation_l1,
        "parameters": sum(parameter.numel() for parameter in policy.parameters()),
    }
    return policy, history, diagnostics


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "validation_fm_loss",
        "validation_reference_l1",
        "test_reference_l1",
        "annualized_net_return",
        "annualized_volatility",
        "net_sharpe",
        "cvar_5",
        "maximum_drawdown",
        "average_turnover",
        "total_transaction_cost",
        "average_max_industry_weight",
        "peak_industry_weight",
        "effective_assets",
    ]
    grouped = runs.groupby("model")[metrics].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--policy-days", type=int, default=500)
    parser.add_argument("--validation-days", type=int, default=100)
    parser.add_argument("--test-offset", type=int, default=300)
    parser.add_argument("--test-days", type=int, default=100)
    parser.add_argument("--holdout-offset", type=int, default=400)
    parser.add_argument("--holdout-start", default="2012-08-15")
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
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--optimizer-steps", type=int, default=80)
    parser.add_argument("--optimizer-lr", type=float, default=0.08)
    parser.add_argument("--scenario-cvar-weight", type=float, default=0.10)
    parser.add_argument("--market-seed", type=int, default=20261123)
    parser.add_argument("--seeds", default="20261123,20261124,20261125,20261126,20261127")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", default="artifacts/policy_conditioning_v2.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if not 0 < args.validation_days < args.policy_days:
        raise ValueError("validation-days must be inside policy-days")
    random.seed(args.market_seed)
    np.random.seed(args.market_seed)
    torch.manual_seed(args.market_seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device_name = args.device
    device = torch.device(device_name)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    validation_end = int(checkpoint["val_end"])
    test_start = validation_end + args.test_offset
    test_end = test_start + args.test_days
    protected_start = validation_end + args.holdout_offset
    if test_end > protected_start:
        raise ValueError("requested rows would enter the protected final holdout")
    frame = pd.read_csv(
        args.data,
        parse_dates=["date"],
        nrows=test_end,
    ).sort_values("date").reset_index(drop=True)
    if len(frame) != test_end:
        raise ValueError("data ends before the requested test block")
    if frame.date.iloc[-1] >= pd.Timestamp(args.holdout_start):
        raise ValueError("requested data reaches the protected final holdout")
    raw = frame[checkpoint["cols"]].to_numpy(np.float32)
    assets = raw.shape[1]
    horizon = int(checkpoint.get("horizon", 1))
    window = int(checkpoint["L"])
    mean = checkpoint["mu"].numpy()
    scale = checkpoint["sd"].numpy()
    standardized = (raw - mean) / scale
    market_model = VectorField(
        window * assets,
        assets * horizon,
        encoder=checkpoint.get("encoder", "mlp"),
        window=window,
        assets=assets,
    ).to(device)
    market_model.load_state_dict(checkpoint["model"])
    market_model.eval()
    policy_start = validation_end - args.policy_days
    train_indices = np.arange(policy_start, validation_end)
    test_indices = np.arange(test_start, test_end)
    print(
        f"device={device} policy_dates={len(train_indices)} test_dates={len(test_indices)} "
        f"last_read_date={frame.date.iloc[-1].date()}"
    )

    train_mean_std, train_raw_paths = sample_scenario_panel(
        market_model,
        standardized,
        train_indices,
        mean,
        scale,
        window,
        horizon,
        assets,
        args.train_scenarios,
        args.market_flow_steps,
        args.date_batch_size,
        device,
    )
    test_mean_std, test_raw_paths = sample_scenario_panel(
        market_model,
        standardized,
        test_indices,
        mean,
        scale,
        window,
        horizon,
        assets,
        args.test_scenarios,
        args.market_flow_steps,
        args.date_batch_size,
        device,
    )
    train_standardized_paths = (train_raw_paths - mean) / scale
    test_standardized_paths = (test_raw_paths - mean) / scale
    equal_weight = np.full(assets, 1 / assets, dtype=np.float32)
    print("building shared teacher labels")
    train_targets_np = scenario_policy_sequence(
        train_raw_paths, equal_weight, args, device
    )
    test_targets_np = scenario_policy_sequence(
        test_raw_paths, equal_weight, args, device
    )
    previous_targets_np = np.vstack([equal_weight, train_targets_np[:-1]])
    previous_targets = torch.from_numpy(previous_targets_np).float().to(device)
    train_targets = torch.from_numpy(train_targets_np).float().to(device)
    test_targets = torch.from_numpy(test_targets_np).float().to(device)
    initial_weights = torch.from_numpy(equal_weight).to(device)

    histories = []
    run_rows = []
    daily_rows = []
    saved_models = {}
    for model_name, mode in POLICY_MODES.items():
        train_representation_np = representation_for_mode(
            mode,
            train_mean_std,
            train_standardized_paths,
            args.cvar_alpha,
        )
        test_representation_np = representation_for_mode(
            mode,
            test_mean_std,
            test_standardized_paths,
            args.cvar_alpha,
        )
        train_representation = torch.from_numpy(train_representation_np).float().to(device)
        test_representation = torch.from_numpy(test_representation_np).float().to(device)
        for seed in seeds:
            print(f"training {model_name} seed={seed}")
            policy, history, diagnostics = train_policy(
                model_name,
                mode,
                train_representation,
                previous_targets,
                train_targets,
                assets,
                horizon,
                seed,
                args,
            )
            histories.extend(history)
            test_weights = causal_policy_sequence(
                policy,
                test_representation,
                initial_weights,
                samples=args.evaluation_samples,
                steps=args.policy_flow_steps,
                seed=seed + 4_000,
            )
            test_reference_l1 = float(
                torch.abs(test_weights - test_targets).sum(dim=1).mean()
            )
            daily, summary = evaluate_policies(
                frame.date.iloc[test_indices],
                raw[test_indices],
                {model_name: test_weights.cpu().numpy()},
                equal_weight,
                transaction_cost=args.transaction_cost_bps / 10_000,
                alpha=args.cvar_alpha,
            )
            daily.insert(1, "seed", seed)
            daily_rows.append(daily)
            weights_np = test_weights.cpu().numpy()
            row = summary.iloc[0].to_dict()
            row.update(
                {
                    "model": model_name,
                    "seed": seed,
                    **diagnostics,
                    "test_reference_l1": test_reference_l1,
                    "average_max_industry_weight": float(weights_np.max(axis=1).mean()),
                    "peak_industry_weight": float(weights_np.max()),
                    "effective_assets": float(
                        np.mean(1 / np.sum(weights_np**2, axis=1))
                    ),
                }
            )
            row.pop("method", None)
            run_rows.append(row)
            saved_models[f"{model_name}:{seed}"] = policy.state_dict()

    baselines = {
        "Equal Weight": np.repeat(equal_weight[None], len(test_indices), axis=0),
        "Inverse Volatility": inverse_volatility_sequence(test_raw_paths),
        "Scenario Optimizer": test_targets_np,
    }
    baseline_daily, baseline_summary = evaluate_policies(
        frame.date.iloc[test_indices],
        raw[test_indices],
        baselines,
        equal_weight,
        transaction_cost=args.transaction_cost_bps / 10_000,
        alpha=args.cvar_alpha,
    )
    baseline_rows = []
    for _, row in baseline_summary.iterrows():
        weights_np = baselines[row.method]
        baseline_row = row.to_dict()
        baseline_row.update(
            {
                "average_max_industry_weight": float(weights_np.max(axis=1).mean()),
                "peak_industry_weight": float(weights_np.max()),
                "effective_assets": float(np.mean(1 / np.sum(weights_np**2, axis=1))),
            }
        )
        baseline_rows.append(baseline_row)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(run_rows)
    runs.to_csv(output.with_name(f"{output.stem}_runs.csv"), index=False)
    summarize_runs(runs).to_csv(
        output.with_name(f"{output.stem}_summary.csv"), index=False
    )
    pd.concat(daily_rows, ignore_index=True).to_csv(output, index=False)
    pd.DataFrame(histories).to_csv(
        output.with_name(f"{output.stem}_training_history.csv"), index=False
    )
    baseline_daily.to_csv(
        output.with_name(f"{output.stem}_baseline_daily.csv"), index=False
    )
    pd.DataFrame(baseline_rows).to_csv(
        output.with_name(f"{output.stem}_baselines.csv"), index=False
    )
    torch.save(
        {
            "models": saved_models,
            "checkpoint": args.checkpoint,
            "seeds": seeds,
            "test_start": test_start,
            "test_end": test_end,
            "last_read_date": frame.date.iloc[-1].date().isoformat(),
        },
        output.with_name(f"{output.stem}_models.pt"),
    )
    output.with_name(f"{output.stem}_config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "seeds": seeds,
                "last_read_date": frame.date.iloc[-1].date().isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(summarize_runs(runs).to_string(index=False))
    print(pd.DataFrame(baseline_rows).to_string(index=False))


if __name__ == "__main__":
    main()

"""State-aligned strict trajectory-policy history ablation.

This experiment fixes three protocol defects together:

* train/test use one scenario count;
* holdings are post-return, self-financing holdings rather than yesterday's
  target weights;
* imitation is evaluated against a freshly optimized teacher at the policy's
  own current holdings (on-policy teacher).

After ordinary teacher-rollout supervision, one DAgger-style pass collects
policy states, resolves the strict teacher there, and fine-tunes on the union.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..models import TrajectoryPolicyFlow, VectorField, shift_plan
from .policy_compare import sample_scenario_panel
from .trajectory import execute_first_target, optimize_trajectory_policy, trajectory_plan_utility
from .trajectory_policy_compare import summary as summarize_returns
from .scenario_alignment import load_panel, load_training_bundle, check_range


def teacher_rollout(
    paths: np.ndarray,
    realized: np.ndarray,
    initial: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict teacher plans and their causal pre-trade state history."""
    holdings, plans, priors = [], [], []
    held = initial.copy()
    prior = np.repeat(initial[None], paths.shape[2], axis=0)
    cost = args.transaction_cost_bps / 10_000
    for scenario_paths, actual in zip(paths, realized):
        holdings.append(held.copy())
        priors.append(prior.copy())
        plan = optimize_trajectory_policy(
            scenario_paths,
            held,
            cvar_weight=args.scenario_cvar_weight,
            transaction_cost=cost,
            alpha=args.cvar_alpha,
            steps=args.optimizer_steps,
            learning_rate=args.optimizer_lr,
            device=device,
        )
        plans.append(plan)
        held = execute_first_target(held, plan[0], actual, cost)[-1]
        prior = np.vstack([plan[1:], plan[-1:]])
    return np.stack(holdings), np.stack(priors), np.stack(plans)


def cross_entropy_plan(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * torch.log(prediction.clamp_min(1e-8))).sum(dim=-1).mean()


def train_batches(
    policy: TrajectoryPolicyFlow,
    optimizer: torch.optim.Optimizer,
    paths: torch.Tensor,
    holdings: torch.Tensor,
    priors: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> float:
    order = torch.randperm(len(paths), generator=generator, device=paths.device)
    total = 0.0
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        loss = cross_entropy_plan(policy(paths[index], holdings[index], priors[index]), targets[index])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach()) * len(index)
    return total / len(paths)


def fit_policy(
    paths: np.ndarray,
    holdings: np.ndarray,
    priors: np.ndarray,
    targets: np.ndarray,
    training_days: int,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> TrajectoryPolicyFlow:
    torch.manual_seed(seed)
    policy = TrajectoryPolicyFlow(
        assets=paths.shape[-1], horizon=paths.shape[-2], hidden=args.policy_hidden,
        embedding_dim=args.condition_embedding_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    tensor_paths = torch.from_numpy(paths).float().to(device)
    tensor_holdings = torch.from_numpy(holdings).float().to(device)
    tensor_priors = torch.from_numpy(priors).float().to(device)
    tensor_targets = torch.from_numpy(targets).float().to(device)
    train_slice = slice(0, training_days)
    validation_slice = slice(training_days, len(paths))
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    best_loss, stale = float("inf"), 0
    best_state = copy.deepcopy(policy.state_dict())
    for _ in range(args.epochs):
        policy.train()
        train_batches(
            policy, optimizer, tensor_paths[train_slice], tensor_holdings[train_slice],
            tensor_priors[train_slice], tensor_targets[train_slice], args.batch_size, generator,
        )
        policy.eval()
        with torch.no_grad():
            validation_loss = float(cross_entropy_plan(
                policy(tensor_paths[validation_slice], tensor_holdings[validation_slice], tensor_priors[validation_slice]),
                tensor_targets[validation_slice],
            ))
        if validation_loss < best_loss - 1e-7:
            best_loss, stale = validation_loss, 0
            best_state = copy.deepcopy(policy.state_dict())
        else:
            stale += 1
            if stale >= args.patience:
                break
    policy.load_state_dict(best_state)
    return policy.eval()


def collect_on_policy_training(
    policy: TrajectoryPolicyFlow,
    paths: np.ndarray,
    realized: np.ndarray,
    initial_holding: np.ndarray,
    initial_prior: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """DAgger states and freshly solved teacher actions at those states."""
    holdings, priors, targets, selected_paths = [], [], [], []
    held, prior = initial_holding.copy(), initial_prior.copy()
    cost = args.transaction_cost_bps / 10_000
    selected = set(np.linspace(
        0, len(paths) - 1, min(args.dagger_max_days, len(paths)), dtype=int
    ).tolist())
    for day, (scenario_paths, actual) in enumerate(zip(paths, realized)):
        with torch.no_grad():
            plan = policy(
                torch.from_numpy(scenario_paths[None]).float().to(device),
                torch.from_numpy(held[None]).float().to(device),
                torch.from_numpy(prior[None]).float().to(device),
            ).squeeze(0).cpu().numpy()
        if day in selected:
            teacher = optimize_trajectory_policy(
                scenario_paths, held, cvar_weight=args.scenario_cvar_weight,
                transaction_cost=cost, alpha=args.cvar_alpha, steps=args.optimizer_steps,
                learning_rate=args.optimizer_lr, device=device,
            )
            selected_paths.append(scenario_paths)
            holdings.append(held.copy())
            priors.append(prior.copy())
            targets.append(teacher)
        held = execute_first_target(held, plan[0], actual, cost)[-1]
        prior = np.vstack([plan[1:], plan[-1:]])
    return np.stack(selected_paths), np.stack(holdings), np.stack(priors), np.stack(targets)


def dagger_finetune(
    policy: TrajectoryPolicyFlow,
    base_paths: np.ndarray,
    base_holdings: np.ndarray,
    base_priors: np.ndarray,
    base_targets: np.ndarray,
    on_paths: np.ndarray,
    on_holdings: np.ndarray,
    on_priors: np.ndarray,
    on_targets: np.ndarray,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> TrajectoryPolicyFlow:
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(seed + 9000)
    datasets = [
        (torch.from_numpy(base_paths).float().to(device), torch.from_numpy(base_holdings).float().to(device), torch.from_numpy(base_priors).float().to(device), torch.from_numpy(base_targets).float().to(device)),
        (torch.from_numpy(on_paths).float().to(device), torch.from_numpy(on_holdings).float().to(device), torch.from_numpy(on_priors).float().to(device), torch.from_numpy(on_targets).float().to(device)),
    ]
    policy.train()
    for _ in range(args.dagger_epochs):
        for path_tensor, holdings, priors, targets in datasets:
            train_batches(policy, optimizer, path_tensor, holdings, priors, targets, args.batch_size, generator)
    return policy.eval()


def evaluate_state_aligned(
    policy: TrajectoryPolicyFlow,
    paths: np.ndarray,
    realized: np.ndarray,
    dates: pd.Series,
    legacy_teacher: np.ndarray,
    initial: np.ndarray,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, float], pd.DataFrame]:
    held = initial.copy()
    prior = np.repeat(initial[None], paths.shape[2], axis=0)
    cost_rate = args.transaction_cost_bps / 10_000
    rows, states, priors, on_teachers, predictions = [], [], [], [], []
    for day, (scenario_paths, actual, date) in enumerate(zip(paths, realized, dates)):
        with torch.no_grad():
            plan = policy(
                torch.from_numpy(scenario_paths[None]).float().to(device),
                torch.from_numpy(held[None]).float().to(device),
                torch.from_numpy(prior[None]).float().to(device),
            ).squeeze(0).cpu().numpy()
        on_teacher = optimize_trajectory_policy(
            scenario_paths, held, cvar_weight=args.scenario_cvar_weight,
            transaction_cost=cost_rate, alpha=args.cvar_alpha, steps=args.optimizer_steps,
            learning_rate=args.optimizer_lr, device=device,
        )
        policy_objective = trajectory_plan_utility(
            scenario_paths, plan, held,
            cvar_weight=args.scenario_cvar_weight,
            transaction_cost=cost_rate,
            alpha=args.cvar_alpha,
        )
        teacher_objective = trajectory_plan_utility(
            scenario_paths, on_teacher, held,
            cvar_weight=args.scenario_cvar_weight,
            transaction_cost=cost_rate,
            alpha=args.cvar_alpha,
        )
        states.append(held.copy())
        priors.append(prior.copy())
        predictions.append(plan)
        on_teachers.append(on_teacher)
        gross, cost, net, held = execute_first_target(held, plan[0], actual, cost_rate)
        rows.append({
            "date": date.date().isoformat(), "index": day, "method": "Trajectory Policy Flow",
            "gross_return": gross, "turnover": cost / cost_rate if cost_rate else 0.,
            "transaction_cost": cost, "net_return": net,
            "legacy_teacher_l1": float(np.abs(plan[0] - legacy_teacher[day, 0]).sum()),
            "on_policy_teacher_l1": float(np.abs(plan[0] - on_teacher[0]).sum()),
            "on_policy_plan_l1": float(np.abs(plan - on_teacher).sum(axis=1).mean()),
            "policy_scenario_utility": policy_objective["utility"],
            "teacher_on_policy_scenario_utility": teacher_objective["utility"],
            "on_policy_teacher_utility_gap": teacher_objective["utility"] - policy_objective["utility"],
            "policy_expected_five_day_return": policy_objective["expected_cumulative_return"],
            "teacher_expected_five_day_return": teacher_objective["expected_cumulative_return"],
            "policy_scenario_five_day_cvar": policy_objective["cvar"],
            "teacher_scenario_five_day_cvar": teacher_objective["cvar"],
            "policy_hhi": float(np.square(plan[0]).sum()),
            "teacher_on_policy_hhi": float(np.square(on_teacher[0]).sum()),
            "policy_minus_teacher_hhi": float(np.square(plan[0]).sum() - np.square(on_teacher[0]).sum()),
        })
        prior = np.vstack([plan[1:], plan[-1:]])
    permutation = np.random.default_rng(seed + 12_000).permutation(len(paths))
    shuffled_errors = []
    with torch.no_grad():
        for day in range(len(paths)):
            shuffled = policy(
                torch.from_numpy(paths[permutation[day]][None]).float().to(device),
                torch.from_numpy(states[day][None]).float().to(device),
                torch.from_numpy(priors[day][None]).float().to(device),
            ).squeeze(0).cpu().numpy()
            shuffled_errors.append(np.abs(shuffled[0] - on_teachers[day][0]).sum())
    frame = pd.DataFrame(rows)
    metrics = summarize_returns(rows, args.cvar_alpha).iloc[0].to_dict()
    weights = np.stack(predictions)[:, 0]
    metrics.update({
        "legacy_teacher_l1": float(frame.legacy_teacher_l1.mean()),
        "on_policy_teacher_l1": float(frame.on_policy_teacher_l1.mean()),
        "on_policy_plan_l1": float(frame.on_policy_plan_l1.mean()),
        "shuffled_on_policy_l1": float(np.mean(shuffled_errors)),
        "shuffled_minus_actual_l1": float(np.mean(shuffled_errors) - frame.on_policy_teacher_l1.mean()),
        "on_policy_teacher_utility_gap": float(frame.on_policy_teacher_utility_gap.mean()),
        "policy_scenario_utility": float(frame.policy_scenario_utility.mean()),
        "teacher_on_policy_scenario_utility": float(frame.teacher_on_policy_scenario_utility.mean()),
        "policy_expected_five_day_return": float(frame.policy_expected_five_day_return.mean()),
        "teacher_expected_five_day_return": float(frame.teacher_expected_five_day_return.mean()),
        "policy_scenario_five_day_cvar": float(frame.policy_scenario_five_day_cvar.mean()),
        "teacher_scenario_five_day_cvar": float(frame.teacher_scenario_five_day_cvar.mean()),
        "policy_hhi": float(frame.policy_hhi.mean()),
        "teacher_on_policy_hhi": float(frame.teacher_on_policy_hhi.mean()),
        "policy_minus_teacher_hhi": float(frame.policy_minus_teacher_hhi.mean()),
        "average_max_industry_weight": float(weights.max(axis=1).mean()),
        "peak_industry_weight": float(weights.max()),
        "effective_assets": float(np.mean(1 / np.sum(weights**2, axis=1))),
    })
    metrics.pop("method", None)
    return metrics, frame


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
    parser.add_argument(
        "--allow-protected-holdout",
        action="store_true",
        help="Explicitly allow a final evaluation to enter the protected holdout.",
    )
    parser.add_argument("--scenarios", type=int, default=128)
    parser.add_argument("--market-flow-steps", type=int, default=40)
    parser.add_argument("--date-batch-size", type=int, default=8)
    parser.add_argument("--policy-hidden", type=int, default=128)
    parser.add_argument("--condition-embedding-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--dagger-epochs", type=int, default=50)
    parser.add_argument("--dagger-max-days", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--cvar-alpha", type=float, default=.05)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.)
    parser.add_argument("--optimizer-steps", type=int, default=80)
    parser.add_argument("--optimizer-lr", type=float, default=.08)
    parser.add_argument("--scenario-cvar-weight", type=float, default=.10)
    parser.add_argument("--market-seed", type=int, default=20261123)
    parser.add_argument("--seeds", default="20261123,20261124,20261125,20261126,20261127")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", default="artifacts/trajectory_state_aligned_ablation_runs.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    lengths = sorted({int(value) for value in args.training_days.split(",")})
    seeds = [int(value) for value in args.seeds.split(",")]
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"
    if args.device != "auto": device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available(): raise ValueError("CUDA unavailable")
    device = torch.device(device_name)
    random.seed(args.market_seed); np.random.seed(args.market_seed); torch.manual_seed(args.market_seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    validation_end = int(checkpoint["val_end"])
    test_start, test_end = validation_end + args.test_offset, validation_end + args.test_offset + args.test_days
    if not args.allow_protected_holdout and test_end > validation_end + args.holdout_offset:
        raise ValueError("test enters protected holdout")
    frame = pd.read_csv(args.data, parse_dates=["date"], nrows=test_end).sort_values("date").reset_index(drop=True)
    if not args.allow_protected_holdout and frame.date.iloc[-1] >= pd.Timestamp(args.holdout_start):
        raise ValueError("test reaches protected holdout")
    raw = frame[checkpoint["cols"]].to_numpy(np.float32)
    check_range(test_start, args.test_days, len(frame))
    assets, horizon, window = raw.shape[1], int(checkpoint.get("horizon", 1)), int(checkpoint["L"])
    start = validation_end - args.validation_days - max(lengths)
    all_indices, test_indices = np.arange(start, validation_end), np.arange(test_start, test_end)
    mean, scale = checkpoint["mu"].numpy(), checkpoint["sd"].numpy()
    standardized = (raw - mean) / scale
    market = VectorField(window * assets, horizon * assets, encoder=checkpoint.get("encoder", "mlp"), window=window, assets=assets).to(device)
    market.load_state_dict(checkpoint["model"]); market.eval()
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    scenario_cache = output.with_name(f"{output.stem}_scenario_cache.npz")
    teacher_cache = output.with_name(f"{output.stem}_teacher_cache.npz")
    if scenario_cache.exists():
        print(f"loading scenario cache {scenario_cache}", flush=True)
        all_paths = load_panel(scenario_cache, "all_paths", frame, checkpoint, start, len(all_indices), args.scenarios)
        test_paths = load_panel(scenario_cache, "test_paths", frame, checkpoint, test_start, len(test_indices), args.scenarios)
    else:
        print(f"sampling unified {args.scenarios}-scenario panels train={len(all_indices)} test={len(test_indices)}", flush=True)
        _, all_paths = sample_scenario_panel(market, standardized, all_indices, mean, scale, window, horizon, assets, args.scenarios, args.market_flow_steps, args.date_batch_size, device)
        _, test_paths = sample_scenario_panel(market, standardized, test_indices, mean, scale, window, horizon, assets, args.scenarios, args.market_flow_steps, args.date_batch_size, device)
        np.savez_compressed(scenario_cache, all_paths=all_paths, test_paths=test_paths,
                            all_indices=all_indices, test_indices=test_indices,
                            all_dates=frame.date.iloc[all_indices].dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
                            test_dates=frame.date.iloc[test_indices].dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
                            asset_columns=np.asarray(checkpoint["cols"], dtype=str))
    equal = np.full(assets, 1 / assets, dtype=np.float32)
    if teacher_cache.exists():
        print(f"loading teacher cache {teacher_cache}", flush=True)
        _, all_holdings, all_priors, all_targets = load_training_bundle(
            scenario_cache, teacher_cache, frame, checkpoint, start, len(all_indices), args.scenarios)
        with np.load(teacher_cache) as cache:
            if "test_indices" not in cache or not np.array_equal(cache["test_indices"], test_indices):
                # Legacy test teacher is tied to its entire original test panel.
                from .scenario_alignment import source_config
                original = source_config(teacher_cache)
                if (args.test_offset != original["test_offset"] or args.test_days != original["test_days"]):
                    raise ValueError("cached test teacher dates differ from requested interval")
            test_legacy_teacher = cache["test_legacy_teacher"]
    else:
        print("building shared strict self-financing teacher histories", flush=True)
        all_holdings, all_priors, all_targets = teacher_rollout(all_paths, raw[all_indices], equal, args, device)
        _, _, test_legacy_teacher = teacher_rollout(test_paths, raw[test_indices], equal, args, device)
        np.savez_compressed(
            teacher_cache, all_holdings=all_holdings, all_priors=all_priors,
            all_targets=all_targets, test_legacy_teacher=test_legacy_teacher,
            all_indices=all_indices, test_indices=test_indices,
            all_dates=frame.date.iloc[all_indices].dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        )
    daily_path = output.with_name(f"{output.stem}_daily.csv")
    if output.exists():
        run_rows = pd.read_csv(output).to_dict("records")
        completed = {(int(row["training_days"]), int(row["seed"])) for row in run_rows}
    else:
        run_rows, completed = [], set()
    daily_frames = [pd.read_csv(daily_path)] if daily_path.exists() else []
    config = {**vars(args), "training_days": lengths, "strict_self_financing": True, "on_policy_teacher": True, "unified_scenarios": args.scenarios}
    output.with_name(f"{output.stem}_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for length in lengths:
        begin = len(all_paths) - args.validation_days - length
        paths, holdings, priors, targets = (array[begin:] for array in (all_paths, all_holdings, all_priors, all_targets))
        realized = raw[all_indices[begin:]]
        for seed in seeds:
            if (length, seed) in completed:
                print(f"skipping completed days={length} seed={seed}", flush=True)
                continue
            print(f"training strict trajectory days={length} seed={seed}", flush=True)
            policy = fit_policy(paths, holdings, priors, targets, length, args, seed, device)
            on_paths, on_holdings, on_priors, on_targets = collect_on_policy_training(
                policy, paths[:length], realized[:length], holdings[0], priors[0], args, device
            )
            policy = dagger_finetune(
                policy, paths[:length], holdings[:length], priors[:length], targets[:length],
                on_paths, on_holdings, on_priors, on_targets, args, seed, device,
            )
            metrics, daily = evaluate_state_aligned(
                policy, test_paths, raw[test_indices], frame.date.iloc[test_indices],
                test_legacy_teacher, equal, args, seed, device,
            )
            metrics.update({"training_days": length, "seed": seed})
            run_rows.append(metrics)
            daily.insert(1, "training_days", length); daily.insert(2, "seed", seed)
            daily_frames.append(daily)
            # Persist after every seed so interruption loses at most one run.
            pd.DataFrame(run_rows).to_csv(output, index=False)
            pd.concat(daily_frames, ignore_index=True).to_csv(daily_path, index=False)
    runs = pd.DataFrame(run_rows); runs.to_csv(output, index=False)
    columns = ["legacy_teacher_l1", "on_policy_teacher_l1", "on_policy_plan_l1", "shuffled_on_policy_l1", "shuffled_minus_actual_l1", "on_policy_teacher_utility_gap", "policy_scenario_utility", "teacher_on_policy_scenario_utility", "policy_expected_five_day_return", "teacher_expected_five_day_return", "policy_scenario_five_day_cvar", "teacher_scenario_five_day_cvar", "policy_hhi", "teacher_on_policy_hhi", "policy_minus_teacher_hhi", "annualized_net_return", "net_sharpe", "cvar_5", "five_day_cvar_5", "maximum_drawdown", "average_turnover", "average_max_industry_weight", "effective_assets"]
    result = runs.groupby("training_days")[columns].agg(["mean", "std"])
    result.columns = [f"{a}_{b}" for a, b in result.columns]
    result.reset_index().to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    pd.concat(daily_frames, ignore_index=True).to_csv(daily_path, index=False)
    print(result.reset_index().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

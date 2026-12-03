"""Server-side development evaluation for closed-loop residual controllers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import load_ff10
from ..models import AssetTokenResidualFlow, DirectAssetTokenFlow, ResidualTrajectoryFlow, TrajectoryPolicyFlow
from .closed_loop import PlanState, choose_action, execute_action
from .closed_loop_residual_nft import feedback_sequence, model_candidate, policy_plan, build_momentum_paths
from .risk_state import risk_feedback
from .trajectory import execute_first_target
from .trajectory_policy_compare import summary as summarize_returns
from .scenario_alignment import check_range, load_panel
from .ewma_teacher import ewma_target, risk_budget_target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--market-checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--controller", default="artifacts/closed_loop_residual_nft_full.pt")
    parser.add_argument(
        "--scenario-cache",
        default="artifacts/trajectory_long_holdout_5000_s500_scenario_cache.npz",
    )
    parser.add_argument("--condition-source", choices=["market", "momentum60"], default="market")
    parser.add_argument("--momentum-lookback", type=int, default=60)
    parser.add_argument("--test-offset", type=int, default=400)
    parser.add_argument("--test-days", type=int, default=1000)
    parser.add_argument("--proposal-scenarios", type=int, default=250)
    parser.add_argument("--scoring-scenarios", type=int, default=250)
    parser.add_argument("--residual-flow-steps", type=int, default=20)
    parser.add_argument("--gate-bootstrap-samples", type=int, default=256)
    parser.add_argument("--gate-confidence", type=float, default=0.95)
    parser.add_argument("--gate-mode", choices=["none", "expected", "strict"], default=None,
                        help="Default: inherit the saved training controller's gate.")
    parser.add_argument("--latent-mode", choices=["daily", "plan"], default=None,
                        help="Default: inherit the saved controller's latent schedule.")
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--cvar-alpha", type=float, default=0.05)
    parser.add_argument("--risk-weight", type=float, default=0.10)
    parser.add_argument("--fixed-action-horizon", type=int, default=3)
    parser.add_argument("--volatility-days", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--out", default="artifacts/closed_loop_aligned_v3_evaluation.csv")
    return parser


def inverse_volatility(history: np.ndarray) -> np.ndarray:
    inverse = 1.0 / np.maximum(history.std(axis=0, ddof=1), 1e-8)
    return inverse / inverse.sum()


def record(
    rows: list[dict[str, object]],
    *,
    date: str,
    method: str,
    action: str,
    target: np.ndarray,
    gross: float,
    cost: float,
    net: float,
    cost_rate: float,
) -> None:
    rows.append({
        "date": date, "method": method, "action": action,
        "gross_return": gross, "turnover": cost / cost_rate if cost_rate else 0.0,
        "transaction_cost": cost, "net_return": net,
        "max_weight": float(np.max(target)), "hhi": float(np.square(target).sum()),
        "dominant_asset": int(np.argmax(target)),
    })


def load_models(
    controller_path: str, device: torch.device
) -> tuple[TrajectoryPolicyFlow, ResidualTrajectoryFlow, ResidualTrajectoryFlow, float, dict]:
    saved = torch.load(controller_path, map_location="cpu", weights_only=False)
    architecture = saved.get("config", {}).get("residual_architecture", "baseline")
    base = None
    if architecture != "direct_v3":
        base = TrajectoryPolicyFlow(
            assets=saved["assets"], horizon=saved["horizon"], hidden=saved["hidden"],
            embedding_dim=saved["embedding_dim"],
        ).to(device)
        base.load_state_dict(saved["base_policy"]); base.eval()
    residual_class = (DirectAssetTokenFlow if architecture == "direct_v3" else
                      ResidualTrajectoryFlow if architecture == "baseline" else AssetTokenResidualFlow)
    architecture_options = {"variant": architecture} if architecture in {"v3", "v4"} else {}
    if architecture == "direct_v3":
        architecture_options["risk_features"] = bool(saved.get("config", {}).get("direct_risk_features", False))
    residual_bc = residual_class(
        assets=saved["assets"], horizon=saved["horizon"], hidden=saved["hidden"],
        embedding_dim=saved["embedding_dim"], **architecture_options,
    ).to(device)
    residual_bc.load_state_dict(saved["residual_bc"]); residual_bc.eval()
    residual_nft = residual_class(
        assets=saved["assets"], horizon=saved["horizon"], hidden=saved["hidden"],
        embedding_dim=saved["embedding_dim"], **architecture_options,
    ).to(device)
    residual_nft.load_state_dict(saved["residual_nft"]); residual_nft.eval()
    return base, residual_bc, residual_nft, float(saved["eta"]), {
        **saved["config"], "checkpoint_selected_iteration": saved.get("selected_nft_iteration"),
    }


def evaluate_direct(args, paths, realized, dates, feedback, raw, start,
                    residual_bc, residual_nft, train_config, output, device,
                    columns):
    assets = paths.shape[-1]
    columns = list(columns)
    if len(columns) != assets:
        raise ValueError("asset columns disagree with scenario paths")
    bil_index = columns.index("BIL") if "BIL" in columns else None
    equal = np.full(assets, 1 / assets, dtype=np.float32)
    models = {"Direct V3 BC": residual_bc, "Direct V3 NFT": residual_nft}
    teacher_enabled = train_config.get("teacher_method") in {"ewma_inverse_vol", "ewma_risk_budget_net_excess_return"}
    names = ("Equal Weight", "Inverse Volatility", *models)
    if teacher_enabled:
        names += ("EWMA Teacher",)
    holdings = {name: equal.copy() for name in names}
    if teacher_enabled:
        decay = float(train_config["ewma_decay"])
        variance = np.maximum(np.var(raw[:60], axis=0), 1e-8)
        variances = np.empty_like(raw)
        for index, returns in enumerate(raw):
            variances[index] = variance
            variance = decay * variance + (1 - decay) * np.square(returns)
    states = {name: None for name in models}
    rows = []
    cost_rate = args.transaction_cost_bps / 10_000
    for day, (scenario_paths, actual, date) in enumerate(zip(paths, realized, dates)):
        controls = {
            "Equal Weight": equal,
            "Inverse Volatility": inverse_volatility(
                raw[max(0, start + day - args.volatility_days):start + day]),
        }
        if teacher_enabled:
            if train_config.get("teacher_method") == "ewma_risk_budget_net_excess_return":
                controls["EWMA Teacher"] = risk_budget_target(
                    raw[:start + day], holdings["EWMA Teacher"], decay=decay,
                    risk_budget=float(train_config.get("risk_budget", .10)),
                    max_weight=float(train_config.get("max_weight", .30)),
                    bil_cap=float(train_config.get("bil_cap", .20)),
                    bil_index=bil_index, cost=cost_rate)
            else:
                controls["EWMA Teacher"] = ewma_target(
                    raw[:start + day], holdings["EWMA Teacher"], decay=decay,
                    turnover_limit=float(train_config["ewma_turnover_limit"]),
                    momentum_weight=float(train_config["ewma_momentum_weight"]),
                    momentum_days=int(train_config["ewma_momentum_days"]),
                    variance=variances[start + day])
        for name, target in controls.items():
            gross, cost, net, holdings[name] = execute_first_target(
                holdings[name], target, actual, cost_rate)
            record(rows, date=date, method=name, action="TARGET", target=target,
                   gross=gross, cost=cost, net=net, cost_rate=cost_rate)
        for name, model in models.items():
            state = states[name]
            if state is None or state.expired:
                state = PlanState(np.repeat(holdings[name][None], model.horizon, axis=0))
                states[name] = state
            candidate = model_candidate(
                model, scenario_paths[:args.proposal_scenarios], holdings[name], state,
                feedback[day], args.seed + start + day, args, device)
            gross, cost, net, holdings[name], target = execute_action(
                state, "REVISE", holdings[name], actual, cost_rate, candidate)
            record(rows, date=date, method=name, action="REVISE", target=target,
                   gross=gross, cost=cost, net=net, cost_rate=cost_rate)
        if (day + 1) % args.save_every == 0:
            pd.DataFrame(rows).to_csv(output, index=False)
            print(f"completed {day + 1}/{len(paths)}", flush=True)
    daily = pd.DataFrame(rows)
    daily.to_csv(output, index=False)
    summary = summarize_returns(rows, args.cvar_alpha)
    extra = daily.groupby("method", sort=False).agg(
        average_max_weight=("max_weight", "mean"), average_hhi=("hhi", "mean")
    ).reset_index()
    summary = summary.merge(extra, on="method", how="left")
    summary.to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    output.with_name(f"{output.stem}_config.json").write_text(json.dumps({
        **vars(args), "architecture": "direct_v3", "test_dates": [dates[0], dates[-1]],
        "controller_train_dates": train_config["train_dates"],
        "controller_validation_dates": train_config["validation_dates"],
        "checkpoint_selected_iteration": train_config.get("checkpoint_selected_iteration"),
        "checkpoint_stage": train_config.get("stage", "unspecified"),
        "asset_columns": columns, "bil_index": bil_index,
        "absolute_test_start": start, "absolute_test_end": start + len(paths),
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    device = torch.device(args.device)
    market = torch.load(args.market_checkpoint, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data)); raw = frame[market["cols"]].to_numpy(np.float32)
    start = int(market["val_end"]) + args.test_offset
    check_range(start, args.test_days, len(raw))
    base_policy, residual_bc, residual_nft, eta, train_config = load_models(
        args.controller, device
    )
    # The controller config does not store the asset names. Use the market
    # checkpoint order for the BIL cap in the risk-budget teacher.
    train_config["cols"] = list(market["cols"])
    args.gate_mode = args.gate_mode or train_config.get("gate_mode", "strict")
    args.latent_mode = args.latent_mode or train_config.get("latent_mode", "daily")
    if args.condition_source != train_config.get("condition_source", "market"):
        raise ValueError("evaluation condition source differs from controller training")
    if start < int(train_config.get("validation_end", market["val_end"])):
        raise ValueError("evaluation overlaps controller training or validation")
    for name in ("transaction_cost_bps", "cvar_alpha", "risk_weight",
                 "proposal_scenarios", "scoring_scenarios"):
        if name in train_config and getattr(args, name) != train_config[name]:
            raise ValueError(f"evaluation {name} differs from training; use a separate matched experiment")
    if args.condition_source == "momentum60":
        paths = build_momentum_paths(
            raw, start, args.test_days, args.proposal_scenarios + args.scoring_scenarios,
            int(market["horizon"]), args.momentum_lookback, args.seed,
        )
    else:
        paths = load_panel(args.scenario_cache, "test_paths", frame, market, start,
                           args.test_days, args.proposal_scenarios + args.scoring_scenarios)
    realized = raw[start : start + len(paths)]
    dates = frame.date.iloc[start : start + len(paths)].dt.date.astype(str).to_numpy()
    feedback = feedback_sequence(paths, realized)
    if train_config.get("direct_risk_features", False):
        feedback = risk_feedback(feedback, raw, np.arange(start, start + len(paths)))
    if train_config.get("residual_architecture") == "direct_v3":
        output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
        evaluate_direct(args, paths, realized, dates, feedback, raw, start,
                        residual_bc, residual_nft, train_config, output, device,
                        list(market["cols"]))
        return
    assets = paths.shape[-1]; equal = np.full(assets, 1 / assets, dtype=np.float32)
    cost_rate = args.transaction_cost_bps / 10_000
    holdings = {name: equal.copy() for name in (
        "Equal Weight", "Inverse Volatility", "Daily Replanning",
        f"Fixed Horizon {args.fixed_action_horizon}", "Event Replanning",
        "Event Residual BC", "Event Residual NFT",
    )}
    plan_states: dict[str, PlanState | None] = {
        f"Fixed Horizon {args.fixed_action_horizon}": None,
        "Event Replanning": None, "Event Residual BC": None,
        "Event Residual NFT": None,
    }
    fixed_age = 0; rows: list[dict[str, object]] = []
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    residual_models = {"Event Residual BC": residual_bc, "Event Residual NFT": residual_nft}
    for day, (scenario_paths, actual, date) in enumerate(zip(paths, realized, dates)):
        # Traditional controls use the same post-return holdings accounting.
        traditional = {
            "Equal Weight": equal,
            "Inverse Volatility": inverse_volatility(
                raw[max(0, start + day - args.volatility_days) : start + day]
            ),
        }
        for name, target in traditional.items():
            gross, cost, net, held = execute_first_target(
                holdings[name], target, actual, cost_rate
            )
            holdings[name] = held
            record(rows, date=date, method=name, action="TARGET", target=target,
                   gross=gross, cost=cost, net=net, cost_rate=cost_rate)

        # Daily replanning is the current rolling baseline.
        name = "Daily Replanning"
        target_plan = policy_plan(
            base_policy, scenario_paths[: args.proposal_scenarios], holdings[name], device
        )
        gross, cost, net, held = execute_first_target(
            holdings[name], target_plan[0], actual, cost_rate
        )
        holdings[name] = held
        record(rows, date=date, method=name, action="REPLAN", target=target_plan[0],
               gross=gross, cost=cost, net=net, cost_rate=cost_rate)

        # Execute three dated rows before replanning.
        name = f"Fixed Horizon {args.fixed_action_horizon}"
        state = plan_states[name]
        if state is None or state.expired or fixed_age >= args.fixed_action_horizon:
            state = PlanState(policy_plan(
                base_policy, scenario_paths[: args.proposal_scenarios], holdings[name], device
            )); plan_states[name] = state; fixed_age = 0; action_label = "REPLAN"
        else:
            action_label = "KEEP"
        gross, cost, net, held, target = execute_action(
            state, "KEEP", holdings[name], actual, cost_rate
        )
        holdings[name] = held; fixed_age += 1
        record(rows, date=date, method=name, action=action_label, target=target,
               gross=gross, cost=cost, net=net, cost_rate=cost_rate)

        # All event controllers share the gate and scoring scenarios.
        for method_index, name in enumerate((
            "Event Replanning", "Event Residual BC", "Event Residual NFT"
        )):
            state = plan_states[name]
            if state is None or state.expired:
                state = PlanState(policy_plan(
                    base_policy, scenario_paths[: args.proposal_scenarios],
                    holdings[name], device,
                )); plan_states[name] = state
            aligned, mask = state.aligned()
            if name == "Event Replanning":
                candidate = policy_plan(
                    base_policy, scenario_paths[: args.proposal_scenarios],
                    holdings[name], device,
                )
            else:
                candidate = model_candidate(
                    residual_models[name], scenario_paths[: args.proposal_scenarios],
                    holdings[name], state, feedback[day],
                    args.seed + start + day, args, device,
                )
            action, gate = choose_action(
                scenario_paths[args.proposal_scenarios : args.proposal_scenarios + args.scoring_scenarios],
                aligned, mask, holdings[name], candidate,
                transaction_cost=cost_rate, eta=eta, alpha=args.cvar_alpha,
                risk_weight=args.risk_weight,
                bootstrap_samples=args.gate_bootstrap_samples,
                confidence=args.gate_confidence,
                rng=np.random.default_rng(args.seed + start + day),
                mode=args.gate_mode,
            )
            plan_age = state.age
            latent_id = (hashlib.sha256(state.latent_noise.tobytes()).hexdigest()[:12]
                         if state.latent_noise is not None else "")
            gross, cost, net, held, target = execute_action(
                state, action, holdings[name], actual, cost_rate, candidate
            )
            holdings[name] = held
            record(rows, date=date, method=name, action=action, target=target,
                   gross=gross, cost=cost, net=net, cost_rate=cost_rate)
            rows[-1].update(gate)
            rows[-1].update(plan_age=plan_age, latent_id=latent_id)
        if (day + 1) % args.save_every == 0:
            pd.DataFrame(rows).to_csv(output, index=False)
            print(f"completed {day + 1}/{len(paths)}", flush=True)
    daily = pd.DataFrame(rows); daily.to_csv(output, index=False)
    result = summarize_returns(rows, args.cvar_alpha)
    extra = daily.groupby("method", sort=False).agg(
        average_max_weight=("max_weight", "mean"), average_hhi=("hhi", "mean"),
        trade_rate=("turnover", lambda values: float((values > 1e-8).mean())),
        revise_rate=("action", lambda values: float((values == "REVISE").mean())),
        hold_rate=("action", lambda values: float((values == "HOLD").mean())),
        dominant_asset_switch_rate=("dominant_asset", lambda values: float(
            np.mean(values.to_numpy()[1:] != values.to_numpy()[:-1])) if len(values) > 1 else 0.0),
    ).reset_index()
    result = result.merge(extra, on="method", how="left")
    result.to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    config = {**vars(args), "eta": eta, "test_dates": [dates[0], dates[-1]],
              "controller_train_dates": train_config["train_dates"],
              "controller_validation_dates": train_config["validation_dates"],
              "absolute_test_start": start, "absolute_test_end": start + len(paths),
              "common_random_numbers": True, "protocol_version": "aligned_v3"}
    output.with_name(f"{output.stem}_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Evaluate one independent fold under multiple sampling seeds and Mean-K execution.

Modes
-----
single  : the historical protocol, one sampled plan per decision.
meanK   : K conditional candidate plans per REVISE decision; execute their mean.

Seeds only change candidate sampling at evaluation time; checkpoints are fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import run_counterfactual_nft as cf
import train_conditional_fold as protocol
from fold_data import resolve_data
from fintailflow.data import load_ff10
from fintailflow.models import ConditionalDirectAssetTokenFlow
from fintailflow.experiments.bc_constraints import (
    annualized_ex_ante_volatility, causal_ewma_covariances,
)
from fintailflow.experiments.closed_loop import PlanState
from fintailflow.experiments.closed_loop_evaluate import load_models
from fintailflow.experiments.closed_loop_residual_nft import feedback_sequence
from fintailflow.experiments.risk_state import risk_feedback
from fintailflow.experiments.scenario_alignment import load_panel
from fintailflow.experiments.trajectory import execute_first_target

ASSETS, HORIZON = 10, 5
ACTION_NAMES = ("HOLD", "KEEP", "REVISE")
ETF10 = ["SPY", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "GLD", "DBC", "BIL"]


def load_flow(saved, path, device):
    model = ConditionalDirectAssetTokenFlow(
        assets=10, horizon=5, hidden=saved["hidden"],
        embedding_dim=saved["embedding_dim"], risk_features=True,
        market_delta_dim=8).to(device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["flow"])
    return model.eval()


def mean_candidates(model, paths, held, state, feedback, seed, args, device, k):
    base, mask = state.aligned()
    generator = torch.Generator(device=device).manual_seed(seed)
    feedback_arr = np.asarray(feedback, dtype=np.float32)
    paths_arr = np.asarray(paths, dtype=np.float32)
    delta = np.array([feedback_arr.mean(), feedback_arr.std(),
                      paths_arr.mean(), paths_arr.std(),
                      paths_arr[..., 0].mean(), paths_arr[..., 0].std(),
                      float(state.age > 0), float(mask.sum())], dtype=np.float32)
    t = torch.as_tensor
    with torch.no_grad():
        if hasattr(model, "sample_plans_conditional"):
            plans = model.sample_plans_conditional(
                t(paths[None], dtype=torch.float32, device=device),
                t(held[None], dtype=torch.float32, device=device),
                t(base[None], dtype=torch.float32, device=device),
                t(feedback[None], dtype=torch.float32, device=device),
                t(mask[None], dtype=torch.float32, device=device),
                t(base[None], dtype=torch.float32, device=device),
                t(mask[None], dtype=torch.float32, device=device),
                t(np.array([[mask.sum()]], np.float32), dtype=torch.float32, device=device),
                t(delta[None], dtype=torch.float32, device=device),
                int(state.age > 0), samples=k, steps=args.residual_flow_steps,
                generator=generator, initial_noise=None)
        else:
            # CL-BC is a DirectAssetTokenFlow without a rolling adapter; the
            # single-sample path also falls back to plain sample_plans.
            plans = model.sample_plans(
                t(paths[None], dtype=torch.float32, device=device),
                t(held[None], dtype=torch.float32, device=device),
                t(base[None], dtype=torch.float32, device=device),
                t(feedback[None], dtype=torch.float32, device=device),
                t(mask[None], dtype=torch.float32, device=device),
                samples=k, steps=args.residual_flow_steps, generator=generator,
                initial_noise=None)
    return plans[0].cpu().numpy()  # [K,H,A]


def evaluate_mean(policy, label, gate_modules, paths, feedback, raw, cov, args, device, k):
    gate, plan_encoder, market_encoder, feat_mean, feat_std = gate_modules
    held = np.full(ASSETS, 1. / ASSETS, dtype=np.float32)
    state = None
    rows = []
    caps = np.full(ASSETS, .3); caps[ETF10.index("BIL")] = .2
    for day in range(args.test_days):
        index = int(args.test_start) + day
        if state is None or state.expired:
            state = PlanState(np.repeat(held[None], HORIZON, axis=0))
        aligned, mask = state.aligned()
        if state.age == 0:
            action_index = 2
            probabilities = np.array([0., 0., 1.], np.float32)
        else:
            action_index, probabilities = protocol.gate_decision(
                gate, plan_encoder, market_encoder, feat_mean, feat_std, held, aligned,
                mask, feedback[day], paths[day], 1, device)
        action = ACTION_NAMES[action_index]
        if action_index == 2:
            candidates = mean_candidates(policy, paths[day, :args.proposal_scenarios],
                                         held, state, feedback[day],
                                         args.seed + index, args, device, k)
            plan = candidates.mean(0)
            target = plan[0]
            state.revise(plan)
        elif action_index == 1:
            target = aligned[0]
        else:
            target = held
        gross, cost, net, held = execute_first_target(held, target, raw[index], args.cost)
        state.consume()
        vol = annualized_ex_ante_volatility(target, cov[index])
        rows.append(dict(date=protocol.raw_date(index), action=action,
                         hold_prob=probabilities[0], keep_prob=probabilities[1],
                         revise_prob=probabilities[2], gross_return=gross,
                         transaction_cost=cost, net_return=net, turnover=cost / args.cost,
                         ex_ante_volatility=vol,
                         risk_budget_violation=int(vol > .1 + 1e-8),
                         weight_cap_violation=int(np.any(target > caps + 1e-6) or
                                                  np.any(target < -1e-8)),
                         max_weight=float(target.max()),
                         bil_weight=float(target[ETF10.index("BIL")]),
                         hhi=float(np.square(target).sum())))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--modes", default="mean128")
    parser.add_argument("--gate-mode", choices=("g1_state", "fixed_5d", "both"), default="both")
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--seeds", default="0,1,2,3,4",
                        help="offsets added to the fold's base seed")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate-a", type=Path, default=None,
                        help="Override Gate A checkpoint (diagnostics)")
    parser.add_argument("--gate-b", type=Path, default=None,
                        help="Override Gate B checkpoint (diagnostics)")
    parser.add_argument("--gate-c", type=Path, default=None,
                        help="Override Gate C checkpoint (diagnostics)")
    options = parser.parse_args()

    run = options.run.resolve()
    config = json.loads((run / "conditional_config.json").read_text())
    device = torch.device(options.device)
    market = torch.load(run / "market.pt", map_location="cpu", weights_only=True)
    frame = load_ff10(resolve_data(run, options.data))
    protocol.frame_date = frame.date
    raw = frame[market["cols"]].to_numpy(np.float32)
    test_start, test_days = int(config["test_start"]), int(config["test_days"])
    if int(market["val_end"]) != test_start:
        raise ValueError("fold checkpoint test boundary mismatch")
    if options.split == "validation":
        start = int(config.get("val_start", test_start - 252))
        days = int(config.get("val_days", test_start - start))
        panel_key = "all_paths"
    else:
        start, days, panel_key = test_start, test_days, "test_paths"
    paths = load_panel(run / "scenarios.npz", panel_key, frame, market, start,
                       days, 128)
    realized = raw[start:start + days]
    feedback = risk_feedback(feedback_sequence(paths, realized), raw,
                             np.arange(start, start + days))
    covariance = causal_ewma_covariances(raw)

    import g1_state
    saved = torch.load(run / "on_policy_bc.pt", map_location="cpu", weights_only=False)
    nft = load_flow(saved, run / "conditional_nft.pt", device)
    gate = g1_state.load(run / "conditional_G1_state.pt", device)
    settings = SimpleNamespace(**config)
    settings.cost = float(settings.transaction_cost_bps) / 10_000
    settings.conditional_sampling = True
    settings.residual_flow_steps = int(settings.flow_steps)
    settings.latent_mode = "plan"
    settings.risk_budget = .10
    settings.risk_weight = .10
    settings.cvar_alpha = .05
    settings.test_start, settings.test_days = start, days
    seeds = [int(value) for value in options.seeds.split(",") if value.strip()]
    gate_modes = ("g1_state", "fixed_5d") if options.gate_mode == "both" else (options.gate_mode,)
    covariance = causal_ewma_covariances(raw)
    rows = []
    for seed_offset in seeds:
        for gate_mode in gate_modes:
            daily = pd.DataFrame(g1_state.replay(
                nft, paths, feedback, raw, start, settings, device, protocol,
                gate=gate if gate_mode == "g1_state" else None,
                covariance=covariance, mode=gate_mode, seed_offset=seed_offset))
            daily = daily.rename(columns={"bil_weight": "bil"})
            perf = cf.performance(daily.to_dict("records"), (paths, feedback, realized), settings)
            rows.append(dict(fold=run.parent.name, run_id=run.name, arm=gate_mode,
                             mode="mean128", seed_offset=seed_offset,
                             seed=settings.seed + seed_offset, **perf))
    frame_out = pd.DataFrame(rows)
    out = options.out or (run / "seed_comparison.csv")
    frame_out.to_csv(out, index=False)
    summary = frame_out.groupby(["fold", "arm", "mode"]).agg(
        n=("seed", "nunique"),
        annualized_mean=("annualized_net_return", "mean"),
        annualized_std=("annualized_net_return", "std"),
        annualized_min=("annualized_net_return", "min"),
        annualized_max=("annualized_net_return", "max"),
        sharpe_mean=("sharpe", "mean"),
        cvar_mean=("cvar_5", "mean"),
        mdd_mean=("maximum_drawdown", "mean"),
        turnover_mean=("average_turnover", "mean"),
        violation_mean=("risk_budget_violation_rate", "mean"),
    ).reset_index()
    summary.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    print(summary.to_string(index=False), flush=True)
    print(f"wrote {out} and {out.with_name(out.stem + '_summary.csv')}")


if __name__ == "__main__":
    main()

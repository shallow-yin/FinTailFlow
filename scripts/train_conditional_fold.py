"""Legacy strict fold-0 Conditional Rolling FM + 20-day NFT.

Use train_candidate_value_gate.py for the alternating candidate-value A/B/C
protocol. This entry point retains the historical soft-label Gate and NFT.

Stages
------
A: frozen trained conditional gate + original CL-BC flow.
B: same gate + Conditional Rolling FM adapters trained on the student's own
   closed-loop states with true remaining-plan masks and recomputed teachers.
C: B initialized from the FM-only checkpoint, then DiffusionNFT driven by real
   20-day closed-loop candidate rewards (candidate_rewards / rollout_branch).

Raw execution is used for all three arms: the selected target is traded as is,
with one 10 bps one-sided turnover charge per day.  The Market Flow scenario
panels and the gate are fixed across arms.
"""
from __future__ import annotations

import argparse
import random
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from fintailflow.data import load_ff10
from fintailflow.models import (
    ConditionalDirectAssetTokenFlow,
    MarketDeltaEncoder,
    PlanConditionEncoder,
    RollingGateHead,
)
from fintailflow.experiments.bc_constraints import (
    annualized_ex_ante_volatility,
    causal_ewma_covariances,
)
from fintailflow.conditional_training import gate_soft_cross_entropy
from fintailflow.experiments.closed_loop import PlanState, execute_action, realized_long_utility
from fintailflow.experiments.closed_loop_evaluate import load_models
from fintailflow.experiments.closed_loop_residual_nft import (
    bc_relative_probability,
    candidate_rewards,
    feedback_sequence,
    model_candidate,
    nft_loss,
    rollout_branch,
)
from fintailflow.experiments.ewma_teacher import risk_budget_moments, risk_budget_target
from fintailflow.experiments.risk_state import risk_feedback
from fintailflow.experiments.scenario_alignment import load_panel
from fintailflow.experiments.trajectory import execute_first_target
from fintailflow.experiments.trajectory_policy_compare import summary as summarize_returns

ASSETS, HORIZON = 10, 5
ACTION_NAMES = ("HOLD", "KEEP", "REVISE")
ETF10 = ["SPY", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "GLD", "DBC", "BIL"]


def gate_features(hold, aligned, mask, feedback, paths, mode,
                  plan_encoder, market_encoder):
    """Exact feature layout used when the frozen gate was trained."""
    q = np.concatenate([hold, aligned.reshape(-1), mask, np.asarray(feedback).reshape(-1),
                        paths.mean((0, 1)), paths.std((0, 1)),
                        np.array([mode], np.float32)])
    encoder_device = next(plan_encoder.parameters()).device
    with torch.no_grad():
        plan = torch.tensor(aligned[None], dtype=torch.float32, device=encoder_device)
        pm = torch.tensor(mask[None], dtype=torch.float32, device=encoder_device)
        pe = plan_encoder(plan, pm, pm.sum(-1, keepdim=True)).squeeze(0).cpu().numpy()
        delta = np.array([np.asarray(feedback).mean(), np.asarray(feedback).std(),
                          paths.mean(), paths.std(), paths[:, :, 0].mean(),
                          paths[:, :, 0].std(), float(mode), float(mask.sum())], np.float32)
        me = market_encoder(torch.tensor(delta[None], device=encoder_device)).squeeze(0).cpu().numpy()
    return np.concatenate([q, pe, me]).astype(np.float32)


def flow_delta(panel, feedback, age, mask):
    """Causal, date-aligned market/plan delta consumed by the rolling adapter."""
    panel = np.asarray(panel, dtype=np.float32)
    feedback = np.asarray(feedback, dtype=np.float32)
    return np.array([feedback.mean(), feedback.std(), panel.mean(), panel.std(),
                     panel[..., 0].mean(), panel[..., 0].std(),
                     float(age > 0), float(mask.sum())], dtype=np.float32)


def load_gate(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    mean = np.asarray(saved["feature_mean"], dtype=np.float32)
    std = np.asarray(saved["feature_std"], dtype=np.float32)
    gate = RollingGateHead(len(mean), hidden=128).to(device)
    gate.load_state_dict(saved["gate"]); gate.eval()
    plan_encoder = PlanConditionEncoder(assets=ASSETS, horizon=HORIZON,
                                        embedding_dim=32, hidden=64).to(device)
    plan_encoder.load_state_dict(saved["plan_encoder"]); plan_encoder.eval()
    market_encoder = MarketDeltaEncoder(input_dim=8, embedding_dim=32, hidden=64).to(device)
    market_encoder.load_state_dict(saved["market_encoder"]); market_encoder.eval()
    for module in (gate, plan_encoder, market_encoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return gate, plan_encoder, market_encoder, mean, std


def gate_decision(gate, plan_encoder, market_encoder, mean, std, hold, aligned, mask,
                  feedback, paths, mode, device):
    x = gate_features(hold, aligned, mask, feedback, paths, mode,
                      plan_encoder, market_encoder)
    z = (x - mean) / np.maximum(std, 1e-6)
    with torch.no_grad():
        probabilities = torch.softmax(
            gate.logits(torch.tensor(z[None], dtype=torch.float32, device=device)), -1
        ).cpu().numpy()[0]
    return int(probabilities.argmax()), probabilities


def action_utility(panel, schedule, holdings, cost):
    """Log mean wealth of one HOLD/KEEP/REVISE schedule on the scoring panel."""
    panel = np.asarray(panel, dtype=np.float64)
    schedule = np.asarray(schedule, dtype=np.float64)
    held = np.repeat(np.asarray(holdings, dtype=np.float64)[None], len(panel), axis=0)
    wealth = np.ones(len(panel))
    for day, target in enumerate(schedule):
        turnover = .5 * np.abs(target[None] - held).sum(axis=1)
        gross = panel[:, day] @ target
        wealth *= (1 - cost * turnover) * (1 + gross)
        held = target[None] * (1 + panel[:, day]) / (1 + gross)[:, None]
    return float(np.log(np.maximum(wealth, 1e-8)).mean())


def validation_gate_metrics(gate, records, mean, std, temperature, device):
    """Held-out gate diagnostics using the frozen training temperature."""
    features = (np.stack([r["features"] for r in records]) - mean) / np.maximum(std, 1e-6)
    x = torch.tensor(features, dtype=torch.float32, device=device)
    utility = torch.tensor(np.stack([r["utilities"] for r in records]),
                           dtype=torch.float32, device=device)
    labels = torch.softmax(utility / float(temperature), dim=-1)
    with torch.no_grad():
        probability = torch.softmax(gate.logits(x), dim=-1)
    positive = labels.clamp_min(1e-12)
    entropy = float(-(positive * positive.log()).sum(-1).mean())
    label_action = utility.argmax(-1)
    gate_action = probability.argmax(-1)
    ranges = (utility.max(-1).values - utility.min(-1).values).cpu().numpy()

    def rates(actions):
        return [float((actions == index).float().mean()) for index in range(3)]

    label_rates = rates(label_action)
    gate_rates = rates(gate_action)
    return {
        "temperature": float(temperature),
        "label_entropy": entropy,
        "action_accuracy": float((gate_action == label_action).float().mean()),
        "gate_confidence": float(probability.max(-1).values.mean()),
        "utility_range_median": float(np.median(ranges)),
        "label_hold": label_rates[0], "label_keep": label_rates[1],
        "label_revise": label_rates[2],
        "gate_hold": gate_rates[0], "gate_keep": gate_rates[1],
        "gate_revise": gate_rates[2],
    }


def resolve_gate_label_temperature(records, args):
    """One global temperature from the training-state median utility range."""
    spec = args.gate_label_temperature
    if isinstance(spec, str):
        mode = spec.strip().lower()
        if mode in {"median-range", "median_range", "auto"}:
            utility = np.stack([r["utilities"] for r in records]).astype(np.float64)
            ranges = utility.max(axis=1) - utility.min(axis=1)
            temperature = float(np.median(ranges))
            if temperature <= 0:
                raise ValueError("median training utility range must be positive")
            stats = {
                "median": temperature, "mean": float(ranges.mean()),
                "p10": float(np.quantile(ranges, .10)),
                "p25": float(np.quantile(ranges, .25)),
                "p75": float(np.quantile(ranges, .75)),
                "p90": float(np.quantile(ranges, .90)),
                "states": int(len(records)),
            }
            args.gate_label_temperature = temperature
            args.gate_label_temperature_mode = "median-range"
            args.gate_label_temperature_stats = stats
            print({"gate_label_temperature": stats}, flush=True)
            return temperature
        try:
            spec = float(spec)
        except ValueError as exc:
            raise ValueError(
                f"unknown gate label temperature {spec!r}; use a positive float or 'median-range'"
            ) from exc
    temperature = float(spec)
    if temperature <= 0:
        raise ValueError("gate label temperature must be positive")
    if not hasattr(args, "gate_label_temperature_mode"):
        args.gate_label_temperature_mode = "fixed"
    return temperature


def gate_metrics(gate, anchor, x, utility, labels, temperature):
    """Training-state label/gate diagnostics reported with every gate update."""
    with torch.no_grad():
        trained_probability = torch.softmax(gate.logits(x), dim=-1)
        anchor_probability = torch.softmax(anchor.logits(x), dim=-1)
        positive = labels.clamp_min(1e-12)
        entropy = -(positive * positive.log()).sum(-1).mean()
        label_action = utility.argmax(-1)
        trained_action = trained_probability.argmax(-1)
        anchor_action = anchor_probability.argmax(-1)
        accuracy = (trained_action == label_action).float().mean()
        anchor_accuracy = (anchor_action == label_action).float().mean()

        def rates(actions):
            return [float((actions == index).float().mean()) for index in range(3)]

        label_rates = rates(label_action)
        gate_rates = rates(trained_action)
    return {
        "label_temperature": float(temperature),
        "label_entropy": float(entropy),
        "action_accuracy": float(accuracy),
        "anchor_action_accuracy": float(anchor_accuracy),
        "label_hold": label_rates[0], "label_keep": label_rates[1],
        "label_revise": label_rates[2],
        "gate_hold": gate_rates[0], "gate_keep": gate_rates[1],
        "gate_revise": gate_rates[2],
    }


def train_gate(gate, anchor, records, mean, std, args, device):
    """Supervised gate update with a KL anchor to the previous gate."""
    for parameter in gate.parameters():
        parameter.requires_grad_(True)
    features = (np.stack([r["features"] for r in records]) - mean) / np.maximum(std, 1e-6)
    x = torch.tensor(features, dtype=torch.float32, device=device)
    utility = torch.tensor(np.stack([r["utilities"] for r in records]),
                           dtype=torch.float32, device=device)
    temperature = resolve_gate_label_temperature(records, args)
    labels = torch.softmax(utility / temperature, dim=-1)
    with torch.no_grad():
        anchor_probability = torch.softmax(anchor.logits(x), dim=-1).clamp_min(1e-8)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=args.gate_lr)
    gate.train()
    ce_total = kl_total = 0.0
    batches = 0
    for _ in range(args.gate_epochs):
        order = torch.randperm(len(x), device=device)
        for offset in range(0, len(x), args.gate_batch):
            selected = order[offset:offset + args.gate_batch]
            logits = gate.logits(x[selected])
            ce = gate_soft_cross_entropy(logits, labels[selected])
            probability = torch.softmax(logits, dim=-1).clamp_min(1e-8)
            kl = (probability * (probability.log()
                                 - anchor_probability[selected].log())).sum(-1).mean()
            loss = ce + args.gate_kl_weight * kl
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            optimizer.step()
            ce_total += float(ce); kl_total += float(kl); batches += 1
    gate.eval()
    stats = {"gate_ce": ce_total / max(batches, 1),
             "gate_kl": kl_total / max(batches, 1)}
    stats.update(gate_metrics(gate, anchor, x, utility, labels, temperature))
    return stats


def collect_student(flow, gate, plan_encoder, market_encoder, mean, std,
                    paths, feedback, realized, raw, teacher_moments, days,
                    seed, args, device, start_index=None):
    if start_index is None:
        start_index = int(getattr(args, "train_start", 60))
    """Roll the student through the dates and record real states.

    The plan is revised exactly when REVISE is executed; the remaining plan,
    mask and age therefore come from the student's own trajectory.  The teacher
    target is recomputed from the holdings at every decision date.
    """
    held = np.full(ASSETS, 1 / ASSETS, dtype=np.float32)
    state = None
    records, daily = [], []
    for day in range(days):
        index = start_index + day
        if state is None or state.expired:
            state = PlanState(np.repeat(held[None], HORIZON, axis=0))
        aligned, mask = state.aligned()
        count = int(mask.sum())
        candidate = model_candidate(flow, paths[day, :args.proposal_scenarios], held,
                                    state, feedback[day], seed + index, args, device)
        age = state.age
        if age == 0:
            action_index = 2
            probabilities = np.zeros(3, dtype=np.float32)
            probabilities[2] = 1.0
        elif gate is None:
            action_index = 0  # fixed five-day collector permits natural drift
            probabilities = np.array([1., 0., 0.], dtype=np.float32)
        else:
            action_index, probabilities = gate_decision(
                gate, plan_encoder, market_encoder, mean, std, held, aligned, mask,
                feedback[day], paths[day], int(age > 0), device)
        action = ACTION_NAMES[action_index]
        target = (candidate[0] if action == "REVISE" else
                  aligned[0] if action == "KEEP" else held)
        teacher = risk_budget_target(
            raw[:index], held, decay=.94, risk_budget=.1,
            max_weight=.3, bil_cap=.2, bil_index=ETF10.index("BIL"), cost=args.cost,
            moments=(teacher_moments[0][index], teacher_moments[1][index]))
        scoring = paths[day, args.proposal_scenarios:
                        args.proposal_scenarios + args.scoring_scenarios]
        schedules = (np.repeat(held[None], count, axis=0),
                     aligned[:count], candidate[:count])
        utilities = np.array([action_utility(scoring, schedule, held, args.cost)
                              for schedule in schedules], dtype=np.float32)
        features = (gate_features(held, aligned, mask, feedback[day], paths[day],
                                 int(age > 0), plan_encoder, market_encoder)
                    if gate is not None else None)
        records.append({
            "index": index, "panel": paths[day, :args.proposal_scenarios].copy(),
            "holdings": held.copy(), "base": aligned.copy(), "mask": mask.copy(),
            "feedback": feedback[day].copy(),
            "target": np.repeat(teacher[None], HORIZON, axis=0),
            "action": action, "age": age, "probabilities": probabilities,
            "delta": flow_delta(paths[day, :args.proposal_scenarios], feedback[day],
                                age, mask),
            "features": features, "utilities": utilities,
        })
        gross, cost, net, held = execute_first_target(held, target, realized[day], args.cost)
        daily.append({"date": str(raw_date(index)), "action": action,
                      "gross_return": gross, "transaction_cost": cost,
                      "net_return": net, "turnover": cost / args.cost})
        if action == "REVISE":
            state.revise(candidate)
            if not np.allclose(state.plan[age:age + count], candidate[:count]):
                raise AssertionError("remaining plan was not updated by REVISE")
        state.consume()
    return records, daily


def raw_date(index):
    import datetime
    return datetime.date.fromisoformat(str(frame_date.iloc[index])[:10])


def adapters(flow):
    return [(name, p) for name, p in flow.named_parameters()
            if any(key in name for key in
                   ("plan_encoder", "market_encoder", "mode_embedding", "rolling_adapter"))]


def update_flow_adapters(flow, records, optimizer, args, device, round_index):
    order = np.random.default_rng(args.seed + round_index).permutation(len(records))
    losses = []
    for offset in range(0, len(records), args.stage2_batch):
        batch = [records[i] for i in order[offset:offset + args.stage2_batch]]
        s = torch.tensor(np.stack([r["panel"] for r in batch]), dtype=torch.float32, device=device)
        h = torch.tensor(np.stack([r["holdings"] for r in batch]), dtype=torch.float32, device=device)
        b = torch.tensor(np.stack([r["base"] for r in batch]), dtype=torch.float32, device=device)
        f = torch.tensor(np.stack([r["feedback"] for r in batch]), dtype=torch.float32, device=device)
        m = torch.tensor(np.stack([r["mask"] for r in batch]), dtype=torch.float32, device=device)
        y = torch.tensor(np.stack([r["target"] for r in batch]), dtype=torch.float32, device=device)
        md = torch.tensor(np.stack([r["delta"] for r in batch]), dtype=torch.float32, device=device)
        mode = torch.tensor([r["age"] > 0 for r in batch], device=device, dtype=torch.long)
        clean = flow.target_residual(b, y, m)
        noise = torch.randn_like(clean)
        noise = (noise - noise.mean(dim=-1, keepdim=True)) * m[:, :, None]
        time = torch.rand(len(batch), 1, device=device)
        noised = (1 - time[:, :, None]) * noise + time[:, :, None] * clean
        condition = flow.condition_with_rolling(s, h, b, f, m, b, m,
                                                m.sum(-1, keepdim=True), md, mode)
        velocity = flow(noised, time, condition, m)
        loss = ((velocity - (clean - noise)).square() * m[:, :, None]).sum() / (
            m.sum().clamp_min(1) * ASSETS)
        optimizer.zero_grad(); loss.backward()
        if round_index == 1 and offset == 0:
            gradients = [p.grad.abs().sum().item() for p in flow.parameters()
                         if p.requires_grad and p.grad is not None]
            if not gradients or max(gradients) <= 0:
                raise AssertionError("rolling adapter received no FM gradient")
        torch.nn.utils.clip_grad_norm_(
            [p for p in flow.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        losses.append(float(loss))
    return float(np.mean(losses))


def stage2_train(flow, gate_modules, paths, feedback, realized, raw, moments, days,
                 args, device):
    """Train rolling adapters against states from one fixed collection policy."""
    gate, plan_encoder, market_encoder, mean, std = gate_modules
    for parameter in flow.parameters():
        parameter.requires_grad_(False)
    selected = adapters(flow)
    if not selected:
        raise ValueError("no conditional rolling adapter parameters found")
    for _, parameter in selected:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for _, p in selected], lr=args.stage2_lr)
    history = []
    records = None
    for round_index in range(1, args.stage2_epochs + 1):
        records, _ = collect_student(
            flow, None, plan_encoder, market_encoder, mean, std, paths, feedback,
            realized, raw, moments, days, args.seed, args, device)
        fm_loss = update_flow_adapters(flow, records, optimizer, args, device, round_index)
        history.append({"stage": 2, "round": round_index, "fm_loss": fm_loss,
                        "states": len(records)})
        print(history[-1], flush=True)
    records, _ = collect_student(
        flow, None, plan_encoder, market_encoder, mean, std, paths, feedback,
        realized, raw, moments, days, args.seed, args, device)
    return records, history, gate


def gate_only_train(policy, gate_modules, paths, feedback, realized, raw, moments,
                    days, args, device):
    """Arm A: retrain the baseline gate on CL-BC's own closed-loop states."""
    gate, plan_encoder, market_encoder, mean, std = gate_modules
    history = []
    records = None
    for round_index in range(1, args.stage2_epochs + 1):
        records, _ = collect_student(
            policy, gate, plan_encoder, market_encoder, mean, std, paths, feedback,
            realized, raw, moments, days, args.seed, args, device)
        anchor = copy.deepcopy(gate).eval()
        for parameter in anchor.parameters():
            parameter.requires_grad_(False)
        gate_stats = train_gate(gate, anchor, records, mean, std, args, device)
        history.append({"stage": "A_gate", "round": round_index,
                        **gate_stats, "states": len(records)})
        print(history[-1], flush=True)
    return history, gate


def refresh_gate(flow, gate_modules, paths, feedback, realized, raw, moments,
                 days, args, device):
    """Arm C: one gate refresh round on the post-NFT policy states."""
    gate, plan_encoder, market_encoder, mean, std = gate_modules
    records, _ = collect_student(
        flow, gate, plan_encoder, market_encoder, mean, std, paths, feedback,
        realized, raw, moments, days, args.seed, args, device)
    anchor = copy.deepcopy(gate).eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    stats = train_gate(gate, anchor, records, mean, std, args, device)
    stats = {**stats, "rounds": 1, "states": len(records)}
    print({"stage": "C_gate_refresh", **stats}, flush=True)
    return stats, records


def reward_args(args, device, gate_modules=None):
    if gate_modules is not None:
        raise ValueError("Stage 4 reward must be gate-free")
    return SimpleNamespace(
        latent_mode="plan", residual_flow_steps=args.flow_steps,
        proposal_scenarios=args.proposal_scenarios,
        scoring_scenarios=args.scoring_scenarios,
        transaction_cost_bps=args.transaction_cost_bps, cvar_alpha=.05,
        risk_weight=.1, branch_days=args.branch_days, gate_mode="none",
        gate_bootstrap_samples=256, gate_confidence=.95, seed=args.seed,
        nft_net_growth_weight=0., risk_budget=.1, net_excess_reward=True,
        conditional_sampling=True, require_execution_gate=False,
        force_revise=True, execution_gate=None, gate_decision_fn=None,
    )


@torch.no_grad()
def score_new_plans(plans, noises, indices, holdings, bases, masks, continuation,
                    paths, feedback, realized, args, device, horizons):
    """Batch the legacy gate-free REVISE branches across states and candidates."""
    columns = plans.shape[1]
    dates = np.repeat(indices, columns)
    days = max(horizons)
    if dates.min() < 0 or dates.max() + days > len(realized):
        raise ValueError("new-plan reward extends outside the training split")
    held = holdings[dates].copy()
    plans = plans.cpu().numpy().reshape(-1, HORIZON, ASSETS)
    first_plan = plans[0]
    noises = noises.cpu().numpy().reshape(plans.shape)
    if np.any(masks[indices].sum(-1) != HORIZON):
        raise ValueError("new-plan branches require plan-birth states")
    states = [PlanState(bases[index].copy(), latent_noise=noise.copy())
              for index, noise in zip(dates, noises, strict=True)]
    logs = np.empty((len(dates), days))
    cost = args.transaction_cost_bps / 10_000
    for offset in range(days):
        today = dates + offset
        if offset:
            aligned, remaining, latents = [], [], []
            fresh_noise = {}
            for i, state in enumerate(states):
                if state.expired:
                    index = dates[i]
                    if index not in fresh_noise:
                        seed = args.seed + int(index) * 100 + 1000 + offset
                        generator = torch.Generator(device=device).manual_seed(seed)
                        fresh_noise[index] = torch.randn(
                            HORIZON, ASSETS, generator=generator, device=device).cpu().numpy()
                    state = states[i] = PlanState(
                        np.repeat(held[i:i + 1], HORIZON, axis=0),
                        latent_noise=fresh_noise[index].copy())
                base, mask = state.aligned()
                aligned.append(base)
                remaining.append(mask)
                latents.append(state.latent_noise)

            def tensor(value):
                return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

            plans = continuation.sample_plans(
                tensor(paths[today, :args.proposal_scenarios]), tensor(held),
                tensor(aligned), tensor(feedback[today]), tensor(remaining),
                samples=1, steps=args.residual_flow_steps,
                initial_noise=tensor(latents)[:, None],
            )[:, 0].cpu().numpy()
        next_holdings = []
        for i, state in enumerate(states):
            _, _, net, next_held, _ = execute_action(
                state, "REVISE", held[i], realized[today[i]], cost, plans[i])
            logs[i, offset] = np.log1p(net)
            next_holdings.append(next_held)
        held = np.stack(next_holdings)

    scores = np.asarray([
        [realized_long_utility(row[:h], eta=0., alpha=args.cvar_alpha,
                               risk_weight=args.risk_weight, risk_horizon=5)
         for h in horizons] for row in logs
    ], dtype=np.float32).reshape(len(indices), columns, len(horizons))
    # Compare the batched continuation to the original scalar path.
    index = int(indices[0])
    branch_args = copy.copy(args)
    branch_args.branch_days = days
    scalar = rollout_branch(
        "REVISE", first_plan, index, holdings[index], bases[index], masks[index],
        continuation, None, paths, feedback, realized, 0., branch_args, device,
        args.seed + index * 100, first_noise=noises[0], utility_horizons=horizons,
    )
    np.testing.assert_allclose(scores[0, 0], scalar, atol=1e-7, rtol=1e-5)
    return scores


def stage4_train(flow, fm_state, records, paths, feedback, realized, args, device,
                 *, gate_modules=None, audit=None, direct_reference=False):
    if direct_reference:
        raise ValueError("direct-reference branch is not part of the main pipeline")
    reward_ns = reward_args(args, device, gate_modules)
    assert reward_ns.execution_gate is None and reward_ns.conditional_sampling and reward_ns.force_revise
    if len(paths) != args.train_days or len(realized) != args.train_days:
        raise ValueError("NFT arrays must end exactly at the training boundary")
    credit_horizons = (5, 10, 20)
    horizon = args.branch_days
    if direct_reference:
        horizon_index = credit_horizons.index(horizon)
        reward_ns.branch_days = max(credit_horizons)
    birth = [r for r in records
             if int(r["mask"].sum()) == HORIZON and r["action"] == "REVISE"
             and r["index"] - args.train_start + reward_ns.branch_days <= len(paths)]
    if len(birth) < args.nft_rollout_dates:
        raise ValueError("not enough plan-birth REVISE states for Stage 4")
    choose = np.linspace(0, len(birth) - 1, args.nft_rollout_dates).astype(int)
    selected = [birth[i] for i in choose]
    n = len(selected)
    indices = np.asarray([r["index"] - args.train_start for r in selected], dtype=np.int64)
    assert np.all(indices + reward_ns.branch_days <= args.train_days)
    panel = torch.tensor(np.stack([r["panel"] for r in selected]), dtype=torch.float32, device=device)
    hold = torch.tensor(np.stack([r["holdings"] for r in selected]), dtype=torch.float32, device=device)
    base = torch.tensor(np.stack([r["base"] for r in selected]), dtype=torch.float32, device=device)
    feed = torch.tensor(np.stack([r["feedback"] for r in selected]), dtype=torch.float32, device=device)
    mask = torch.tensor(np.stack([r["mask"] for r in selected]), dtype=torch.float32, device=device)
    delta = torch.tensor(np.stack([r["delta"] for r in selected]), dtype=torch.float32, device=device)
    mode = torch.zeros(n, device=device, dtype=torch.long)
    mask_full = np.zeros((len(paths), HORIZON), np.float32)
    reward_holdings = np.zeros((len(paths), ASSETS), np.float32)
    reward_base = np.zeros((len(paths), HORIZON, ASSETS), np.float32)
    reward_holdings[indices] = np.stack([r["holdings"] for r in selected])
    reward_base[indices] = np.stack([r["base"] for r in selected])
    mask_full[indices] = np.stack([r["mask"] for r in selected])
    reference = copy.deepcopy(flow).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    for parameter in flow.parameters():
        parameter.requires_grad_(True)
    flow.scenario_encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in flow.parameters() if p.requires_grad],
                                  lr=args.nft_lr, weight_decay=1e-4)
    old = copy.deepcopy(flow).eval()
    for parameter in old.parameters():
        parameter.requires_grad_(False)
    nft_ns = SimpleNamespace(nft_beta=args.nft_beta, advantage_clip=5.,
                             reference_velocity_weight=1e-4,
                             quality_diversity_weight=0., nft_candidates=args.nft_candidates)
    generator = torch.Generator(device=device).manual_seed(args.seed + 900_000)
    reward_rows, history = [], []

    def score(plans, noises, continuation, prefix_horizons):
        return score_new_plans(
            plans, noises, indices, reward_holdings, reward_base, mask_full, continuation,
            paths, feedback, realized, reward_ns, device, prefix_horizons)

    for iteration in range(1, args.nft_iterations + 1):
        condition = flow.condition_with_rolling(
            panel, hold, base, feed, mask, base, mask,
            mask.sum(-1, keepdim=True), delta, mode)
        noise = torch.randn(n, args.nft_candidates, HORIZON, ASSETS,
                            generator=generator, device=device)
        expanded_base = base[:, None].expand(-1, args.nft_candidates, -1, -1).reshape(-1, HORIZON, ASSETS)
        expanded_mask = mask[:, None].expand(-1, args.nft_candidates, -1).reshape(-1, HORIZON)
        with torch.no_grad():
            clean = flow.sample_residuals(condition, mask, samples=args.nft_candidates,
                                          steps=args.flow_steps, generator=generator,
                                          initial_noise=noise)
            candidates = flow.apply(expanded_base, clean.reshape(-1, HORIZON, ASSETS),
                                    expanded_mask).reshape(n, args.nft_candidates, HORIZON, ASSETS)
        if direct_reference:
            pre_utilities = score(candidates, noise, flow, credit_horizons)
            rewards = pre_utilities[..., horizon_index]
            if audit is not None:
                continuation_snapshot = copy.deepcopy(flow).requires_grad_(False)
        else:
            rewards = candidate_rewards(
                candidates.cpu().numpy(), indices, flow, None, paths,
                reward_holdings, reward_base, mask_full, feedback, realized, 0.,
                reward_ns, device, candidate_noises=noise.cpu().numpy())
        ref_noise = torch.randn(n, 1, HORIZON, ASSETS, generator=generator, device=device)
        with torch.no_grad():
            ref_clean = reference.sample_residuals(condition, mask, samples=1,
                                                   steps=args.flow_steps, generator=generator,
                                                   initial_noise=ref_noise)
            ref_candidates = reference.apply(
                base[:, None].expand(-1, 1, -1, -1).reshape(-1, HORIZON, ASSETS),
                ref_clean.reshape(-1, HORIZON, ASSETS),
                mask[:, None].expand(-1, 1, -1).reshape(-1, HORIZON)
            ).reshape(n, 1, HORIZON, ASSETS)
        if direct_reference:
            ref_utilities = score(ref_candidates, ref_noise, old, credit_horizons)
            reference_rewards = ref_utilities[..., horizon_index]
            advantages_by_horizon = pre_utilities - ref_utilities
        else:
            reference_rewards = candidate_rewards(
                ref_candidates.detach().cpu().numpy(), indices, old, None, paths,
                reward_holdings, reward_base, mask_full, feedback, realized, 0.,
                reward_ns, device, candidate_noises=ref_noise.cpu().numpy())
        relative = rewards - reference_rewards[:, :1]
        if getattr(args, "diagnostic_candidates", None) and iteration == 1:
            np.savez(args.diagnostic_candidates, indices=indices,
                     candidates=candidates.detach().cpu().numpy(),
                     noise=noise.detach().cpu().numpy(), rewards=rewards,
                     reference_rewards=reference_rewards, relative=relative,
                     holdings=reward_holdings[indices], base=reward_base[indices],
                     masks=mask_full[indices])
        probability = bc_relative_probability(relative, args.nft_bc_scale)
        gradient_audit = {} if audit is not None else None
        flat_condition = condition.repeat_interleave(args.nft_candidates, 0)
        flat_mask = mask.repeat_interleave(args.nft_candidates, 0)
        loss, policy_loss, reference_loss, diversity_loss = nft_loss(
            flow, old, reference, clean.reshape(-1, HORIZON, ASSETS),
            flat_condition, flat_mask,
            torch.tensor(probability.reshape(-1), dtype=torch.float32, device=device),
            nft_ns, base_plan=expanded_base, gradient_audit=gradient_audit)
        if audit is not None:
            adapter_before = flow.rolling_adapter.weight.detach().clone()
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in flow.parameters() if p.requires_grad], 1.)
        optimizer.step()
        with torch.no_grad():
            for old_parameter, parameter in zip(old.parameters(), flow.parameters(), strict=True):
                old_parameter.mul_(.1).add_(parameter, alpha=.9)
        history.append({"stage": 4, "iteration": iteration, "nft_loss": float(loss),
                        "policy_loss": policy_loss, "reference_loss": reference_loss,
                        "reward_mean": float(rewards.mean()), "reward_std": float(rewards.std()),
                        "reward_positive_fraction": float((rewards > 0).mean())})
        if audit is not None:
            with torch.no_grad():
                c_after = flow.condition_with_rolling(
                    panel, hold, base, feed, mask, base, mask,
                    mask.sum(-1, keepdim=True), delta, mode)
                post = flow.sample_residuals(c_after, mask, samples=args.nft_candidates,
                                             steps=args.flow_steps, initial_noise=noise)
                post = flow.apply(expanded_base, post.flatten(0, 1), expanded_mask)
                post = post.reshape_as(candidates)
                a, b = torch.triu_indices(args.nft_candidates, args.nft_candidates, 1)
                gradient_audit.update(
                    adapter_weight_delta_l2=float((flow.rolling_adapter.weight - adapter_before).norm()),
                    same_noise_first_l1=float((post[:, :, 0] - candidates[:, :, 0]).abs().sum(-1).mean()),
                    candidate_pair_l1=float((candidates[:, a, 0] - candidates[:, b, 0]).abs().sum(-1).mean()),
                    positive_mapping_fraction=float((probability > .5).mean()),
                    negative_mapping_fraction=float((probability < .5).mean()),
                    continuation_uses_rolling=bool(getattr(args, "reward_continuation", "conditional") == "conditional"),
                    continuation_uses_gate_b=bool(getattr(args, "reward_gate", "gate") == "gate"))
            if direct_reference:
                post_utilities = score(post, noise, continuation_snapshot, (horizon,))[..., 0]
                post_advantage = post_utilities - reference_rewards
                delta_utility = post_utilities - rewards
                pos = gradient_audit["positive_grad_norm"]
                neg = gradient_audit["negative_grad_norm"]
                combined = gradient_audit["policy_grad_norm"]
                gradient_audit.update(
                    gradient_cosine=(combined**2 - pos**2 - neg**2) / (2 * pos * neg)
                    if pos and neg else None,
                    combined_to_branch_norm_ratio=combined / (pos + neg) if pos + neg else None,
                    pre_mean_advantage=float(relative.mean()),
                    post_mean_advantage=float(post_advantage.mean()),
                    mean_utility_change=float(delta_utility.mean()),
                    improved_candidate_fraction=float((delta_utility > 0).mean()),
                    pre_positive_advantage_fraction=float((relative > 0).mean()),
                    post_positive_advantage_fraction=float((post_advantage > 0).mean()),
                )
            history[-1].update(gradient_audit)
            audit(iteration, flow, history[-1])
        for row, record in enumerate(selected):
            for column in range(args.nft_candidates):
                row_data = {
                    "iteration": iteration, "date": raw_date(record["index"]),
                    "state_index": int(indices[row]), "candidate": column,
                    "reward": float(rewards[row, column]),
                    "reference_reward": float(reference_rewards[row, 0]),
                    "relative": float(relative[row, column]),
                    "probability": float(probability[row, column]),
                }
                if direct_reference:
                    for h, advantage in zip(credit_horizons, advantages_by_horizon[row, column],
                                            strict=True):
                        row_data[f"advantage_{h}d"] = float(advantage)
                    if audit is not None:
                        row_data["post_advantage"] = float(post_advantage[row, column])
                reward_rows.append(row_data)
        print(history[-1], flush=True)
    return flow, history, pd.DataFrame(reward_rows)


def evaluate_arm(policy, label, gate_modules, test_paths, test_feedback, raw,
                 covariances, args, device):
    gate, plan_encoder, market_encoder, mean, std = gate_modules
    held = np.full(ASSETS, 1 / ASSETS, dtype=np.float32)
    state = None
    rows = []
    for day in range(args.test_days):
        index = int(args.test_start) + day
        if state is None or state.expired:
            state = PlanState(np.repeat(held[None], HORIZON, axis=0))
        aligned, mask = state.aligned()
        candidate = model_candidate(policy, test_paths[day, :args.proposal_scenarios],
                                    held, state, test_feedback[day],
                                    args.seed + index, args, device)
        if state.age == 0:
            action_index = 2
            probabilities = np.array([0., 0., 1.], np.float32)
        else:
            action_index, probabilities = gate_decision(
                gate, plan_encoder, market_encoder, mean, std, held, aligned, mask,
                test_feedback[day], test_paths[day], 1, device)
        action = ACTION_NAMES[action_index]
        target = (candidate[0] if action == "REVISE" else
                  aligned[0] if action == "KEEP" else held)
        gross, cost, net, held = execute_first_target(held, target, raw[index], args.cost)
        if action == "REVISE":
            state.revise(candidate)
        state.consume()
        volatility = annualized_ex_ante_volatility(target, covariances[index])
        caps = np.full(ASSETS, .3); caps[ETF10.index("BIL")] = .2
        rows.append({
            "date": raw_date(index), "method": label, "action": action,
            "hold_prob": probabilities[0], "keep_prob": probabilities[1],
            "revise_prob": probabilities[2], "gross_return": gross,
            "transaction_cost": cost, "net_return": net, "turnover": cost / args.cost,
            "ex_ante_volatility": volatility,
            "risk_budget_violation": int(volatility > .1 + 1e-8),
            "weight_cap_violation": int(np.any(target > caps + 1e-6)
                                        or np.any(target < -1e-8)),
            "max_weight": float(target.max()), "bil_weight": float(target[ETF10.index("BIL")]),
            "hhi": float(np.square(target).sum()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", default="data/etf10_daily_returns.csv")
    parser.add_argument("--market", required=True)
    parser.add_argument("--scenario-cache", required=True)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--gate", default=None, help="Reserved: corrected runs always initialize their own Gate")
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--prefix", default="etf10_wf_00_conditional_rolling_strict")
    parser.add_argument("--train-days", type=int, default=2016)
    parser.add_argument("--train-start", type=int, default=60)
    parser.add_argument("--val-start", type=int, default=None)
    parser.add_argument("--test-start", type=int, default=None)
    parser.add_argument("--test-days", type=int, default=252)
    parser.add_argument("--proposal-scenarios", type=int, default=64)
    parser.add_argument("--scoring-scenarios", type=int, default=64)
    parser.add_argument("--flow-steps", type=int, default=20)
    parser.add_argument("--stage2-epochs", type=int, default=8)
    parser.add_argument("--stage2-batch", type=int, default=256)
    parser.add_argument("--stage2-lr", type=float, default=3e-4)
    parser.add_argument("--gate-epochs", type=int, default=5)
    parser.add_argument("--gate-batch", type=int, default=256)
    parser.add_argument("--gate-lr", type=float, default=3e-4)
    parser.add_argument("--gate-kl-weight", type=float, default=1e-2)
    parser.add_argument(
        "--gate-label-temperature", default="median-range",
        help="positive float, or 'median-range' for one global temperature equal to the "
             "median per-state utility range on the training states (no per-state normalization)")
    parser.add_argument("--nft-iterations", type=int, default=2)
    parser.add_argument("--nft-rollout-dates", type=int, default=32)
    parser.add_argument("--nft-candidates", type=int, default=8)
    parser.add_argument("--branch-days", type=int, default=20)
    parser.add_argument("--nft-lr", type=float, default=1e-5)
    parser.add_argument("--nft-beta", type=float, default=.1)
    parser.add_argument("--nft-bc-scale", type=float, default=.01)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--reward-continuation", choices=["conditional"], default="conditional")
    parser.add_argument("--reward-gate", choices=["gate_free"], default="gate_free")
    parser.add_argument("--diagnostic-candidates", default=None,
                        help="Save iteration-1 stage-4 candidates/noises/rewards to this npz")
    args = parser.parse_args()
    if args.gate is not None:
        parser.error("cross-run Gate reuse is disabled; the Gate is fitted from this fold's training states")
    args.conditional_sampling = True
    args.protocol_version = "independent-fold-v2"
    if args.smoke:
        args.train_days, args.test_days = 64, 20
        args.stage2_epochs, args.stage2_batch = 1, 32
        args.gate_epochs, args.gate_batch = 1, 32
        args.nft_iterations, args.nft_rollout_dates, args.nft_candidates = 1, 2, 2
    args.cost = args.transaction_cost_bps / 10_000
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    device = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    global frame_date
    market = torch.load(args.market, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data)); frame_date = frame.date
    if list(market["cols"]) != ETF10:
        raise ValueError("ETF10 asset order required")
    raw = frame[market["cols"]].to_numpy(np.float32)
    saved = torch.load(args.controller, map_location="cpu", weights_only=False)
    _, clbc, _, eta, config = load_models(args.controller, device)
    flow = ConditionalDirectAssetTokenFlow(
        assets=ASSETS, horizon=HORIZON, hidden=saved["hidden"],
        embedding_dim=saved["embedding_dim"], risk_features=True,
        market_delta_dim=8).to(device)
    flow.load_state_dict(saved["residual_bc"], strict=False)
    flow.eval()

    train_start = int(args.train_start)
    val_start = int(args.val_start) if args.val_start is not None else (
        train_start + args.train_days)
    test_start = int(args.test_start) if args.test_start is not None else val_start + 252
    if int(market["val_end"]) != test_start:
        raise ValueError("market validation end disagrees with the requested fold test start")
    if test_start + args.test_days > len(raw):
        raise ValueError("test extends beyond the dataset")
    args.train_start, args.val_start, args.test_start = train_start, val_start, test_start
    if int(market["train_start"]) != train_start or int(market["train_end"]) != val_start:
        raise ValueError("Market train boundaries disagree with this fold")
    for key, value in (("train_start", train_start), ("train_end", val_start),
                       ("validation_end", test_start)):
        if int(config[key]) != value:
            raise ValueError(f"controller boundary mismatch: {key}")
    panel_days = args.train_days
    paths = load_panel(args.scenario_cache, "all_paths", frame, market, train_start,
                       panel_days, args.proposal_scenarios + args.scoring_scenarios)
    realized = raw[train_start:train_start + panel_days]
    feedback = feedback_sequence(paths, realized)
    feedback = risk_feedback(feedback, raw, np.arange(train_start, train_start + panel_days))
    test_paths = load_panel(args.scenario_cache, "test_paths", frame, market, test_start,
                            args.test_days, args.proposal_scenarios + args.scoring_scenarios)
    test_realized = raw[test_start:test_start + args.test_days]
    test_feedback = feedback_sequence(test_paths, test_realized)
    test_feedback = risk_feedback(test_feedback, raw,
                                  np.arange(test_start, test_start + args.test_days))
    val_days = test_start - val_start
    val_paths = load_panel(args.scenario_cache, "all_paths", frame, market, val_start,
                           val_days, args.proposal_scenarios + args.scoring_scenarios)
    val_realized = raw[val_start:val_start + val_days]
    val_feedback = feedback_sequence(val_paths, val_realized)
    val_feedback = risk_feedback(val_feedback, raw,
                                 np.arange(val_start, val_start + val_days))
    covariances = causal_ewma_covariances(raw)
    moments = risk_budget_moments(raw, .94)
    args.residual_flow_steps = args.flow_steps
    args.latent_mode = "plan"
    # A fixed five-day collection policy supplies drifted HOLD states to Stage B.
    collector = (None, None, None, None, None)
    records, stage2_history, _ = stage2_train(
        flow, collector, paths, feedback, realized, raw, moments, args.train_days,
        args, device)
    if not any(r["age"] > 0 and r["action"] == "HOLD" for r in records):
        raise AssertionError("Stage B did not collect naturally drifted holdings")
    fm_state = copy.deepcopy(flow.state_dict())
    flow, stage4_history, reward_table = stage4_train(
        flow, fm_state, records, paths, feedback, realized, args, device)
    flow.eval()
    import g1_state
    train_samples = g1_state.replay(flow, paths, feedback, raw, train_start, args,
                                    device, __import__(__name__), collect=True)
    validation_samples = g1_state.replay(flow, val_paths, val_feedback, raw, val_start,
                                         args, device, __import__(__name__), collect=True)
    fitted, g1_history = g1_state.fit(train_samples, validation_samples, device,
                                       args.seed, epochs=2 if args.smoke else 80)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fm_path = out_dir / f"{args.prefix}_fm_only.pt"
    nft_path = out_dir / f"{args.prefix}_nft.pt"
    g1_path = out_dir / f"{args.prefix}_G1_state.pt"
    torch.save({"flow": fm_state, "base_controller": args.controller,
                "stage2_history": stage2_history,
                "protocol": "conditional_rolling_adapter_only", "smoke": args.smoke}, fm_path)
    torch.save({"flow": flow.state_dict(), "base_controller": args.controller,
                "stage2_history": stage2_history, "stage4_history": stage4_history,
                "protocol": "gate_free_conditional_NFT", "smoke": args.smoke}, nft_path)
    torch.save(g1_state.payload(fitted), g1_path)
    pd.DataFrame(stage2_history + stage4_history).to_csv(
        out_dir / f"{args.prefix}_training_history.csv", index=False)
    pd.DataFrame(g1_history).to_csv(out_dir / f"{args.prefix}_G1_state_history.csv", index=False)
    reward_table.to_csv(out_dir / f"{args.prefix}_candidate_rewards.csv", index=False)
    args.residual_flow_steps = args.flow_steps
    daily = pd.concat([pd.DataFrame(g1_state.replay(
        flow, test_paths, test_feedback, raw, test_start, args, device,
        __import__(__name__), gate=fitted if mode == "g1_state" else None,
        covariance=covariances, mode=mode)) for mode in ("g1_state", "fixed_5d")],
        ignore_index=True)
    daily.to_csv(out_dir / f"{args.prefix}_eval.csv", index=False)
    summary = summarize_returns(daily.to_dict("records"), .05)
    summary.to_csv(out_dir / f"{args.prefix}_eval_summary.csv", index=False)
    (out_dir / f"{args.prefix}_config.json").write_text(json.dumps({
        **vars(args), "fm_checkpoint": str(fm_path), "nft_checkpoint": str(nft_path),
        "gate_checkpoint": str(g1_path), "gate_mode": "g1_state",
        "execution_selector": "Mean128", "fixed_5d_action": "HOLD",
        "protocol": "CL-BC -> rolling adapter -> gate-free conditional NFT -> G1_state",
        "stage4_reward": "20-day gate-free conditional forced-REVISE rollout",
        "g1_train_age_zero_fraction": 0., "g1_validation_age_zero_fraction": 0.,
        "g1_train_samples": len(train_samples), "g1_validation_samples": len(validation_samples),
    }, indent=2, default=str) + "\n")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Development ablations for Rolling FM with the original frozen execution Gate."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import run_conditional_rolling_strict as legacy
from fintailflow.data import load_ff10
from fintailflow.experiments.bc_constraints import causal_ewma_covariances
from fintailflow.experiments.closed_loop import PlanState, realized_long_utility
from fintailflow.experiments.closed_loop_evaluate import load_models
from fintailflow.experiments.closed_loop_residual_nft import (
    bc_relative_probability, feedback_sequence, nft_loss,
)
from fintailflow.experiments.ewma_teacher import risk_budget_moments
from fintailflow.experiments.risk_state import risk_feedback
from fintailflow.experiments.scenario_alignment import load_panel
from fintailflow.experiments.trajectory import execute_first_target

HORIZON = legacy.HORIZON
ASSETS = legacy.ASSETS
VARIANTS = {"N0": 1., "N1": 1., "N2a": 0., "N2b": .5}


def setup():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="artifacts/etf10_wf_00_conditional_rolling_tempmid")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--legacy-audit", action="store_true")
    parser.add_argument("--c-pre-horizons", action="store_true")
    parser.add_argument("--development-test", action="store_true",
                        help="report previously studied test windows as development diagnostics")
    parser.add_argument("--phase", choices=["early", "rolling", "all"], default="early")
    parser.add_argument("--resume-early", action="store_true",
                        help="reuse completed N0–N2 results from this output directory")
    parser.add_argument("--reward-variant", choices=["N1", "N2a", "N2b"],
                        help="override reward selection from the fixed-round validation scores")
    parser.add_argument("--market")
    parser.add_argument("--scenario-cache")
    parser.add_argument("--controller")
    parser.add_argument("--data")
    options = parser.parse_args()
    config = json.loads(Path(options.source + "_config.json").read_text())
    args = SimpleNamespace(**config)
    for key, value in vars(options).items():
        if value is not None:
            setattr(args, key, value)
    args.reward_variant = options.reward_variant
    args.nft_iterations = 2
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    market = torch.load(args.market, map_location="cpu", weights_only=True)
    if list(market["cols"]) != legacy.ETF10:
        raise ValueError("market checkpoint asset order differs from ETF10")
    args.train_start = int(market["train_start"])
    args.val_start = int(market["train_end"])
    args.test_start = int(market["val_end"])
    args.train_days = args.val_start - args.train_start
    args.val_days = args.test_start - args.val_start
    if args.branch_days != 20 or args.transaction_cost_bps != 10:
        raise ValueError("expected 20-day branches and 10 bps costs")
    if args.smoke:
        args.train_days, args.val_days, args.test_days = 48, 24, 20
        args.nft_rollout_dates, args.nft_candidates = 4, 3
        args.flow_steps = args.residual_flow_steps = 2
    args.risk_weight = args.risk_budget = .1
    args.cost = args.transaction_cost_bps / 10000.
    args.latent_mode = "plan"
    frame = load_ff10(Path(args.data))
    legacy.frame_date = frame.date
    raw = frame[market["cols"]].to_numpy(np.float32)

    def split(start, count, key):
        paths = load_panel(args.scenario_cache, key, frame, market, start, count,
                           args.proposal_scenarios + args.scoring_scenarios)
        actual = raw[start:start + count]
        feedback = risk_feedback(feedback_sequence(paths, actual), raw, np.arange(start, start + count))
        return paths, feedback, actual

    train = split(args.train_start, args.train_days, "all_paths")
    val = split(args.val_start, args.val_days, "all_paths")
    test = split(args.test_start, args.test_days, "test_paths") if args.development_test else None
    _, _, _, _, controller_config = load_models(args.controller, device)
    for key, value in (("train_start", args.train_start), ("train_end", args.val_start),
                       ("validation_end", args.test_start)):
        if int(controller_config[key]) != value:
            raise ValueError(f"controller/market mismatch for {key}")
    controller = torch.load(args.controller, map_location="cpu", weights_only=False)
    flow = legacy.ConditionalDirectAssetTokenFlow(
        assets=ASSETS, horizon=HORIZON, hidden=controller["hidden"],
        embedding_dim=controller["embedding_dim"], risk_features=True).to(device)
    b_path = Path(args.source + "_fm_only.pt")
    gate_path = Path(args.source + "_gate_B_rolling.pt")
    b = torch.load(b_path, map_location="cpu", weights_only=False)
    if b.get("smoke") or Path(b["base_controller"]).name != Path(args.controller).name:
        raise ValueError("B must be the full checkpoint for this controller")
    clbc = copy.deepcopy(flow)
    clbc.load_state_dict(controller["residual_bc"], strict=False)
    flow.load_state_dict(b["flow"])
    gate = legacy.load_gate(gate_path, device)
    if "gate" in b and not all(torch.equal(gate[0].state_dict()[name].cpu(), value)
                               for name, value in b["gate"].items()):
        raise ValueError("the frozen Gate does not match the B checkpoint")
    args.provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in map(Path, (b_path, gate_path, args.controller, args.market,
                                           args.scenario_cache, args.data))}
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.resume_early:
        (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    return args, device, flow.eval(), clbc.eval(), gate, raw, train, val, test


def audit_legacy(args, device, flow, gate, raw, train):
    moments = risk_budget_moments(raw[:args.val_start], .94)
    records, _ = legacy.collect_student(
        flow, *gate, *train, raw, moments, len(train[0]), args.seed, args, device)

    def save(round_index, policy, row):
        row["nft_to_weighted_anchor_grad_ratio"] = (
            row["policy_grad_norm"] / row["weighted_fm_anchor_grad_norm"]
            if row["weighted_fm_anchor_grad_norm"] else None)
        torch.save(dict(flow=policy.state_dict(), round=round_index, audit=row),
                   args.out / f"legacy_r{round_index}.pt")

    save_row = dict(policy_grad_norm=0., weighted_fm_anchor_grad_norm=0.)
    save(0, flow, save_row)
    _, history, rewards = legacy.stage4_train(flow, flow.state_dict(), records, *train,
                                               args, device, audit=save)
    pd.DataFrame(history).to_csv(args.out / "legacy_audit.csv", index=False)
    rewards.to_csv(args.out / "legacy_rewards.csv", index=False)


def run_c_pre(args, device, initial, gate, raw, train, val, test):
    """Compare reward horizons with the legacy Stage 4 and execution policy."""
    moments = risk_budget_moments(raw, .94)
    covariances = causal_ewma_covariances(raw)
    records, _ = legacy.collect_student(
        initial, *gate, *train, raw, moments, len(train[0]), args.seed, args, device)
    archived_path = Path(args.source + "_nft.pt")
    archived = copy.deepcopy(initial)
    archived.load_state_dict(torch.load(archived_path, map_location="cpu", weights_only=False)["flow"])
    initial_gate = [{k: v.detach().clone() for k, v in module.state_dict().items()}
                    for module in gate[:3]]
    summary = []

    def evaluate(name, round_index, model, split, label, start):
        settings = copy.copy(args)
        settings.test_start, settings.test_days = start, len(split[0])
        daily = legacy.evaluate_arm(model, name, gate, *split[:2], raw, covariances,
                                    settings, device).rename(columns={"bil_weight": "bil"})
        daily.to_csv(args.out / f"{name}_r{round_index}_{label}.csv", index=False)
        summary.append(dict(variant=name, round=round_index, split=label,
                            **performance(daily.to_dict("records"), split, args)))
        pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)

    for name, model, round_index in (("B", initial, 0), ("C-pre-archived", archived, 2)):
        evaluate(name, round_index, model, val, "validation", args.val_start)
        if test is not None:
            evaluate(name, round_index, model, test, "development_test", args.test_start)

    for horizon in (5, 10, 20):
        name = f"C-{horizon}"
        out = args.out / name
        out.mkdir(exist_ok=True)
        settings = copy.copy(args)
        settings.branch_days = horizon
        torch.manual_seed(args.seed)
        flow = copy.deepcopy(initial)

        def save(round_index, model, row):
            for module, snapshot in zip(gate[:3], initial_gate, strict=True):
                if any(not torch.equal(v, snapshot[k]) for k, v in module.state_dict().items()):
                    raise AssertionError("a frozen Gate module changed")
            torch.save(dict(flow=model.state_dict(), audit=row, round=round_index,
                            branch_days=horizon, provenance=args.provenance,
                            archived_c_pre_sha256=hashlib.sha256(archived_path.read_bytes()).hexdigest()),
                       out / f"r{round_index}.pt")
            if round_index:
                evaluate(name, round_index, model, val, "validation", args.val_start)

        save(0, flow, {})
        _, history, rewards = legacy.stage4_train(flow, initial.state_dict(), records, *train,
                                                  settings, device, audit=save, direct_reference=True)
        pd.DataFrame(history).to_csv(out / "gradient_audit.csv", index=False)
        rewards.to_csv(out / "candidate_rewards.csv", index=False)
        if test is not None:
            evaluate(name, args.nft_iterations, flow, test, "development_test", args.test_start)


def new_state(held):
    return PlanState(np.repeat(held[None], HORIZON, axis=0))


def as_tensor(array, device):
    return torch.as_tensor(np.asarray(array), device=device, dtype=torch.float32)


def conditions(flow, holdings, states, panels, feedback, args, device):
    bases, masks = map(np.stack, zip(*(state.aligned() for state in states)))
    modes = np.array([int(state.age > 0) for state in states])
    proposal = panels[:, :args.proposal_scenarios]
    delta = np.stack([legacy.flow_delta(p, f, m, mask)
                      for p, f, m, mask in zip(proposal, feedback, modes, masks, strict=True)])
    base, mask = as_tensor(bases, device), as_tensor(masks, device)
    condition = flow.condition_with_rolling(
        as_tensor(proposal, device), as_tensor(holdings, device), base,
        as_tensor(feedback, device), mask, base, mask, mask.sum(-1, keepdim=True),
        as_tensor(delta, device), torch.as_tensor(modes, device=device))
    return condition, base, mask


@torch.no_grad()
def generate(flow, holdings, states, panels, feedback, noise, args, device):
    if len(states) > 64:
        chunks = [generate(flow, holdings[i:i + 64], states[i:i + 64], panels[i:i + 64],
                           feedback[i:i + 64], noise[i:i + 64], args, device)
                  for i in range(0, len(states), 64)]
        return np.concatenate([w for w, _ in chunks]), torch.cat([c for _, c in chunks])
    condition, base, mask = conditions(flow, holdings, states, panels, feedback, args, device)
    count = noise.shape[1]
    clean = flow.sample_residuals(condition, mask, samples=count, steps=args.flow_steps,
                                  initial_noise=as_tensor(noise, device))
    weights = flow.apply(base.repeat_interleave(count, 0), clean.flatten(0, 1),
                         mask.repeat_interleave(count, 0)).reshape_as(clean)
    return weights.cpu().numpy(), clean


def persistent_bank(states, dates, seed, count):
    # All paths drawn for a given plan birth use the same bank, including
    # every counterfactual arm for that date.
    return np.stack([np.random.default_rng([seed, int(date) - state.age]).standard_normal(
        (count, HORIZON, ASSETS), dtype=np.float32)
        for state, date in zip(states, dates, strict=True)])


def aggregate(plans, masks, execution):
    if execution == "Mean":
        return plans.mean(1)
    if execution == "Sample":
        return plans[:, 0]
    distance = (np.abs(plans[:, :, None] - plans[:, None, :]) *
                masks[:, None, None, :, None]).sum((-1, -2))
    # Densest local group, then choose its actual sampled representative.
    neighbors = max(1, plans.shape[1] // 2)
    score = np.sort(distance, axis=-1)[:, :, 1:neighbors + 1].sum(-1)
    return plans[np.arange(len(plans)), score.argmin(1)]


@torch.no_grad()
def decisions(gate_parts, holdings, states, panels, feedback, device):
    gate, plan_encoder, market_encoder, mean, std = gate_parts
    actions = np.full(len(states), 2)
    rolling = [i for i, state in enumerate(states) if state.age]
    if not rolling:
        return actions
    bases, masks = map(np.stack, zip(*(states[i].aligned() for i in rolling)))
    books = holdings[rolling]
    forecast, feed = panels[rolling], feedback[rolling]
    feature = np.concatenate([
        books, bases.reshape(len(rolling), -1), masks, feed.reshape(len(rolling), -1),
        forecast.mean((1, 2)), forecast.std((1, 2)), np.ones((len(rolling), 1))
    ], axis=1)
    market_delta = np.stack([feed.mean((1, 2)), feed.std((1, 2)),
                             forecast.mean((1, 2, 3)), forecast.std((1, 2, 3)),
                             forecast[..., 0].mean((1, 2)), forecast[..., 0].std((1, 2)),
                             np.ones(len(rolling)), masks.sum(-1)], axis=1)
    mask = as_tensor(masks, device)
    plan_features = plan_encoder(as_tensor(bases, device), mask, mask.sum(-1, keepdim=True))
    market_features = market_encoder(as_tensor(market_delta, device))
    feature = torch.cat([as_tensor(feature, device), plan_features, market_features], -1)
    normalized = (feature - as_tensor(mean, device)) / as_tensor(np.maximum(std, 1e-6), device)
    actions[rolling] = gate.logits(normalized).argmax(-1).cpu().numpy()
    return actions


def trade(held, state, action, plan, realized, cost):
    target = held if action == 0 else state.aligned()[0][0] if action == 1 else plan[0]
    gross, fee, net, next_held = execute_first_target(held, target, realized, cost)
    if action == 2:
        state.revise(plan)
    state.consume()
    return gross, fee, net, next_held, target


def continuous(flow, gate, split, start, args, device, seed, execution="Mean",
               fixed_actions=None):
    paths, feedback, realized = split
    held = np.full(ASSETS, 1 / ASSETS, dtype=np.float32)
    state = new_state(held)
    records, rows = [], []
    for local, (panel, feed, actual) in enumerate(zip(*split, strict=True)):
        if state.expired:
            state = new_state(held)
        date = start + local
        batch = held[None], [state], panel[None], feed[None]
        noise = persistent_bank([state], [date], seed, args.nft_candidates)
        plans, _ = generate(flow, *batch, noise, args, device)
        plan = aggregate(plans, state.aligned()[1][None], execution)[0]
        action = (decisions(gate, *batch, device)[0] if fixed_actions is None
                  else legacy.ACTION_NAMES.index(fixed_actions[local]))
        if state.age == 0 and action != 2:
            raise ValueError("a plan birth requires REVISE")
        records.append((local, held.copy(), copy.deepcopy(state)))
        gross, fee, net, held, target = trade(held, state, action, plan, actual, args.cost)
        vol = legacy.annualized_ex_ante_volatility(target, args.covariances[date])
        rows.append(dict(date=str(legacy.raw_date(date)), action=legacy.ACTION_NAMES[action],
                         gross_return=gross, transaction_cost=fee, net_return=net,
                         turnover=fee / args.cost, ex_ante_volatility=vol,
                         risk_budget_violation=vol > args.risk_budget,
                         hhi=float(np.square(target).sum()), bil=float(target[-1])))
    return records, rows


def utility_pair(logs, market, args):
    excess = logs - np.log1p(market[..., -1])
    breach = np.maximum(logs.std(axis=-1, ddof=1) - args.risk_budget / np.sqrt(252.), 0.)
    penalty = args.risk_weight * breach * logs.shape[-1]
    # Keep the 20-day risk charge at every beta. Only the return horizon changes.
    return np.stack([excess[..., :5].sum(-1) - penalty, excess.sum(-1) - penalty], -1)


def branch_utilities(records, candidates, reference, continuation, gate, split,
                     args, device, seed, execution="Mean"):
    paths, feedback, actual = split
    count, k = candidates.shape[:2]
    # Candidate columns, frozen-B reference, HOLD, KEEP, executed aggregate.
    width = k + 4
    dates = np.repeat([r[0] for r in records], width)
    if dates.min() < 0 or dates.max() + args.branch_days > len(actual):
        raise ValueError("counterfactual rewards must end within the training prefix")
    holdings = np.repeat(np.stack([r[1] for r in records]), width, axis=0)
    states = [copy.deepcopy(r[2]) for r in records for _ in range(width)]
    group_states = [r[2] for r in records]
    masks = np.stack([s.aligned()[1] for s in group_states])
    initial_execution = aggregate(candidates, masks, execution)
    empty = np.zeros_like(initial_execution)
    plans = np.concatenate([candidates, reference[:, None], empty[:, None],
                            empty[:, None], initial_execution[:, None]], axis=1).reshape(
                                -1, HORIZON, ASSETS)
    first_gate = decisions(gate, holdings[::width], group_states,
                           paths[dates[::width]], feedback[dates[::width]], device)
    actions = np.tile([2] * (k + 1) + [0, 1, 2], (count, 1))
    actions[:, -1] = first_gate
    actions = actions.reshape(-1)
    logs = []
    for offset in range(args.branch_days):
        indices = dates + offset
        for i, state in enumerate(states):
            if state.expired:
                states[i] = new_state(holdings[i])
        if offset:
            panels, feeds = paths[indices], feedback[indices]
            actions = decisions(gate, holdings, states, panels, feeds, device)
            revise = np.flatnonzero(actions == 2)
            if len(revise):
                revise_states = [states[i] for i in revise]
                noise = persistent_bank(
                    revise_states, args.train_start + indices[revise], seed, args.nft_candidates)
                generated, _ = generate(continuation, holdings[revise], revise_states,
                                        panels[revise], feeds[revise], noise, args, device)
                active_masks = np.stack([s.aligned()[1] for s in revise_states])
                plans[revise] = aggregate(generated, active_masks, execution)
        net = np.empty(len(states))
        for i, state in enumerate(states):
            _, _, net[i], holdings[i], _ = trade(
                holdings[i], state, actions[i], plans[i], actual[indices[i]], args.cost)
        logs.append(np.log1p(net))
    logs = np.stack(logs, axis=-1)
    market = actual[dates[:, None] + np.arange(args.branch_days)]
    legacy_utility = np.asarray([
        realized_long_utility(row, eta=0., alpha=.05, risk_weight=.1, risk_horizon=5)
        for row in logs]).reshape(count, width)
    return utility_pair(logs, market, args).reshape(count, width, 2), legacy_utility


def advantages(utilities, records):
    k = utilities.shape[1] - 4
    candidate, frozen_b, hold, keep, executed = (
        utilities[:, :k], utilities[:, k], utilities[:, k + 1],
        utilities[:, k + 2], utilities[:, k + 3])
    birth = np.asarray([r[2].age == 0 for r in records])
    legal_base = np.where((hold[:, 1] >= keep[:, 1])[:, None], hold, keep)
    reference = np.where(birth[:, None], frozen_b, legal_base)
    result = candidate - reference[:, None]
    return result, candidate[..., 1].max(1) - executed[:, 1]


def select_records(records, args, rolling=False):
    eligible = [r for r in records if r[0] + args.branch_days <= args.train_days]
    birth = [r for r in eligible if r[2].age == 0]
    revisions = [r for r in eligible if r[2].age != 0]
    n_rolling = args.nft_rollout_dates // 2 if rolling else 0
    n_birth = args.nft_rollout_dates - n_rolling

    def spaced(rows, count):
        if len(rows) < count:
            raise ValueError("too few complete state windows")
        return [rows[i] for i in np.linspace(0, len(rows) - 1, count, dtype=int)]

    return sorted(spaced(birth, n_birth) + spaced(revisions, n_rolling), key=lambda r: r[0])


def distribution(plans):
    first = plans[:, :, 0].astype(float)
    a, b = np.triu_indices(first.shape[1], 1)
    left, right = first[:, a], first[:, b]
    centered_a, centered_b = left - left.mean(-1, keepdims=True), right - right.mean(-1, keepdims=True)
    denominator = np.linalg.norm(centered_a, axis=-1) * np.linalg.norm(centered_b, axis=-1)
    correlation = np.divide((centered_a * centered_b).sum(-1), denominator,
                            out=np.full_like(denominator, np.nan), where=denominator > 1e-12)
    return dict(pair_l1=float(np.abs(left - right).sum(-1).mean()),
                weight_correlation=float(np.nanmean(correlation)),
                hhi=float(np.square(first).sum(-1).mean()))


def credit_stats(adv, gap):
    a5, a20 = adv.transpose(2, 0, 1)
    x = pd.DataFrame(a5).rank(axis=1).to_numpy()
    y = pd.DataFrame(a20).rank(axis=1).to_numpy()
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    rho = ((x * y).sum(1)[den > 0] / den[den > 0])
    return dict(rank_spearman=float(rho.mean()) if len(rho) else None,
                sign_reversal_rate=float((a5 * a20 < 0).mean()),
                a5_variance=float(a5.var()), a20_variance=float(a20.var()),
                positive_a5=float((a5 > 0).mean()), positive_a20=float((a20 > 0).mean()),
                mean_a5=float(a5.mean()), mean_a20=float(a20.mean()),
                best_a5=float(a5.max(1).mean()), best_a20=float(a20.max(1).mean()),
                oracle_minus_execution_a20=float(gap.mean()))


def performance(rows, split, args):
    data = pd.DataFrame(rows)
    net = data.net_return.to_numpy()
    logs = np.log1p(net)
    equity = np.r_[1., np.exp(np.cumsum(logs))]
    volatility = net.std(ddof=1)
    return dict(validation_objective=float(utility_pair(logs, split[2], args)[1]),
                annualized_net_return=float(np.expm1(logs.mean() * 252)),
                sharpe=float(np.sqrt(252) * net.mean() / volatility) if volatility else None,
                annualized_volatility=float(volatility * np.sqrt(252)),
                cvar_5=float(np.sort(net)[:max(1, int(np.ceil(.05 * len(net))))].mean()),
                maximum_drawdown=float((1. - equity / np.maximum.accumulate(equity)).max()),
                average_turnover=float(data.turnover.mean()),
                total_cost=float(data.transaction_cost.sum()),
                risk_budget_violation_rate=float(data.risk_budget_violation.mean()),
                average_ex_ante_volatility=float(data.ex_ante_volatility.mean()),
                revise_rate=float(data.action.eq("REVISE").mean()),
                mean_hhi=float(data.hhi.mean()),
                mean_bil=float(data.bil.mean()))


def fixed_states(records, split):
    local, holdings, states = zip(*records)
    local = np.asarray(local)
    return local, np.stack(holdings), list(states), split[0][local], split[1][local]


def train_variant(name, beta, initial, gate, train, val, test, args, device,
                  scale=None, rolling=False):
    # Independent optimizer and RNG initialization from the same B pair.
    torch.manual_seed(args.seed)
    reference = copy.deepcopy(initial).requires_grad_(False).eval()
    flow = copy.deepcopy(initial).requires_grad_(True).eval()
    flow.scenario_encoder.requires_grad_(False)
    old = copy.deepcopy(reference)
    params = [p for p in flow.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.nft_lr, weight_decay=1e-4)
    nft_args = SimpleNamespace(nft_beta=args.nft_beta, advantage_clip=5.,
                               reference_velocity_weight=1e-4,
                               quality_diversity_weight=0., nft_candidates=args.nft_candidates)
    folder = args.out / name
    folder.mkdir(exist_ok=True)
    history = []
    initial_gate = {key: value.detach().clone() for key, value in gate[0].state_dict().items()}
    best_round, best_score = 0, -np.inf
    evaluation = []
    for round_index in range(args.nft_iterations + 1):
        metrics = {}
        if round_index:
            flow_snapshot = copy.deepcopy(flow).requires_grad_(False)
            records, _ = continuous(flow, gate, train, args.train_start, args, device, args.seed)
            records = select_records(records, args, rolling)
            local, holdings, states, panels, feed = fixed_states(records, train)
            seed = args.seed + round_index * 100_003
            noise = persistent_bank(states, args.train_start + local, seed, args.nft_candidates)
            candidates, clean = generate(flow, holdings, states, panels, feed, noise, args, device)
            ref_noise = persistent_bank(states, args.train_start + local, seed + 1, 1)
            ref_plans, _ = generate(reference, holdings, states, panels, feed, ref_noise, args, device)
            reference_plans = ref_plans[:, 0]
            utilities, legacy_utility = branch_utilities(
                records, candidates, reference_plans, flow, gate, train, args, device, seed)
            adv, gap = advantages(utilities, records)
            reward = (1. - beta) * adv[..., 0] + beta * adv[..., 1]
            if name == "N0":
                k = args.nft_candidates
                reward = legacy_utility[:, :k] - legacy_utility[:, k:k + 1]
            if scale is None:
                # Lock one global cumulative scale on B's first sampled training batch.
                # Use both horizons so scale does not favor one beta.
                scale = max(float(np.quantile(np.abs(adv), .90)), 1e-8)
            reward_scale = args.nft_bc_scale if name == "N0" else scale
            probability = bc_relative_probability(reward, reward_scale)
            condition, base, mask = conditions(flow, holdings, states, panels, feed, args, device)
            with torch.no_grad():
                old_condition, _, _ = conditions(old, holdings, states, panels, feed, args, device)
                reference_condition, _, _ = conditions(reference, holdings, states, panels, feed, args, device)
            k = args.nft_candidates
            expand = lambda t: t.repeat_interleave(k, dim=0)
            gradients = {}
            loss, policy_loss, reference_loss, _ = nft_loss(
                flow, old, reference, clean.flatten(0, 1), expand(condition), expand(mask),
                as_tensor(probability.reshape(-1), device), nft_args, base_plan=expand(base),
                old_condition=expand(old_condition), reference_condition=expand(reference_condition),
                gradient_audit=gradients)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is not None for p in flow.scenario_encoder.parameters()):
                raise AssertionError("frozen scenario encoder received gradients")
            adapter_before = flow.rolling_adapter.weight.detach().clone()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            adapter_delta = float((flow.rolling_adapter.weight.detach() - adapter_before).norm())
            with torch.no_grad():
                for previous, current in zip(old.parameters(), flow.parameters(), strict=True):
                    previous.mul_(.1).add_(current, alpha=.9)
            after, _ = generate(flow, holdings, states, panels, feed, noise, args, device)
            after_utilities, _ = branch_utilities(
                records, after, reference_plans, flow_snapshot,
                gate, train, args, device, seed)
            after_adv, after_gap = advantages(after_utilities, records)
            metrics = dict(
                beta=beta, birth_states=sum(state.age == 0 for state in states),
                rolling_states=sum(state.age > 0 for state in states), reward_scale=reward_scale,
                positive_weight_rate=float((probability > .5).mean()),
                saturated_weight_rate=float(((probability == 0) | (probability == 1)).mean()),
                loss=float(loss.detach()), policy_loss=policy_loss, anchor_loss=reference_loss,
                total_grad_norm=float(grad_norm), adapter_delta_l2=adapter_delta,
                same_noise_first_l1=float(np.abs(after[:, :, 0] - candidates[:, :, 0]).sum(-1).mean()),
                **gradients)
            anchor_norm = gradients["weighted_fm_anchor_grad_norm"]
            metrics["nft_to_weighted_anchor_grad_ratio"] = (
                gradients["policy_grad_norm"] / anchor_norm if anchor_norm else None)
            for prefix, plans, advantage, delta in (
                ("pre", candidates, adv, gap), ("post", after, after_adv, after_gap)
            ):
                values = {**distribution(plans), **credit_stats(advantage, delta)}
                metrics.update({f"{prefix}_{k}": v for k, v in values.items()})
                for label, select in (
                    ("birth", np.asarray([s.age == 0 for s in states])),
                    ("rolling", np.asarray([s.age > 0 for s in states])),
                ):
                    if select.any():
                        stats = credit_stats(advantage[select], delta[select])
                        metrics.update({f"{prefix}_{label}_{k}": v for k, v in stats.items()})
            reward_rows = []
            for i, date in enumerate(local):
                for j in range(k):
                    reward_rows.append(dict(date=legacy.raw_date(args.train_start + date),
                                            age=states[i].age, candidate=j,
                                            a5=adv[i, j, 0], a20=adv[i, j, 1],
                                            post_a5=after_adv[i, j, 0], post_a20=after_adv[i, j, 1],
                                            reward=reward[i, j], probability=probability[i, j]))
            pd.DataFrame(reward_rows).to_csv(folder / f"r{round_index}_candidates.csv", index=False)

        _, rows = continuous(flow, gate, val, args.val_start, args, device, args.seed)
        summary = performance(rows, val, args)
        score = summary["validation_objective"]
        if score > best_score:
            best_round, best_score = round_index, score
        pd.DataFrame(rows).to_csv(folder / f"r{round_index}_validation.csv", index=False)
        row = dict(variant=name, round=round_index, **summary, **metrics)
        history.append(row)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        if any(not torch.equal(v, initial_gate[k]) for k, v in gate[0].state_dict().items()):
            raise AssertionError("execution Gate changed during NFT")
        torch.save(dict(flow=flow.state_dict(), old=old.state_dict(), reference=reference.state_dict(),
                        gate=gate[0].state_dict(), gate_plan_encoder=gate[1].state_dict(),
                        gate_market_encoder=gate[2].state_dict(), gate_mean=gate[3], gate_std=gate[4],
                        optimizer=optimizer.state_dict(), round=round_index,
                        variant=name, validation_objective=score, seed=args.seed,
                        scale=scale, provenance=args.provenance,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                   folder / f"r{round_index}.pt")
        print(row, flush=True)
    for round_index, selection in ((best_round, "validation_selected"),
                                    (args.nft_iterations, "fixed_round")):
        row = dict(history[round_index], selection=selection)
        evaluation.append(dict(split="validation", **row))
        if test is not None:
            ckpt = torch.load(folder / f"r{round_index}.pt", map_location=device, weights_only=False)
            flow.load_state_dict(ckpt["flow"])
            _, rows = continuous(flow, gate, test, args.test_start, args, device, args.seed)
            pd.DataFrame(rows).to_csv(folder / f"{selection}_development_test.csv", index=False)
            evaluation.append(dict(split="development_test", variant=name, round=round_index,
                                   selection=selection, **performance(rows, test, args)))
    return evaluation, scale


def baseline(name, flow, gate, val, test, args, device):
    result = []
    for label, split, start in (("validation", val, args.val_start),
                                 ("development_test", test, args.test_start)):
        if split is not None:
            _, rows = continuous(flow, gate, split, start, args, device, args.seed)
            pd.DataFrame(rows).to_csv(args.out / f"{name}_{label}.csv", index=False)
            result.append(dict(variant=name, split=label, round=0, selection="baseline",
                               **performance(rows, split, args)))
    return result


def execution_ablation(source, initial, gate, val, test, args, device):
    flow = copy.deepcopy(initial).requires_grad_(False)
    checkpoint = torch.load(source, map_location=device, weights_only=False)
    flow.load_state_dict(checkpoint["flow"])
    result = []
    for generator, model in (("B", initial), (checkpoint["variant"], flow)):
        for execution in ("Mean", "Sample", "Mode"):
            for seed in (args.seed, args.seed + 1, args.seed + 2):
                for label, split, start in (("validation", val, args.val_start),
                                             ("development_test", test, args.test_start)):
                    if split is None:
                        continue
                    _, rows = continuous(model, gate, split, start, args, device, seed, execution)
                    pd.DataFrame(rows).to_csv(
                        args.out / f"N4_{generator}_{execution}_{seed}_{label}.csv", index=False)
                    result.append(dict(generator=generator, execution=execution, seed=seed,
                                       split=label, **performance(rows, split, args)))
    pd.DataFrame(result).to_csv(args.out / "N4_execution.csv", index=False)
    rows = []
    for seed in (args.seed, args.seed + 1, args.seed + 2):
        _, baseline_rows = continuous(initial, gate, val, args.val_start, args, device, seed)
        schedule = [row["action"] for row in baseline_rows]
        for name, model in (("B", initial), (checkpoint["variant"], flow)):
            _, replay = continuous(model, gate, val, args.val_start, args, device, seed,
                                   fixed_actions=schedule)
            rows.append(dict(generator=name, execution="Mean", seed=seed, split="validation",
                             schedule="B", **performance(replay, val, args)))
    pd.DataFrame(rows).to_csv(args.out / "N4_fixed_actions.csv", index=False)


def compare_revisions(control, mixed, initial, gate, val, args, device):
    records, _ = continuous(initial, gate, val, args.val_start, args, device, args.seed)
    eligible = [r for r in records if r[2].age and r[0] + args.branch_days <= len(val[0])]
    if not eligible:
        raise ValueError("revision diagnostics need a discretionary validation state and 20 days")
    chosen = [eligible[i] for i in np.linspace(
        0, len(eligible) - 1, min(len(eligible), args.nft_rollout_dates), dtype=int)]
    local, holdings, states, panels, feed = fixed_states(chosen, val)
    noise = persistent_bank(states, args.val_start + local, args.seed + 761, args.nft_candidates)
    args = copy.copy(args)
    args.train_start = args.val_start
    rivals, _ = generate(initial, holdings, states, panels, feed, noise, args, device)
    rows = []
    for name in ("B", control, mixed):
        flow = copy.deepcopy(initial)
        if name != "B":
            data = torch.load(args.out / name / f"r{args.nft_iterations}.pt",
                              map_location=device, weights_only=False)
            flow.load_state_dict(data["flow"])
        plans, _ = generate(flow, holdings, states, panels, feed, noise, args, device)
        scores, _ = branch_utilities(chosen, plans, rivals[:, 0], initial, gate, val,
                                     args, device, args.seed + 761)
        advantage, gap = advantages(scores, chosen)
        rows.append(dict(variant=name, states=len(chosen), **distribution(plans),
                         **credit_stats(advantage, gap)))
    pd.DataFrame(rows).to_csv(args.out / "N3_validation_revisions.csv", index=False)


def main():
    args, device, flow, clbc, gate, raw, train, val, test = setup()
    if args.c_pre_horizons:
        run_c_pre(args, device, flow, gate, raw, train, val, test)
        return
    if args.legacy_audit:
        audit_legacy(args, device, flow, gate, raw, train)
        return
    args.covariances = causal_ewma_covariances(raw)
    if args.resume_early:
        summary = pd.read_csv(args.out / "summary.csv").to_dict("records")
        summary = [row for row in summary if row["variant"] in {"A", "B", *VARIANTS}]
        for name in VARIANTS:
            checkpoint = torch.load(args.out / name / f"r{args.nft_iterations}.pt",
                                    map_location="cpu", weights_only=False)
            if checkpoint["provenance"] != args.provenance or checkpoint["seed"] != args.seed:
                raise ValueError(f"{name} baseline uses different inputs or seed")
        scale = checkpoint["scale"]
    else:
        summary = baseline("A", clbc, gate, val, test, args, device)
        summary += baseline("B", flow, gate, val, test, args, device)
        scale = None
        for name, beta in VARIANTS.items():
            result, scale = train_variant(name, beta, flow, gate, train, val, test,
                                          args, device, scale)
            summary += result
            pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
    if args.phase != "early":
        eligible = [r for r in summary
                    if r["variant"] in ("N1", "N2a", "N2b") and
                    r["split"] == "validation" and r["selection"] == "fixed_round"]
        selected = args.reward_variant or max(eligible, key=lambda r: r["validation_objective"])["variant"]
        (args.out / "N3_reward_selection.json").write_text(json.dumps(
            dict(variant=selected, round=args.nft_iterations, scores={
                row["variant"]: row["validation_objective"] for row in eligible}), indent=2))
        result, _ = train_variant("N3", VARIANTS[selected], flow, gate,
                                  train, val, test, args, device, scale, rolling=True)
        summary += result
        pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
        compare_revisions(selected, "N3", flow, gate, val, args, device)
        if args.phase == "all":
            execution_ablation(args.out / "N3" / f"r{args.nft_iterations}.pt",
                               flow, gate, val, test, args, device)


if __name__ == "__main__":
    main()

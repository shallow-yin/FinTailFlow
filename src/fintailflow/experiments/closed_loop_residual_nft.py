"""Train a causal residual trajectory flow and closed-loop DiffusionNFT update."""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import load_ff10
from ..models import AssetTokenResidualFlow, DirectAssetTokenFlow, ResidualTrajectoryFlow, TrajectoryPolicyFlow
from .closed_loop import (
    PlanState,
    choose_action,
    execute_action,
    realized_long_utility,
    standardized_feedback,
)
from .trajectory import execute_first_target
from .trajectory_state_aligned_ablation import fit_policy
from .scenario_alignment import check_range, load_training_bundle
from .metatrader_robust import conservative_scenario_advantage, transform_scenarios
from .risk_state import risk_feedback


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument(
        "--scenario-cache",
        default="artifacts/trajectory_long_holdout_5000_s500_scenario_cache.npz",
    )
    parser.add_argument("--condition-source", choices=["market", "momentum60"], default="market")
    parser.add_argument("--momentum-lookback", type=int, default=60)
    parser.add_argument(
        "--teacher-cache",
        default="artifacts/trajectory_long_holdout_5000_s500_teacher_cache.npz",
    )
    parser.add_argument("--training-days", type=int, default=4600)
    parser.add_argument("--validation-days", type=int, default=500)
    parser.add_argument("--proposal-scenarios", type=int, default=250)
    parser.add_argument("--scoring-scenarios", type=int, default=250)
    parser.add_argument("--policy-hidden", type=int, default=128)
    parser.add_argument("--condition-embedding-dim", type=int, default=64)
    parser.add_argument("--residual-architecture", choices=["baseline", "v3", "v4", "direct_v3"], default="baseline")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--dagger-epochs", type=int, default=0)
    parser.add_argument("--dagger-max-days", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--residual-epochs", type=int, default=300)
    parser.add_argument("--residual-patience", type=int, default=30)
    parser.add_argument("--recent-finetune-days", type=int, default=0,
                        help="Fine-tune BC on this many most recent real training dates; validation stays separate.")
    parser.add_argument("--recent-finetune-epochs", type=int, default=10)
    parser.add_argument("--recent-finetune-lr", type=float, default=1e-5)
    parser.add_argument("--recent-nft-iterations", type=int, default=0,
                        help="Fixed recent adaptation steps after long NFT checkpoint selection; 0 disables.")
    parser.add_argument("--recent-nft-lr", type=float, default=5e-6)
    parser.add_argument("--recent-nft-reference-weight", type=float, default=.01)
    parser.add_argument("--residual-flow-steps", type=int, default=20)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--cvar-alpha", type=float, default=0.05)
    parser.add_argument("--risk-weight", type=float, default=0.10)
    parser.add_argument("--branch-days", type=int, default=20)
    parser.add_argument("--gate-bootstrap-samples", type=int, default=256)
    parser.add_argument("--gate-confidence", type=float, default=0.95)
    parser.add_argument("--gate-mode", choices=["none", "expected", "strict"], default="expected")
    parser.add_argument("--latent-mode", choices=["daily", "plan"], default="daily",
                        help="plan: retain initial flow noise until the five-day plan expires.")
    parser.add_argument("--exploration-start", type=float, default=0.30)
    parser.add_argument("--exploration-end", type=float, default=0.05)
    parser.add_argument("--nft-iterations", type=int, default=20)
    parser.add_argument("--nft-rollout-dates", type=int, default=8)
    parser.add_argument("--nft-episodes-per-iteration", type=int, default=1,
                        help="Split each update's rollout states across this many independent, "
                             "non-overlapping episodes. --nft-rollout-dates is the total states "
                             "per update, divided evenly across episodes.")
    parser.add_argument("--nft-episode-days", type=int, default=256)
    parser.add_argument("--nft-candidates", type=int, default=8)
    parser.add_argument("--nft-beta", type=float, default=0.10)
    parser.add_argument("--nft-lr", type=float, default=1e-4)
    parser.add_argument("--advantage-clip", type=float, default=5.0)
    parser.add_argument("--nft-advantage-mode", choices=["group", "bc"], default="group",
                        help="group: standardized within-group advantage (legacy). bc: advantage "
                             "relative to a frozen BC anchor with its sign preserved.")
    parser.add_argument("--nft-bc-scale", type=float, default=1e-2,
                        help="Scale in 20-day CUMULATIVE net log growth. The reward itself is "
                             "average daily log growth; the BC-relative difference is multiplied "
                             "by branch_days before mapping, so the two units are never mixed.")
    parser.add_argument("--nft-net-growth-weight", type=float, default=0.,
                        help="Extra weight on realized daily net log growth in each NFT branch reward.")
    parser.add_argument("--ood-bc-augmentation", action="store_true",
                        help="Augment BC forecast paths with MetaTrader-style gain shocks and time reversal.")
    parser.add_argument("--nft-conservative-weight", type=float, default=0.,
                        help="Blend BC-relative branch reward with the worst paired scenario utility "
                             "over original, gain-shock, and reversed forecast paths (0 disables).")
    parser.add_argument("--ood-shock-fraction", type=float, default=.1)
    parser.add_argument("--direct-risk-features", action="store_true",
                        help="Keep raw forecast mean/vol/downside and causal EWMA log volatility per asset.")
    parser.add_argument("--nft-trust-max-l1", type=float, default=0.,
                        help="Maximum mean first-day L1 weight drift from frozen BC on the same "
                             "states and latent noise; reject and halve LR if exceeded (0 disables).")
    parser.add_argument("--reference-velocity-weight", type=float, default=1e-4)
    parser.add_argument("--quality-diversity-weight", type=float, default=0.0,
                        help="Experimental action-space diversity retention among positive-reward candidates only.")
    parser.add_argument("--old-policy-decay", type=float, default=0.10)
    parser.add_argument("--validation-frequency", type=int, default=5)
    parser.add_argument("--validation-states", type=int, default=8,
                        help="Legacy compatibility only; selection now uses ALL validation dates.")
    parser.add_argument("--initialize-controller", default=None,
                        help="Reuse an existing matched base policy and BC residual; NFT starts from BC.")
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="artifacts/closed_loop_residual_nft_aligned_v3.pt")
    return parser


def build_momentum_paths(raw: np.ndarray, start: int, count: int, scenarios: int,
                         horizon: int, lookback: int, seed: int) -> np.ndarray:
    """Build causal noisy five-day paths from trailing cross-sectional momentum."""
    rng = np.random.default_rng(seed)
    check_range(start, count, len(raw))
    if start < 2 or lookback < 2:
        raise ValueError("momentum paths need at least two past observations")
    assets = raw.shape[1]
    paths = np.empty((count, scenarios, horizon, assets), dtype=np.float32)
    for t in range(count):
        end = start + t
        hist = raw[max(0, end - lookback):end]
        cumulative = np.prod(1.0 + hist, axis=0) - 1.0
        score = (cumulative - cumulative.mean()) / (cumulative.std() + 1e-8)
        vol = hist.std(axis=0, ddof=1) if len(hist) > 1 else np.full(assets, .01)
        drift = np.clip(.0002 * score, -.002, .002)
        noise = rng.normal(size=(scenarios, horizon, assets))
        paths[t] = (drift + noise * np.maximum(vol, 1e-4) / np.sqrt(max(lookback, 1))).astype(np.float32)
    return paths


def align_training_plans(
    priors: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    horizon = priors.shape[1]
    base, target, masks = [], [], []
    for index, (prior, teacher) in enumerate(zip(priors, targets)):
        remaining = horizon - index % horizon
        mask = np.zeros(horizon, dtype=np.float32)
        mask[:remaining] = 1.0
        target_plan = teacher.copy()
        target_plan[remaining:] = prior[remaining:]
        base.append(prior)
        target.append(target_plan)
        masks.append(mask)
    return np.stack(base), np.stack(target), np.stack(masks)


def feedback_sequence(paths: np.ndarray, realized: np.ndarray) -> np.ndarray:
    if len(paths) != len(realized) or not len(paths):
        raise ValueError("forecast and realized arrays must have the same nonzero date count")
    result = [np.zeros(paths.shape[-1], dtype=np.float32)]
    for index in range(1, len(paths)):
        forecast = paths[index - 1, :, 0]
        result.append(standardized_feedback(
            realized[index - 1], forecast.mean(axis=0), forecast.std(axis=0)
        ).astype(np.float32))
    return np.stack(result)


def flow_matching_loss(
    model: ResidualTrajectoryFlow,
    scenarios: torch.Tensor,
    holdings: torch.Tensor,
    base: torch.Tensor,
    feedback: torch.Tensor,
    mask: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    clean = model.target_residual(base, target, mask)
    noise = torch.randn_like(clean)
    noise = (noise - noise.mean(dim=-1, keepdim=True)) * mask[:, :, None]
    time = torch.rand(len(clean), 1, device=clean.device)
    noised = (1 - time[:, :, None]) * noise + time[:, :, None] * clean
    velocity = clean - noise
    condition = model.condition(scenarios, holdings, base, feedback, mask)
    prediction = model(noised, time, condition, mask)
    squared = (prediction - velocity).square() * mask[:, :, None]
    return squared.sum() / (mask.sum().clamp_min(1) * model.assets)


def fit_residual(
    model: ResidualTrajectoryFlow,
    paths: np.ndarray,
    holdings: np.ndarray,
    base: np.ndarray,
    feedback: np.ndarray,
    masks: np.ndarray,
    targets: np.ndarray,
    training_days: int,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, float]]:
    tensors = [torch.from_numpy(value).float().to(device) for value in (
        paths, holdings, base, feedback, masks, targets
    )]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(args.seed + 7000)
    best, stale, best_state, history = float("inf"), 0, copy.deepcopy(model.state_dict()), []
    for epoch in range(1, args.residual_epochs + 1):
        model.train()
        order = torch.randperm(training_days, generator=generator, device=device)
        train_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            selected = order[start : start + args.batch_size]
            batch = [value[selected] for value in tensors]
            if getattr(args, "ood_bc_augmentation", False):
                kind = ("original", "shock", "reverse")[int(torch.randint(
                    0, 3, (1,), generator=generator, device=device))]
                if kind != "original":
                    changed = transform_scenarios(batch[0].detach().cpu().numpy(), kind,
                                                  args.ood_shock_fraction)
                    batch[0] = torch.from_numpy(changed).to(device)
            loss = flow_matching_loss(model, *batch)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            train_loss += float(loss.detach()) * len(selected)
        model.eval()
        with torch.no_grad():
            selected = slice(training_days, len(paths))
            validation = float(flow_matching_loss(model, *(value[selected] for value in tensors)))
        history.append({"stage": "residual_bc", "iteration": epoch,
                        "train_loss": train_loss / training_days,
                        "validation_loss": validation})
        if validation < best - 1e-7:
            best, stale, best_state = validation, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= args.residual_patience:
                break
    model.load_state_dict(best_state); return history


def finetune_recent_bc(model, paths, holdings, base, feedback, masks, targets,
                       training_days, args, device):
    """Fixed BC adaptation on the latest realized dates, without checkpoint selection."""
    count = args.recent_finetune_days
    if not 0 < count <= len(paths):
        raise ValueError("recent fine-tuning needs enough realized dates")
    if args.recent_finetune_epochs < 1 or args.recent_finetune_lr <= 0:
        raise ValueError("recent fine-tuning epochs and learning rate must be positive")
    tensors = [torch.from_numpy(value).float().to(device) for value in
               (paths, holdings, base, feedback, masks, targets)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.recent_finetune_lr, weight_decay=1e-4)
    history = []
    generator = torch.Generator(device=device).manual_seed(args.seed + 9900)
    for epoch in range(1, args.recent_finetune_epochs + 1):
        model.train(); total = 0.
        order = torch.randperm(count, generator=generator, device=device) + len(paths) - count
        for position in range(0, count, args.batch_size):
            index = order[position:position + args.batch_size]
            loss = flow_matching_loss(model, *(value[index] for value in tensors))
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            total += float(loss.detach()) * len(index)
        history.append({"stage": "recent_real_bc", "iteration": epoch,
                        "train_loss": total / count})
    model.eval()
    return history


def estimate_eta(
    holdings: np.ndarray,
    targets: np.ndarray,
    realized: np.ndarray,
    training_days: int,
    transaction_cost: float,
    alpha: float,
) -> float:
    logs = []
    for held, plan, actual in zip(holdings[:training_days], targets[:training_days], realized[:training_days]):
        _, _, net, _ = execute_first_target(held, plan[0], actual, transaction_cost)
        logs.append(np.log1p(net))
    losses = -np.lib.stride_tricks.sliding_window_view(np.asarray(logs), 5).sum(axis=1)
    return float(np.quantile(losses, 1.0 - alpha))


def policy_plan(
    policy: TrajectoryPolicyFlow | None,
    paths: np.ndarray,
    holdings: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    if policy is None:
        return np.repeat(np.asarray(holdings)[None], paths.shape[1], axis=0)
    prior = np.repeat(np.asarray(holdings)[None], paths.shape[1], axis=0)
    with torch.no_grad():
        return policy(
            torch.from_numpy(paths[None]).float().to(device),
            torch.from_numpy(holdings[None]).float().to(device),
            torch.from_numpy(prior[None]).float().to(device),
        ).squeeze(0).cpu().numpy()


def model_candidate(
    model: ResidualTrajectoryFlow,
    paths: np.ndarray,
    holdings: np.ndarray,
    state: PlanState,
    feedback: np.ndarray,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    base, mask = state.aligned()
    generator = torch.Generator(device=device).manual_seed(seed)
    initial_noise = None
    if getattr(args, "latent_mode", "daily") == "plan":
        if state.latent_noise is None:
            # Match daily sampling's first draw at plan birth; only the reuse
            # schedule differs in the paired inference ablation.
            state.latent_noise = torch.randn(
                model.horizon, model.assets, device=device, generator=generator).cpu().numpy()
        initial_noise = torch.from_numpy(state.persistent_noise(seed)[None, None]).to(device)
    with torch.no_grad():
        if getattr(args, "conditional_sampling", False) and hasattr(model, "sample_plans_conditional"):
            # Use exactly the remaining plan, causal feedback and mode that
            # were used to train the rolling adapters.
            delta = np.array([feedback.mean(), feedback.std(), paths.mean(), paths.std(),
                              paths[..., 0].mean(), paths[..., 0].std(),
                              float(state.age > 0), float(mask.sum())], dtype=np.float32)
            tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
            return model.sample_plans_conditional(
                tensor(paths[None]), tensor(holdings[None]), tensor(base[None]),
                tensor(feedback[None]), tensor(mask[None]), tensor(base[None]),
                tensor(mask[None]), tensor(mask.sum().reshape(1, 1)),
                tensor(delta[None]), int(state.age > 0), samples=1,
                steps=args.residual_flow_steps, generator=generator,
                initial_noise=initial_noise,
            ).squeeze(0).squeeze(0).cpu().numpy()
        return model.sample_plans(
            torch.from_numpy(paths[None]).float().to(device),
            torch.from_numpy(holdings[None]).float().to(device),
            torch.from_numpy(base[None]).float().to(device),
            torch.from_numpy(feedback[None]).float().to(device),
            torch.from_numpy(mask[None]).float().to(device),
            samples=1, steps=args.residual_flow_steps, generator=generator,
            initial_noise=initial_noise,
        ).squeeze(0).squeeze(0).cpu().numpy()


def initial_state(base: np.ndarray, mask: np.ndarray) -> PlanState:
    remaining = int(mask.sum()); age = len(mask) - remaining
    full = np.concatenate([np.repeat(base[:1], age, axis=0), base[:remaining]], axis=0)
    return PlanState(full, age=age)


def rollout_branch(
    first_action: str,
    first_candidate: np.ndarray | None,
    start: int,
    initial_holdings: np.ndarray,
    initial_base: np.ndarray,
    initial_mask: np.ndarray,
    continuation: ResidualTrajectoryFlow,
    base_policy: TrajectoryPolicyFlow,
    paths: np.ndarray,
    feedback: np.ndarray,
    realized: np.ndarray,
    eta: float,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    exploration: float = 0.0,
    first_noise: np.ndarray | None = None,
    *,
    utility_horizons: tuple[int, ...] | None = None,
) -> float | np.ndarray:
    check_range(start, args.branch_days, len(realized))
    if len(paths) != len(realized) or len(feedback) != len(paths):
        raise ValueError("branch arrays have inconsistent dates")
    held = initial_holdings.copy(); state = initial_state(initial_base, initial_mask)
    if getattr(args, "latent_mode", "daily") == "plan":
        if first_noise is not None:
            state.latent_noise = np.asarray(first_noise, dtype=np.float32).copy()
        state.persistent_noise(seed)
    logs = []
    for offset in range(args.branch_days):
        index = start + offset
        if state.expired:
            if getattr(args, "conditional_sampling", False):
                plan = np.repeat(held[None], continuation.horizon, axis=0)
            else:
                plan = policy_plan(base_policy, paths[index, : args.proposal_scenarios], held, device)
            state = PlanState(plan)
        aligned, mask = state.aligned()
        if offset == 0:
            action, candidate = first_action, first_candidate
        else:
            candidate = model_candidate(
                continuation, paths[index, : args.proposal_scenarios], held, state,
                feedback[index], seed + 1000 + offset, args, device,
            )
            if getattr(args, "execution_gate", None) is not None:
                # NFT continuation must execute the same frozen Gate B as
                # inference. A newly born plan always starts with REVISE.
                if state.age == 0:
                    action = "REVISE"
                else:
                    decision, _ = args.gate_decision_fn(
                        *args.execution_gate, held, aligned, mask,
                        feedback[index], paths[index], int(state.age > 0), device)
                    action = ("HOLD", "KEEP", "REVISE")[decision]
            elif getattr(args, "force_revise", False):
                action = "REVISE"
            elif getattr(args, "require_execution_gate", False):
                raise ValueError("corrected NFT continuation requires this fold's Gate B")
            else:
                action, _ = choose_action(
                paths[index, args.proposal_scenarios : args.proposal_scenarios + args.scoring_scenarios],
                aligned, mask, held, candidate,
                transaction_cost=args.transaction_cost_bps / 10_000, eta=eta,
                alpha=args.cvar_alpha, risk_weight=args.risk_weight,
                bootstrap_samples=args.gate_bootstrap_samples,
                confidence=args.gate_confidence, rng=np.random.default_rng(seed + offset),
                mode=args.gate_mode,
            )
            # Behaviour-policy exploration only affects continuation. Candidate
            # quality at offset zero is always measured under forced REVISE.
            explore_rng = np.random.default_rng(seed + 10_000 + offset)
            if getattr(args, "execution_gate", None) is None and args.gate_mode != "none" and explore_rng.random() < exploration:
                action = ("HOLD", "KEEP", "REVISE")[int(explore_rng.integers(0, 3))]
        _, _, net, held, _ = execute_action(
            state, action, held, realized[index], args.transaction_cost_bps / 10_000,
            candidate,
        )
        logs.append(np.log1p(net))
    def utility(values):
        return realized_long_utility(
            values, eta=eta, alpha=args.cvar_alpha, risk_weight=args.risk_weight,
            risk_horizon=5,
        ) + getattr(args, "nft_net_growth_weight", 0.) * float(np.mean(values))

    values = np.asarray(logs)
    if utility_horizons is None:
        return utility(values)
    if any(not 5 <= days <= len(values) for days in utility_horizons):
        raise ValueError("utility horizons must be within the completed rollout")
    return np.asarray([utility(values[:days]) for days in utility_horizons])


def candidate_rewards(
    candidates: np.ndarray,
    indices: np.ndarray,
    continuation: ResidualTrajectoryFlow,
    base_policy: TrajectoryPolicyFlow,
    paths: np.ndarray,
    holdings: np.ndarray,
    base: np.ndarray,
    masks: np.ndarray,
    feedback: np.ndarray,
    realized: np.ndarray,
    eta: float,
    args: argparse.Namespace,
    device: torch.device,
    exploration: float = 0.0,
    candidate_noises: np.ndarray | None = None,
) -> np.ndarray:
    persistent = getattr(args, "latent_mode", "daily") == "plan"
    if persistent:
        if candidate_noises is None or candidate_noises.shape != candidates.shape:
            raise ValueError("persistent candidate branches need each candidate's exact source noise")
        if not np.all(masks[indices].sum(-1) == masks.shape[-1]):
            raise ValueError("persistent-mode NFT branches must start at a plan birth")
    rewards = np.empty(candidates.shape[:2], dtype=np.float32)
    for row, index in enumerate(indices):
        common_seed = args.seed + int(index) * 100
        keep = rollout_branch(
            "KEEP", None, int(index), holdings[index], base[index], masks[index],
            continuation, base_policy, paths, feedback, realized, eta, args, device,
            common_seed, exploration=exploration,
        )
        hold = rollout_branch(
            "HOLD", None, int(index), holdings[index], base[index], masks[index],
            continuation, base_policy, paths, feedback, realized, eta, args, device,
            common_seed, exploration=exploration,
        )
        for column, candidate in enumerate(candidates[row]):
            revise = rollout_branch(
                "REVISE", candidate, int(index), holdings[index], base[index], masks[index],
                continuation, base_policy, paths, feedback, realized, eta, args, device,
                common_seed, exploration=exploration,
                first_noise=candidate_noises[row, column] if persistent else None,
            )
            rewards[row, column] = revise - max(keep, hold)
    return rewards


def collect_on_policy_states(
    continuation: ResidualTrajectoryFlow,
    base_policy: TrajectoryPolicyFlow,
    paths: np.ndarray,
    realized: np.ndarray,
    feedback: np.ndarray,
    initial_holdings: np.ndarray,
    initial_base: np.ndarray,
    initial_mask: np.ndarray,
    start: int,
    count: int,
    epsilon: float,
    eta: float,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refresh a contiguous causal behaviour-policy episode.

    The caller supplies an explicit reset state; no teacher holdings are needed.
    """
    held = initial_holdings.copy()
    state = initial_state(initial_base, initial_mask)
    rng = np.random.default_rng(args.seed + 70_000 + start)
    indices, held_rows, base_rows, mask_rows = [], [], [], []
    for index in range(start, start + count):
        if state.expired:
            state = PlanState(policy_plan(
                base_policy, paths[index, :args.proposal_scenarios], held, device
            ))
        aligned, mask = state.aligned()
        indices.append(index); held_rows.append(held.copy())
        base_rows.append(aligned.copy()); mask_rows.append(mask.copy())
        candidate = model_candidate(
            continuation, paths[index, :args.proposal_scenarios], held, state,
            feedback[index], args.seed + 80_000 + index, args, device,
        )
        action, _ = choose_action(
            paths[index, args.proposal_scenarios:args.proposal_scenarios + args.scoring_scenarios],
            aligned, mask, held, candidate,
            transaction_cost=args.transaction_cost_bps / 10_000, eta=eta,
            alpha=args.cvar_alpha, risk_weight=args.risk_weight,
            bootstrap_samples=args.gate_bootstrap_samples,
            confidence=args.gate_confidence, rng=np.random.default_rng(args.seed + index),
            mode=args.gate_mode,
        )
        if args.gate_mode != "none" and rng.random() < epsilon:
            action = ("HOLD", "KEEP", "REVISE")[int(rng.integers(0, 3))]
        _, _, _, held, _ = execute_action(
            state, action, held, realized[index], args.transaction_cost_bps / 10_000,
            candidate,
        )
    return (np.asarray(indices), np.asarray(held_rows, dtype=np.float32),
            np.asarray(base_rows, dtype=np.float32), np.asarray(mask_rows, dtype=np.float32))


def continuous_validation(
    model: ResidualTrajectoryFlow, base_policy: TrajectoryPolicyFlow,
    paths: np.ndarray, realized: np.ndarray, feedback: np.ndarray, start: int,
    eta: float, args: argparse.Namespace, device: torch.device, *, return_logs: bool = False,
) -> dict:
    """Actual deployment, with equal initial holdings and no resets/exploration."""
    if len(paths) - start < 5:
        raise ValueError("continuous validation requires at least five days")
    held = np.full(paths.shape[-1], 1 / paths.shape[-1], dtype=np.float32)
    state = None
    logs, turnovers, revises, holds = [], [], [], []
    with torch.no_grad():
        for index in range(start, len(paths)):
            if state is None or state.expired:
                state = PlanState(policy_plan(base_policy, paths[index, :args.proposal_scenarios], held, device))
            aligned, mask = state.aligned()
            candidate = model_candidate(model, paths[index, :args.proposal_scenarios], held,
                                        state, feedback[index], args.seed + 50_000 + index, args, device)
            action, _ = choose_action(
                paths[index, args.proposal_scenarios:args.proposal_scenarios + args.scoring_scenarios],
                aligned, mask, held, candidate, transaction_cost=args.transaction_cost_bps / 10_000,
                eta=eta, alpha=args.cvar_alpha, risk_weight=args.risk_weight,
                bootstrap_samples=args.gate_bootstrap_samples, confidence=args.gate_confidence,
                rng=np.random.default_rng(args.seed + 50_000 + index), mode=args.gate_mode,
            )
            before = held.copy()
            _, _, net, held, target = execute_action(
                state, action, held, realized[index], args.transaction_cost_bps / 10_000, candidate)
            logs.append(np.log1p(net)); turnovers.append(.5 * np.abs(target - before).sum())
            revises.append(action == "REVISE"); holds.append(action == "HOLD")
    result = {
        "validation_utility": realized_long_utility(np.asarray(logs), eta=eta,
            alpha=args.cvar_alpha, risk_weight=args.risk_weight, risk_horizon=5),
        "validation_days": float(len(logs)),
        "validation_annualized_net_return": float(np.expm1(np.mean(logs) * 252)),
        "validation_turnover": float(np.mean(turnovers)),
        "validation_revise_rate": float(np.mean(revises)),
        "validation_hold_rate": float(np.mean(holds)),
    }
    if return_logs:
        result["log_returns"] = np.asarray(logs)
    return result


def candidate_diagnostics(candidates: np.ndarray, masks: np.ndarray,
                          rewards: np.ndarray) -> dict[str, float]:
    """Action-space diversity, distinct from diversification within one portfolio.

    These diagnostics do not award a return bonus for noise or concentration.
    Dominant-asset coverage is only a proxy, not proof of multimodality.
    """
    distances, good_distances, plan_distances, coverage = [], [], [], []
    for plans, mask, reward in zip(candidates, masks, rewards, strict=True):
        first = plans[:, 0]
        coverage.append(len(np.unique(first.argmax(axis=-1))))
        for i in range(len(plans)):
            for j in range(i + 1, len(plans)):
                distance = float(np.abs(first[i] - first[j]).sum())
                distances.append(distance)
                plan_distances.append(float((np.abs(plans[i] - plans[j]).sum(-1) * mask).sum() / mask.sum()))
                if reward[i] > 0 and reward[j] > 0:
                    good_distances.append(distance)
    return {
        "candidate_first_weight_pair_l1": float(np.mean(distances)) if distances else 0.0,
        "candidate_plan_pair_l1": float(np.mean(plan_distances)) if plan_distances else 0.0,
        "positive_candidate_pair_l1": float(np.mean(good_distances)) if good_distances else float("nan"),
        "positive_candidate_pair_count": float(len(good_distances)),
        "candidate_dominant_asset_coverage": float(np.mean(coverage)),
        "candidate_beats_hold_keep_fraction": float(np.mean(rewards > 0)),
        "candidate_best_incremental_utility": float(rewards.max(axis=1).mean()),
    }


def quality_diversity_floor(predicted: torch.Tensor, sampled: torch.Tensor,
                            masks: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    """Retain half the existing distance between two useful sampled plans.

    This optional regularizer is a project extension, not the DiffusionNFT loss.
    It never rewards unbounded spread, portfolio concentration, or poor actions.
    Distances are measured on live weights, not unconstrained logits.
    """
    sample_count = predicted.shape[1]
    if sample_count < 2:
        return predicted.sum() * 0
    left, right = torch.triu_indices(sample_count, sample_count, offset=1, device=predicted.device)
    valid = masks[:, None, :]
    denominator = valid.sum(-1).clamp_min(1)
    target_distance = ((sampled[:, left] - sampled[:, right]).abs().sum(-1) * valid).sum(-1) / denominator
    distance = ((predicted[:, left] - predicted[:, right]).abs().sum(-1) * valid).sum(-1) / denominator
    useful = positive[:, left] & positive[:, right] & (target_distance > .02)
    penalty = torch.relu(.5 * target_distance.detach() - distance).square()
    return (penalty * useful).sum() / useful.sum().clamp_min(1)


def bc_relative_probability(relative: np.ndarray, scale: float) -> np.ndarray:
    """Map BC-relative advantage to a probability without removing its sign.

    Unlike the within-group rule, this never subtracts a group mean: a
    candidate that loses to the BC anchor keeps a target below one half, so
    the update cannot treat "best of a bad group" as an improvement.
    """
    if scale <= 0:
        raise ValueError("nft_bc_scale must be positive")
    return np.clip(.5 + .5 * np.clip(np.asarray(relative) / scale, -1., 1.), 0., 1.)


def nft_loss(
    current: ResidualTrajectoryFlow,
    old: ResidualTrajectoryFlow,
    reference: ResidualTrajectoryFlow,
    clean: torch.Tensor,
    condition: torch.Tensor,
    mask: torch.Tensor,
    probability: torch.Tensor,
    args: argparse.Namespace,
    *, base_plan: torch.Tensor | None = None, positive_reward: torch.Tensor | None = None,
    reference_condition: torch.Tensor | None = None,
    old_condition: torch.Tensor | None = None,
    gradient_audit: dict | None = None,
) -> tuple[torch.Tensor, float, float, float]:
    flat_mask = mask[:, :, None]
    noise = torch.randn_like(clean)
    noise = (noise - noise.mean(dim=-1, keepdim=True)) * flat_mask
    time = torch.rand(len(clean), 1, device=clean.device)
    noised = (1 - time[:, :, None]) * noise + time[:, :, None] * clean
    with torch.no_grad():
        old_velocity = old(noised, time, old_condition if old_condition is not None else condition, mask)
        reference_velocity = reference(noised, time, reference_condition if reference_condition is not None else condition, mask)
    current_velocity = current(noised, time, condition, mask)
    positive = (1 - args.nft_beta) * old_velocity + args.nft_beta * current_velocity
    negative = (1 + args.nft_beta) * old_velocity - args.nft_beta * current_velocity
    positive_clean = noised + (1 - time[:, :, None]) * positive
    negative_clean = noised + (1 - time[:, :, None]) * negative
    valid = flat_mask.sum(dim=(1, 2)).clamp_min(1) * current.assets
    with torch.no_grad():
        positive_scale = ((positive_clean - clean).abs() * flat_mask).sum((1, 2)) / valid
        negative_scale = ((negative_clean - clean).abs() * flat_mask).sum((1, 2)) / valid
        positive_scale = positive_scale.clamp_min(1e-5)
        negative_scale = negative_scale.clamp_min(1e-5)
    positive_loss = ((positive_clean - clean).square() * flat_mask).sum((1, 2)) / valid / positive_scale
    negative_loss = ((negative_clean - clean).square() * flat_mask).sum((1, 2)) / valid / negative_scale
    policy_loss = args.advantage_clip * (
        probability * positive_loss + (1 - probability) * negative_loss
    ).mean() / args.nft_beta
    reference_loss = ((current_velocity - reference_velocity).square() * flat_mask).sum() / flat_mask.sum().clamp_min(1) / current.assets
    diversity_loss = current_velocity.sum() * 0
    weight = getattr(args, "quality_diversity_weight", 0.0)
    if weight and base_plan is not None and positive_reward is not None:
        current_clean = noised + (1 - time[:, :, None]) * current_velocity
        predicted_plans = current.apply(base_plan, current_clean, mask)
        sampled_plans = current.apply(base_plan, clean, mask).detach()
        k = args.nft_candidates
        diversity_loss = quality_diversity_floor(
            predicted_plans.reshape(-1, k, current.horizon, current.assets),
            sampled_plans.reshape(-1, k, current.horizon, current.assets),
            mask.reshape(-1, k, current.horizon)[:, 0], positive_reward.reshape(-1, k))
    total = policy_loss + args.reference_velocity_weight * reference_loss + weight * diversity_loss
    if gradient_audit is not None:
        params = [(name, p) for name, p in current.named_parameters() if p.requires_grad]
        terms = {
            "positive": args.advantage_clip * (probability * positive_loss).mean() / args.nft_beta,
            "negative": args.advantage_clip * ((1 - probability) * negative_loss).mean() / args.nft_beta,
            "policy": policy_loss,
            "fm_anchor": reference_loss,
            "weighted_fm_anchor": args.reference_velocity_weight * reference_loss,
        }
        gradient_audit["trainable_parameters"] = sum(p.numel() for _, p in params)
        for label, term in terms.items():
            grads = torch.autograd.grad(term, [p for _, p in params], retain_graph=True,
                                        allow_unused=True)
            norms = [(name, grad.detach().square().sum())
                     for (name, _), grad in zip(params, grads) if grad is not None]
            gradient_audit[f"{label}_grad_norm"] = float(sum(n for _, n in norms).sqrt())
            adapter = [n for name, n in norms if name.startswith("rolling_adapter.")]
            if adapter:
                gradient_audit[f"{label}_adapter_grad_norm"] = float(sum(adapter).sqrt())
    return total, float(policy_loss.detach()), float(reference_loss.detach()), float(diversity_loss.detach())


def train_nft(
    pretrained: ResidualTrajectoryFlow,
    base_policy: TrajectoryPolicyFlow,
    paths: np.ndarray,
    holdings: np.ndarray,
    base: np.ndarray,
    masks: np.ndarray,
    feedback: np.ndarray,
    realized: np.ndarray,
    training_days: int,
    eta: float,
    args: argparse.Namespace,
    device: torch.device,
    *, recent_fixed: bool = False,
) -> tuple[ResidualTrajectoryFlow, list[dict[str, float]], int]:
    current = copy.deepcopy(pretrained); old = copy.deepcopy(pretrained).requires_grad_(False)
    reference = copy.deepcopy(pretrained).requires_grad_(False)
    # The BC scenario representation is a shared frozen feature map.  Conditions
    # are deliberately computed once by ``old`` for all three velocity fields.
    current.scenario_encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW(current.parameters(), lr=args.nft_lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed + 20_000)
    train_stop = training_days - args.branch_days + 1
    if train_stop <= 0:
        raise ValueError("training split is shorter than branch_days")
    if not 0 <= args.exploration_end <= args.exploration_start <= 1:
        raise ValueError("exploration probabilities must satisfy 0 <= end <= start <= 1")
    if getattr(args, "quality_diversity_weight", 0.0) < 0:
        raise ValueError("quality diversity weight must be nonnegative")
    if getattr(args, "nft_net_growth_weight", 0.) < 0:
        raise ValueError("nft_net_growth_weight must be nonnegative")
    conservative_weight = float(getattr(args, "nft_conservative_weight", 0.))
    if not 0 <= conservative_weight <= 1:
        raise ValueError("nft_conservative_weight must lie in [0, 1]")
    if conservative_weight and args.nft_advantage_mode != "bc":
        raise ValueError("conservative scenario target requires BC-relative advantage")
    if not 0 < getattr(args, "ood_shock_fraction", .1) <= 1:
        raise ValueError("ood_shock_fraction must lie in (0, 1]")
    trust_max_l1 = float(getattr(args, "nft_trust_max_l1", 0.))
    if trust_max_l1 < 0 or trust_max_l1 > 2:
        raise ValueError("nft_trust_max_l1 must lie in [0, 2]")
    if trust_max_l1 and args.nft_advantage_mode != "bc":
        raise ValueError("NFT trust region requires BC-relative advantage")
    best_state = copy.deepcopy(current.state_dict()); best_iteration = 0
    baseline = {} if recent_fixed else continuous_validation(
        current, base_policy, paths, realized, feedback, training_days, eta, args, device)
    baseline_score = best_score = baseline.get("validation_utility", float("nan"))
    history = [{"stage": "nft", "iteration": 0, **baseline,
                "validation_incremental_utility": 0.0}]

    def save_snapshot(model, iteration, tag):
        # All files are written alongside --out; server runs keep artifacts remote.
        if not getattr(args, "out", None):
            return
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "base_policy": base_policy.state_dict() if base_policy is not None else None, "residual_bc": pretrained.state_dict(),
            "residual_nft": model.state_dict(), "assets": pretrained.assets,
            "horizon": pretrained.horizon, "hidden": args.policy_hidden,
            "embedding_dim": args.condition_embedding_dim, "eta": eta,
            "selected_nft_iteration": iteration,
            "config": getattr(args, "_run_config", {k: v for k, v in vars(args).items() if not k.startswith("_")}),
        }
        target = output.with_name(f"{output.stem}_{tag}.pt")
        temporary = target.with_suffix(".tmp")
        torch.save(state, temporary); temporary.replace(target)
        # Keep the best long checkpoint available even if training is interrupted
        # before the recent-adaptation stage starts.
        if tag == "selected" and not recent_fixed and getattr(args, "recent_nft_iterations", 0):
            long_target = output.with_name(f"{output.stem}_long.pt")
            long_state = {**state, "config": {**state["config"], "stage": "long_nft"}}
            long_temporary = long_target.with_suffix(".tmp")
            torch.save(long_state, long_temporary); long_temporary.replace(long_target)
        pd.DataFrame(history).to_csv(output.with_name(f"{output.stem}_nft_history.csv"), index=False)

    save_snapshot(current, 0, "selected")
    print(f"nft baseline continuous utility={baseline_score:.8g} days={len(paths)-training_days}", flush=True)
    for iteration in range(1, args.nft_iterations + 1):
        epsilon = args.exploration_start + (
            args.exploration_end - args.exploration_start
        ) * (iteration - 1) / max(args.nft_iterations - 1, 1)
        if args.gate_mode == "none":
            epsilon = 0.0
        episodes = max(1, int(getattr(args, "nft_episodes_per_iteration", 1)))
        episode_days = int(getattr(args, "nft_episode_days", 256))
        if episodes == 1:
            episode_count = min(max(args.nft_rollout_dates, episode_days), train_stop)
            starts = [int(rng.integers(0, train_stop - episode_count + 1))]
        else:
            # Stratify independent episodes across the training split so the
            # update sees several market regimes instead of one contiguous run.
            episode_count = min(episode_days, train_stop // episodes)
            if episode_count < 5:
                raise ValueError("nft_episode_days is too small for the requested episode count")
            block = train_stop // episodes
            starts = []
            for episode_index in range(episodes):
                low = episode_index * block
                high = (episode_index + 1) * block - episode_count
                if high < low:
                    raise ValueError("training split cannot hold the requested episode count")
                starts.append(int(rng.integers(low, high + 1)))
        states_per_episode, remainder = divmod(args.nft_rollout_dates, episodes)
        index_parts, holdings_parts, base_parts, mask_parts = [], [], [], []
        eligible_total = 0
        for episode_index, episode_start in enumerate(starts):
            reset_holdings = np.full(paths.shape[-1], 1 / paths.shape[-1], dtype=np.float32)
            reset_plan = policy_plan(base_policy, paths[episode_start, :args.proposal_scenarios], reset_holdings, device)
            indices_e, holdings_e, base_e, masks_e = collect_on_policy_states(
                old, base_policy, paths, realized, feedback, reset_holdings,
                reset_plan, np.ones(paths.shape[-2], dtype=np.float32), episode_start, episode_count,
                epsilon, eta, args, device,
            )
            # Sample diverse dates from a longer executed episode, not teacher resets.
            eligible = np.arange(episode_count)
            if getattr(args, "latent_mode", "daily") == "plan":
                # A mode is selected only at plan birth. Do not train mid-plan mode
                # changes that the deployed persistent controller cannot execute.
                eligible = eligible[masks_e.sum(-1) == old.horizon]
            eligible_total += int(len(eligible))
            take = min(states_per_episode + (1 if episode_index < remainder else 0), len(eligible))
            selected = np.sort(rng.choice(eligible, take, replace=False))
            index_parts.append(indices_e[selected])
            holdings_parts.append(holdings_e[selected])
            base_parts.append(base_e[selected])
            mask_parts.append(masks_e[selected])
        indices = np.concatenate(index_parts)
        episode_holdings = np.concatenate(holdings_parts, axis=0)
        episode_base = np.concatenate(base_parts, axis=0)
        episode_masks = np.concatenate(mask_parts, axis=0)
        episode_start = starts[0]
        path_tensor = torch.from_numpy(paths[indices, : args.proposal_scenarios]).float().to(device)
        holdings_tensor = torch.from_numpy(episode_holdings).float().to(device)
        base_tensor = torch.from_numpy(episode_base).float().to(device)
        feedback_tensor = torch.from_numpy(feedback[indices]).float().to(device)
        mask_tensor = torch.from_numpy(episode_masks).float().to(device)
        condition = old.condition(path_tensor, holdings_tensor, base_tensor, feedback_tensor, mask_tensor)
        generator = torch.Generator(device=device).manual_seed(args.seed + iteration)
        with torch.no_grad():
            candidate_noises = None
            initial_noise = None
            if getattr(args, "latent_mode", "daily") == "plan":
                initial_noise = torch.randn(len(indices), args.nft_candidates, old.horizon, old.assets,
                    generator=generator, device=device, dtype=condition.dtype)
                candidate_noises = initial_noise.cpu().numpy()
            clean = old.sample_residuals(
                condition, mask_tensor, samples=args.nft_candidates,
                steps=args.residual_flow_steps, generator=generator, initial_noise=initial_noise,
            )
            expanded_base = base_tensor[:, None].expand(-1, args.nft_candidates, -1, -1).reshape(-1, old.horizon, old.assets)
            expanded_mask = mask_tensor[:, None].expand(-1, args.nft_candidates, -1).reshape(-1, old.horizon)
            plans = old.apply(expanded_base, clean.reshape(-1, old.horizon, old.assets), expanded_mask)
            candidates = plans.reshape(len(indices), args.nft_candidates, old.horizon, old.assets).cpu().numpy()
        reward_holdings = holdings.copy(); reward_base = base.copy(); reward_masks = masks.copy()
        reward_holdings[indices] = episode_holdings
        reward_base[indices] = episode_base
        reward_masks[indices] = episode_masks
        rewards = candidate_rewards(
            candidates, indices, old, base_policy, paths, reward_holdings, reward_base, reward_masks,
            feedback, realized, eta, args, device, exploration=epsilon,
            candidate_noises=candidate_noises,
        )
        diversity = candidate_diagnostics(candidates, episode_masks, rewards)
        accepted = []
        for row, index in enumerate(indices):
            for candidate in candidates[row]:
                action, _ = choose_action(
                    paths[index, args.proposal_scenarios:args.proposal_scenarios + args.scoring_scenarios],
                    episode_base[row], episode_masks[row], episode_holdings[row], candidate,
                    transaction_cost=args.transaction_cost_bps / 10_000, eta=eta,
                    alpha=args.cvar_alpha, risk_weight=args.risk_weight,
                    bootstrap_samples=args.gate_bootstrap_samples, confidence=args.gate_confidence,
                    rng=np.random.default_rng(args.seed + int(index)), mode=args.gate_mode)
                accepted.append(action == "REVISE")
        diversity["candidate_gate_accept_fraction"] = float(np.mean(accepted))
        accepted = np.asarray(accepted).reshape(rewards.shape)
        advantage_mode = getattr(args, "nft_advantage_mode", "group")
        bc_metrics = {}
        if advantage_mode == "bc":
            # A paired, frozen-BC anchor at the same state and branch seed.
            # Its exact initial noise is carried through the branch, matching
            # the persistent-latent treatment of the sampled candidates.
            with torch.no_grad():
                bc_initial_noise = torch.randn(
                    len(indices), 1, old.horizon, old.assets,
                    generator=generator, device=device, dtype=condition.dtype)
                bc_clean = reference.sample_residuals(
                    condition, mask_tensor, samples=1, steps=args.residual_flow_steps,
                    generator=generator, initial_noise=bc_initial_noise)
                bc_plans = reference.apply(
                    base_tensor, bc_clean.reshape(-1, old.horizon, old.assets), mask_tensor)
                bc_candidates = bc_plans.reshape(
                    len(indices), 1, old.horizon, old.assets).cpu().numpy()
            bc_rewards = candidate_rewards(
                bc_candidates, indices, old, base_policy, paths,
                reward_holdings, reward_base, reward_masks, feedback, realized,
                eta, args, device, exploration=epsilon,
                candidate_noises=bc_initial_noise.cpu().numpy(),
            )
            bc_reward = bc_rewards[:, :1]
            relative = rewards - bc_reward
            if conservative_weight:
                conservative = np.stack([
                    conservative_scenario_advantage(
                        paths[index, args.proposal_scenarios:
                              args.proposal_scenarios + args.scoring_scenarios],
                        candidates[row], bc_candidates[row, 0], episode_holdings[row],
                        transaction_cost=args.transaction_cost_bps / 10_000,
                        eta=eta, alpha=args.cvar_alpha, risk_weight=args.risk_weight,
                        top_fraction=args.ood_shock_fraction,
                    ) for row, index in enumerate(indices)
                ])
                # The independent scoring panel constrains the executed branch
                # advantage; it does not replace the realized branch reward.
                relative = (1 - conservative_weight) * relative + \
                    conservative_weight * np.minimum(relative, conservative)
            positive_reward_np = relative > 0
            bc_metrics = {
                # Reward is average daily log growth. Keep both units explicit:
                # cumulative = daily * branch_days, used only for the probability scale.
                "bc_anchor_reward_mean": float(bc_reward.mean()),
                "bc_relative_mean_daily": float(relative.mean()),
                "bc_relative_std_daily": float(relative.std()),
                "bc_relative_cum_mean": float(relative.mean() * args.branch_days),
                "bc_relative_cum_std": float(relative.std() * args.branch_days),
                "bc_relative_positive_fraction": float(np.mean(relative > 0)),
            }
            if conservative_weight:
                bc_metrics["conservative_scenario_mean_daily"] = float(conservative.mean())
                bc_metrics["conservative_scenario_positive_fraction"] = float(np.mean(conservative > 0))
        else:
            positive_reward_np = rewards > 0
        diversity["positive_candidate_rejected_fraction"] = (
            float(np.mean(~accepted[positive_reward_np])) if np.any(positive_reward_np)
            else float("nan"))
        std = rewards.std(axis=1, keepdims=True)
        active = std[:, 0] >= 1e-8
        if active.any():
            if advantage_mode == "bc":
                probability = bc_relative_probability(
                    relative * args.branch_days, args.nft_bc_scale)
            else:
                advantages = (rewards - rewards.mean(axis=1, keepdims=True)) / np.maximum(std, 1e-8)
                probability = np.clip(0.5 + np.clip(advantages, -args.advantage_clip, args.advantage_clip) /
                                      (2 * args.advantage_clip), 0, 1)
            flat_active = np.repeat(active, args.nft_candidates)
            flat_clean = clean.reshape(-1, old.horizon, old.assets)[flat_active]
            flat_condition = condition.repeat_interleave(args.nft_candidates, dim=0)[flat_active]
            flat_mask = mask_tensor.repeat_interleave(args.nft_candidates, dim=0)[flat_active]
            flat_probability = torch.from_numpy(probability.reshape(-1)[flat_active]).float().to(device)
            loss, policy_loss, reference_loss, diversity_loss = nft_loss(
                current, old, reference, flat_clean, flat_condition, flat_mask,
                flat_probability, args, base_plan=expanded_base[flat_active],
                positive_reward=torch.from_numpy(
                    positive_reward_np.reshape(-1)[flat_active]).to(device),
            )
            before_step = copy.deepcopy(current.state_dict()) if trust_max_l1 else None
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(current.parameters(), 1.0); optimizer.step()
            trust_drift = float("nan"); trust_rejected = False
            if trust_max_l1:
                with torch.no_grad():
                    trust_clean = current.sample_residuals(
                        condition, mask_tensor, samples=1, steps=args.residual_flow_steps,
                        initial_noise=bc_initial_noise,
                    )
                    trust_plan = current.apply(
                        base_tensor, trust_clean[:, 0], mask_tensor).cpu().numpy()
                    trust_drift = float(np.abs(
                        trust_plan[:, 0] - bc_candidates[:, 0, 0]).sum(axis=-1).mean())
                if not np.isfinite(trust_drift) or trust_drift > trust_max_l1:
                    current.load_state_dict(before_step)
                    for group in optimizer.param_groups:
                        group["lr"] *= .5
                    trust_rejected = True
        else:
            loss = torch.tensor(0.0); policy_loss = reference_loss = diversity_loss = 0.0
            trust_drift = float("nan"); trust_rejected = False
        with torch.no_grad():
            for old_parameter, parameter in zip(old.parameters(), current.parameters(), strict=True):
                old_parameter.mul_(args.old_policy_decay).add_(parameter, alpha=1 - args.old_policy_decay)
        validation_score = np.nan
        validation = {}
        if not recent_fixed and (iteration % args.validation_frequency == 0 or iteration == args.nft_iterations):
            validation = continuous_validation(current, base_policy, paths, realized, feedback,
                                               training_days, eta, args, device)
            validation_score = validation["validation_utility"]
            if validation_score > best_score + 1e-9:
                best_score = validation_score; best_iteration = iteration
                best_state = copy.deepcopy(current.state_dict())
        history.append({
            "stage": "nft", "iteration": iteration, "loss": float(loss.detach()),
            "policy_loss": policy_loss, "reference_loss": reference_loss,
            "quality_diversity_loss": diversity_loss,
            "reward_mean": float(rewards.mean()), "reward_std": float(rewards.std()),
            "zero_std_group_fraction": float(1 - active.mean()),
            "exploration_epsilon": epsilon,
            "advantage_mode": advantage_mode,
            "nft_probability_mean": float(probability.mean()) if active.any() else float("nan"),
            "nft_probability_below_half": float(np.mean(probability < .5)) if active.any() else float("nan"),
            "nft_net_growth_weight": getattr(args, "nft_net_growth_weight", 0.),
            **bc_metrics,
            "validation_incremental_utility": validation_score - baseline_score,
            **validation, **diversity,
            "episode_start": episode_start, "episode_days": episode_count,
            "episode_starts": " ".join(str(value) for value in starts),
            "episodes_per_iteration": episodes,
            "eligible_states": int(eligible_total),
            "selected_count": int(len(indices)),
            "selected_states": " ".join(str(int(value)) for value in indices),
            "optimizer_step": int(bool(active.any())),
            "trust_first_weight_l1": trust_drift,
            "trust_rejected": int(trust_rejected),
            "nft_effective_lr": optimizer.param_groups[0]["lr"],
        })
        if recent_fixed:
            best_iteration = iteration
            best_state = copy.deepcopy(current.state_dict())
        save_snapshot(current, iteration, "latest")
        if best_iteration == iteration:
            save_snapshot(current, iteration, "selected")
        print(f"nft {iteration}/{args.nft_iterations} reward={rewards.mean():.6g} val={validation_score}", flush=True)
    current.load_state_dict(best_state)
    return current.eval(), history, best_iteration


def main() -> None:
    args = build_parser().parse_args()
    if args.gate_mode == "none":
        args.exploration_start = args.exploration_end = 0.0
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data)); raw_all = frame[checkpoint["cols"]].to_numpy(np.float32)
    total = args.training_days + args.validation_days
    start = int(checkpoint["val_end"]) - total
    paths, holdings, priors, targets = load_training_bundle(
        args.scenario_cache, args.teacher_cache, frame, checkpoint, start, total,
        args.proposal_scenarios + args.scoring_scenarios)
    if args.condition_source == "momentum60":
        paths = build_momentum_paths(
            raw_all, start=int(checkpoint["val_end"]) - total, count=total,
            scenarios=paths.shape[1], horizon=paths.shape[2],
            lookback=args.momentum_lookback, seed=args.seed,
        )
    if paths.shape[1] < args.proposal_scenarios + args.scoring_scenarios:
        raise ValueError("scenario cache is too small for independent proposal/scoring panels")
    realized = raw_all[start : start + total]
    feedback = feedback_sequence(paths, realized)
    if args.direct_risk_features:
        if args.residual_architecture != "direct_v3":
            raise ValueError("direct-risk-features requires direct_v3")
        feedback = risk_feedback(feedback, raw_all, np.arange(start, start + total))
    direct = args.residual_architecture == "direct_v3"
    if direct:
        priors = np.repeat(holdings[:, None, :], paths.shape[-2], axis=1)
    base, residual_targets, masks = align_training_plans(priors, targets)
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "train_start": start, "train_end": start + args.training_days,
              "validation_end": start + total,
              "train_dates": [frame.date.iloc[start].date().isoformat(),
                              frame.date.iloc[start + args.training_days - 1].date().isoformat()],
              "validation_dates": [frame.date.iloc[start + args.training_days].date().isoformat(),
                                   frame.date.iloc[start + total - 1].date().isoformat()],
              "protocol_version": "aligned_v3", "validation_mode": "continuous_deployment",
              "nft_state_sampling": "plan_birth" if args.latent_mode == "plan" else "all_days",
              "validation_initial_holdings": "equal", "nft_episode_initial_holdings": "equal"}
    with np.load(args.teacher_cache, allow_pickle=False) as teacher_file:
        if "teacher_method" in teacher_file:
            config["teacher_method"] = str(teacher_file["teacher_method"])
            for key in ("ewma_decay", "ewma_turnover_limit", "ewma_momentum_weight", "ewma_momentum_days"):
                config[key] = teacher_file[key].item()
    output.with_name(f"{output.stem}_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"training={config['train_dates']} validation={config['validation_dates']}", flush=True)

    residual_class = (DirectAssetTokenFlow if direct else ResidualTrajectoryFlow
                      if args.residual_architecture == "baseline" else AssetTokenResidualFlow)
    architecture_options = {"variant": args.residual_architecture} if args.residual_architecture in {"v3", "v4"} else {}
    if direct:
        architecture_options["risk_features"] = args.direct_risk_features
    residual = residual_class(
        assets=paths.shape[-1], horizon=paths.shape[-2], hidden=args.policy_hidden,
        embedding_dim=args.condition_embedding_dim, **architecture_options,
    ).to(device)
    if args.initialize_controller:
        saved = torch.load(args.initialize_controller, map_location="cpu", weights_only=False)
        previous = saved["config"]
        for key in ("train_start", "train_end", "validation_end", "condition_source",
                    "transaction_cost_bps", "cvar_alpha", "risk_weight",
                    "proposal_scenarios", "scoring_scenarios"):
            expected = config.get(key, "market" if key == "condition_source" else None)
            if previous.get(key, "market" if key == "condition_source" else None) != expected:
                raise ValueError(f"initializer {key} differs from this experiment")
        if previous.get("residual_architecture", "baseline") != args.residual_architecture:
            raise ValueError("initializer residual architecture differs from this experiment")
        if bool(previous.get("direct_risk_features", False)) != args.direct_risk_features:
            raise ValueError("initializer risk feature architecture differs from this experiment")
        base_policy = None if direct else TrajectoryPolicyFlow(assets=residual.assets, horizon=residual.horizon,
            hidden=args.policy_hidden, embedding_dim=args.condition_embedding_dim).to(device)
        if base_policy is not None:
            base_policy.load_state_dict(saved["base_policy"]); base_policy.eval()
        residual.load_state_dict(saved["residual_bc"]); residual.eval()
        history = []
        eta = float(saved["eta"])
        config["initializer_protocol"] = previous.get("protocol_version", "legacy")
    else:
        base_policy = None if direct else fit_policy(
            paths[:, :args.proposal_scenarios], holdings, priors, targets,
            args.training_days, args, args.seed, device)
        history = fit_residual(
            residual, paths[:, : args.proposal_scenarios], holdings, base, feedback,
            masks, residual_targets, args.training_days, args, device,
        )
        # One continuous training-only BC deployment calibrates the frozen tail threshold.
        calibration = continuous_validation(residual, base_policy,
            paths[:args.training_days], realized[:args.training_days], feedback[:args.training_days],
            0, 0.0, args, device, return_logs=True)
        # Bootstrap the BC gate once at eta=0, then freeze the training-only
        # executed five-day loss threshold for NFT and evaluation.
        losses = -np.lib.stride_tricks.sliding_window_view(calibration["log_returns"], 5).sum(-1)
        eta = float(np.quantile(losses, 1 - args.cvar_alpha))
        config["eta_calibration"] = "continuous_training_BC_gate_eta_zero"
    args._run_config = config
    output.with_name(f"{output.stem}_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    nft, nft_history, selected_iteration = train_nft(
        residual, base_policy, paths, holdings, base, masks, feedback, realized,
        args.training_days, eta, args, device,
    )
    history.extend(nft_history)
    if args.recent_nft_iterations:
        if args.recent_nft_iterations < 0 or args.recent_nft_lr <= 0:
            raise ValueError("recent NFT iterations and learning rate must be positive")
        if args.validation_days < 252:
            raise ValueError("recent NFT needs 252 realized validation-year dates")
        long_state = {
            "base_policy": base_policy.state_dict() if base_policy is not None else None,
            "residual_bc": residual.state_dict(), "residual_nft": nft.state_dict(),
            "assets": residual.assets, "horizon": residual.horizon,
            "hidden": args.policy_hidden, "embedding_dim": args.condition_embedding_dim,
            "eta": eta, "selected_nft_iteration": selected_iteration,
            "config": {**config, "stage": "long_nft"},
        }
        long_output = output.with_name(f"{output.stem}_long.pt")
        torch.save(long_state, long_output)
        print(f"saved_long={long_output} selected_long_nft_iteration={selected_iteration}", flush=True)
        adapted = copy.deepcopy(nft)
        recent_start = len(paths) - 252
        if args.recent_finetune_days:
            history.extend(finetune_recent_bc(
                adapted, paths[recent_start:, :args.proposal_scenarios],
                holdings[recent_start:], base[recent_start:], feedback[recent_start:],
                masks[recent_start:], residual_targets[recent_start:],
                252, args, device))
        recent_args = copy.copy(args)
        recent_args.nft_iterations = args.recent_nft_iterations
        recent_args.nft_lr = args.recent_nft_lr
        recent_args.reference_velocity_weight = args.recent_nft_reference_weight
        recent_args.nft_episodes_per_iteration = 1
        recent_args.nft_episode_days = 252
        recent_args.nft_rollout_dates = 192
        recent_args.nft_conservative_weight = 0.
        recent_args.ood_bc_augmentation = False
        recent_args.seed = args.seed + 100000
        recent_args.out = str(output.with_name(f"{output.stem}_recent.pt"))
        recent_args._run_config = {**config, "stage": "recent_fixed_nft",
                                   "recent_start_date": str(frame.date.iloc[start + recent_start].date())}
        nft, recent_history, recent_iteration = train_nft(
            adapted, base_policy, paths[recent_start:], holdings[recent_start:],
            base[recent_start:], masks[recent_start:], feedback[recent_start:],
            realized[recent_start:], 252, eta, recent_args, device, recent_fixed=True)
        history.extend({**row, "stage": "recent_nft"} for row in recent_history)
        config["selected_long_nft_iteration"] = selected_iteration
        config["recent_nft_iteration"] = recent_iteration
        config["recent_selection"] = "fixed_steps_no_validation_selection"
        selected_iteration = recent_iteration
    pd.DataFrame(history).to_csv(output.with_name(f"{output.stem}_history.csv"), index=False)
    torch.save({
        "base_policy": base_policy.state_dict() if base_policy is not None else None, "residual_bc": residual.state_dict(),
        "residual_nft": nft.state_dict(), "assets": residual.assets,
        "horizon": residual.horizon, "hidden": args.policy_hidden,
        "embedding_dim": args.condition_embedding_dim, "eta": eta,
        "selected_nft_iteration": selected_iteration, "config": config,
    }, output)
    print(f"saved={output} eta={eta:.8f} selected_nft_iteration={selected_iteration}", flush=True)


if __name__ == "__main__":
    main()

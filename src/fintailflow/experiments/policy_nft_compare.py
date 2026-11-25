"""Policy-layer reinforcement with Diffusion Negative-aware FineTuning.

This experiment keeps MarketFlow frozen, pretrains a conditional rectified-flow
policy on scenario-optimizer weights, and then applies the forward-process
DiffusionNFT objective using black-box portfolio rewards.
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

from ..data import load_ff10
from ..models import DiffusionPolicyFlow, VectorField
from .policy_compare import (
    evaluate_policies,
    inverse_volatility_sequence,
    sample_scenario_panel,
    save_wealth_plot,
    scenario_policy_sequence,
)


def make_policy_conditions(
    risk_states: torch.Tensor,
    previous_weights: torch.Tensor,
) -> torch.Tensor:
    return torch.cat([risk_states.detach(), previous_weights.detach()], dim=-1)


def pretrain_policy_flow(
    policy: DiffusionPolicyFlow,
    conditions: torch.Tensor,
    target_weights: torch.Tensor,
    args: argparse.Namespace,
) -> list[dict[str, float]]:
    """Flow-match optimizer weights before reinforcement."""
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.pretrain_lr, weight_decay=1e-4
    )
    target_logits = policy.weights_to_logits(target_weights)
    history = []

    for epoch in range(1, args.pretrain_epochs + 1):
        order = torch.randperm(len(conditions), device=conditions.device)
        epoch_loss = 0.0
        count = 0
        for start in range(0, len(order), args.policy_batch_size):
            indices = order[start : start + args.policy_batch_size]
            clean = target_logits[indices]
            if args.target_logit_noise:
                clean = clean + args.target_logit_noise * torch.randn_like(clean)
                clean = clean - clean.mean(dim=-1, keepdim=True)
            noise = torch.randn_like(clean)
            time = torch.rand(len(clean), 1, device=clean.device)
            noised = (1 - time) * noise + time * clean
            velocity = clean - noise
            prediction = policy(noised, time, conditions[indices])
            loss = (prediction - velocity).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(indices)
            count += len(indices)
        history.append(
            {
                "stage": "pretrain",
                "iteration": epoch,
                "loss": epoch_loss / count,
            }
        )
    return history


def candidate_rewards(
    logits: torch.Tensor,
    previous_weights: torch.Tensor,
    realized_returns: torch.Tensor,
    scenario_paths: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return black-box rewards and DiffusionNFT optimality probabilities."""
    weights = torch.softmax(logits, dim=-1)
    turnover = 0.5 * torch.abs(weights - previous_weights[:, None]).sum(dim=-1)
    gross_return = (weights * realized_returns[:, None]).sum(dim=-1)
    scenario_returns = torch.einsum("bsha,bka->bksh", scenario_paths, weights)
    scenario_returns = scenario_returns.flatten(start_dim=2)
    tail_count = max(1, math.ceil(args.cvar_alpha * scenario_returns.shape[-1]))
    scenario_cvar = torch.topk(
        scenario_returns, tail_count, dim=-1, largest=False
    ).values.mean(dim=-1)
    raw_reward = (
        gross_return
        - args.transaction_cost_bps / 10_000 * turnover
        + args.reward_cvar_weight * scenario_cvar
        - args.reward_turnover_weight * turnover
    )
    advantage = raw_reward - raw_reward.mean(dim=1, keepdim=True)
    advantage = advantage / raw_reward.std(dim=1, keepdim=True).clamp_min(1e-6)
    clipped = advantage.clamp(-args.advantage_clip, args.advantage_clip)
    optimality = 0.5 + 0.5 * clipped / args.advantage_clip
    return raw_reward, optimality.clamp(0, 1)


def diffusion_nft_loss(
    policy: DiffusionPolicyFlow,
    old_policy: DiffusionPolicyFlow,
    reference_policy: DiffusionPolicyFlow,
    clean_logits: torch.Tensor,
    conditions: torch.Tensor,
    optimality: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Forward-process positive/negative DiffusionNFT objective."""
    noise = torch.randn_like(clean_logits)
    time = torch.rand(len(clean_logits), 1, device=clean_logits.device)
    noised = (1 - time) * noise + time * clean_logits
    target_velocity = clean_logits - noise

    with torch.no_grad():
        old_velocity = old_policy(noised, time, conditions)
        reference_velocity = reference_policy(noised, time, conditions)
    current_velocity = policy(noised, time, conditions)
    positive_velocity = (
        (1 - args.nft_beta) * old_velocity + args.nft_beta * current_velocity
    )
    negative_velocity = (
        (1 + args.nft_beta) * old_velocity - args.nft_beta * current_velocity
    )

    clean_scale = 1 - time
    positive_clean = noised + clean_scale * positive_velocity
    negative_clean = noised + clean_scale * negative_velocity
    with torch.no_grad():
        positive_scale = torch.abs(positive_clean - clean_logits).mean(dim=1).clamp_min(1e-5)
        negative_scale = torch.abs(negative_clean - clean_logits).mean(dim=1).clamp_min(1e-5)
    positive_loss = (positive_clean - clean_logits).square().mean(dim=1) / positive_scale
    negative_loss = (negative_clean - clean_logits).square().mean(dim=1) / negative_scale
    nft_loss = (
        optimality * positive_loss + (1 - optimality) * negative_loss
    ).mean() / args.nft_beta
    reference_loss = (current_velocity - reference_velocity).square().mean()
    total_loss = nft_loss + args.reference_velocity_weight * reference_loss
    return total_loss, {
        "nft_loss": float(nft_loss.detach()),
        "reference_loss": float(reference_loss.detach()),
    }


def sample_policy_sequence(
    policy: DiffusionPolicyFlow,
    risk_states: torch.Tensor,
    initial_weights: torch.Tensor,
    samples: int,
    steps: int,
    seed: int,
) -> torch.Tensor:
    """Execute a flow policy causally with its own previous allocation."""
    generator = torch.Generator(device=risk_states.device)
    generator.manual_seed(seed)
    previous = initial_weights
    sequence = []
    with torch.no_grad():
        for state in risk_states:
            condition = make_policy_conditions(state.unsqueeze(0), previous.unsqueeze(0))
            candidates = policy.sample_weights(
                condition,
                samples=samples,
                steps=steps,
                generator=generator,
            )
            previous = candidates.mean(dim=1).squeeze(0)
            sequence.append(previous)
    return torch.stack(sequence)


def validation_utility(
    weights: torch.Tensor,
    realized_returns: torch.Tensor,
    initial_weights: torch.Tensor,
    args: argparse.Namespace,
) -> float:
    previous = torch.cat([initial_weights.unsqueeze(0), weights[:-1]], dim=0)
    turnover = 0.5 * torch.abs(weights - previous).sum(dim=1)
    net_returns = (
        (weights * realized_returns).sum(dim=1)
        - args.transaction_cost_bps / 10_000 * turnover
    )
    tail_count = max(1, math.ceil(args.cvar_alpha * len(net_returns)))
    tail_mean = torch.topk(net_returns, tail_count, largest=False).values.mean()
    utility = (
        252 * net_returns.mean()
        + args.reward_cvar_weight * math.sqrt(252) * tail_mean
        - args.reward_turnover_weight * turnover.mean()
    )
    return float(utility)


def update_old_policy(
    old_policy: DiffusionPolicyFlow,
    policy: DiffusionPolicyFlow,
    decay: float,
) -> None:
    with torch.no_grad():
        for old_parameter, parameter in zip(
            old_policy.parameters(), policy.parameters(), strict=True
        ):
            old_parameter.mul_(decay).add_(parameter, alpha=1 - decay)


def train_diffusion_nft(
    pretrained_policy: DiffusionPolicyFlow,
    risk_states: torch.Tensor,
    previous_weights: torch.Tensor,
    realized_returns: torch.Tensor,
    scenario_paths: torch.Tensor,
    initial_weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[DiffusionPolicyFlow, list[dict[str, float]], int, float]:
    """Collect old-policy rollouts and optimize the DiffusionNFT loss online."""
    policy = copy.deepcopy(pretrained_policy)
    old_policy = copy.deepcopy(pretrained_policy).requires_grad_(False)
    reference_policy = copy.deepcopy(pretrained_policy).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.nft_lr, weight_decay=1e-4
    )
    train_end = len(risk_states) - args.reward_validation_days
    rng = np.random.default_rng(args.seed)
    history = []

    validation_states = risk_states[train_end:]
    validation_returns = realized_returns[train_end:]
    validation_initial_weights = previous_weights[train_end]
    best_policy = copy.deepcopy(policy.state_dict())
    best_iteration = 0
    best_utility = validation_utility(
        sample_policy_sequence(
            policy,
            validation_states,
            validation_initial_weights,
            args.evaluation_policy_samples,
            args.policy_flow_steps,
            args.seed + 10_000,
        ),
        validation_returns,
        validation_initial_weights,
        args,
    )
    stale_evaluations = 0

    for iteration in range(1, args.nft_iterations + 1):
        rollout_count = min(args.rollout_dates, train_end)
        selected_np = rng.choice(train_end, size=rollout_count, replace=False)
        selected = torch.as_tensor(
            selected_np, dtype=torch.long, device=risk_states.device
        )
        conditions = make_policy_conditions(
            risk_states[selected], previous_weights[selected]
        )
        with torch.no_grad():
            clean_logits = old_policy.sample_logits(
                conditions,
                samples=args.candidates_per_date,
                steps=args.policy_flow_steps,
            )
            raw_reward, optimality = candidate_rewards(
                clean_logits,
                previous_weights[selected],
                realized_returns[selected],
                scenario_paths[selected],
                args,
            )

        flat_logits = clean_logits.flatten(0, 1)
        flat_conditions = conditions.repeat_interleave(
            args.candidates_per_date, dim=0
        )
        flat_optimality = optimality.flatten()
        losses = []
        nft_losses = []
        reference_losses = []
        for _ in range(args.nft_inner_epochs):
            order = torch.randperm(len(flat_logits), device=flat_logits.device)
            for start in range(0, len(order), args.policy_batch_size):
                indices = order[start : start + args.policy_batch_size]
                loss, terms = diffusion_nft_loss(
                    policy,
                    old_policy,
                    reference_policy,
                    flat_logits[indices],
                    flat_conditions[indices],
                    flat_optimality[indices],
                    args,
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
                nft_losses.append(terms["nft_loss"])
                reference_losses.append(terms["reference_loss"])

        decay = min(
            iteration * args.old_policy_decay_rate,
            args.old_policy_max_decay,
        )
        update_old_policy(old_policy, policy, decay)
        row = {
            "stage": "nft",
            "iteration": iteration,
            "loss": float(np.mean(losses)),
            "nft_loss": float(np.mean(nft_losses)),
            "reference_loss": float(np.mean(reference_losses)),
            "rollout_reward": float(raw_reward.mean()),
            "rollout_reward_std": float(raw_reward.std()),
            "old_policy_decay": decay,
            "validation_utility": np.nan,
        }

        if iteration % args.validation_frequency == 0:
            validation_weights = sample_policy_sequence(
                policy,
                validation_states,
                validation_initial_weights,
                args.evaluation_policy_samples,
                args.policy_flow_steps,
                args.seed + 10_000,
            )
            score = validation_utility(
                validation_weights,
                validation_returns,
                validation_initial_weights,
                args,
            )
            row["validation_utility"] = score
            if score > best_utility + 1e-7:
                best_utility = score
                best_iteration = iteration
                best_policy = copy.deepcopy(policy.state_dict())
                stale_evaluations = 0
            else:
                stale_evaluations += 1
        history.append(row)
        if stale_evaluations >= args.validation_patience:
            break

    policy.load_state_dict(best_policy)
    return policy, history, best_iteration, best_utility


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--policy-train-days", type=int, default=500)
    parser.add_argument("--reward-validation-days", type=int, default=100)
    parser.add_argument("--test-days", type=int, default=100)
    parser.add_argument("--test-offset", type=int, default=300)
    parser.add_argument("--train-scenarios", type=int, default=128)
    parser.add_argument("--test-scenarios", type=int, default=500)
    parser.add_argument("--market-flow-steps", type=int, default=40)
    parser.add_argument("--date-batch-size", type=int, default=8)
    parser.add_argument("--policy-hidden", type=int, default=128)
    parser.add_argument("--policy-flow-steps", type=int, default=20)
    parser.add_argument("--policy-batch-size", type=int, default=256)
    parser.add_argument("--pretrain-epochs", type=int, default=300)
    parser.add_argument("--pretrain-lr", type=float, default=3e-4)
    parser.add_argument("--target-logit-noise", type=float, default=0.05)
    parser.add_argument("--nft-iterations", type=int, default=80)
    parser.add_argument("--nft-inner-epochs", type=int, default=1)
    parser.add_argument("--nft-lr", type=float, default=1e-4)
    parser.add_argument("--nft-beta", type=float, default=0.1)
    parser.add_argument("--reference-velocity-weight", type=float, default=1e-4)
    parser.add_argument("--old-policy-decay-rate", type=float, default=0.01)
    parser.add_argument("--old-policy-max-decay", type=float, default=0.5)
    parser.add_argument("--rollout-dates", type=int, default=64)
    parser.add_argument("--candidates-per-date", type=int, default=16)
    parser.add_argument("--evaluation-policy-samples", type=int, default=128)
    parser.add_argument("--validation-frequency", type=int, default=5)
    parser.add_argument("--validation-patience", type=int, default=8)
    parser.add_argument("--advantage-clip", type=float, default=5.0)
    parser.add_argument("--reward-cvar-weight", type=float, default=0.10)
    parser.add_argument("--reward-turnover-weight", type=float, default=0.001)
    parser.add_argument("--cvar-alpha", type=float, default=0.05)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--optimizer-steps", type=int, default=80)
    parser.add_argument("--optimizer-lr", type=float, default=0.08)
    parser.add_argument("--scenario-cvar-weight", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", default="artifacts/policy_nft_clean_comparison.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0 < args.reward_validation_days < args.policy_train_days:
        raise ValueError("reward validation must be inside the policy training range")
    if args.nft_beta <= 0:
        raise ValueError("--nft-beta must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device_name = args.device
    device = torch.device(device_name)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data))
    raw = frame[checkpoint["cols"]].to_numpy(np.float32)
    assets = raw.shape[1]
    window = int(checkpoint["L"])
    horizon = int(checkpoint.get("horizon", 1))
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

    validation_end = int(checkpoint["val_end"])
    train_start = max(
        int(checkpoint["train_end"]),
        validation_end - args.policy_train_days,
    )
    train_indices = np.arange(train_start, validation_end)
    test_start = validation_end + args.test_offset
    test_indices = np.arange(test_start, min(len(raw), test_start + args.test_days))
    print(
        f"device={device} policy_train_dates={len(train_indices)} "
        f"fresh_test_dates={len(test_indices)}"
    )

    train_states_np, train_paths_np = sample_scenario_panel(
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
    test_states_np, test_paths_np = sample_scenario_panel(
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

    equal_weight_np = np.full(assets, 1 / assets, dtype=np.float32)
    print("optimizing supervised scenario-policy targets")
    target_weights_np = scenario_policy_sequence(
        train_paths_np, equal_weight_np, args, device
    )
    previous_targets_np = np.vstack([equal_weight_np, target_weights_np[:-1]])
    train_states = torch.from_numpy(train_states_np).float().to(device)
    train_paths = torch.from_numpy(train_paths_np).float().to(device)
    target_weights = torch.from_numpy(target_weights_np).float().to(device)
    previous_targets = torch.from_numpy(previous_targets_np).float().to(device)
    train_returns = torch.from_numpy(raw[train_indices]).float().to(device)
    initial_weights = torch.from_numpy(equal_weight_np).to(device)
    conditions = make_policy_conditions(train_states, previous_targets)
    reward_train_end = len(train_states) - args.reward_validation_days

    pretrained_policy = DiffusionPolicyFlow(
        assets=assets, hidden=args.policy_hidden
    ).to(device)
    pretrain_history = pretrain_policy_flow(
        pretrained_policy,
        conditions[:reward_train_end],
        target_weights[:reward_train_end],
        args,
    )
    nft_policy, nft_history, selected_nft_iteration, selected_validation_utility = train_diffusion_nft(
        pretrained_policy,
        train_states,
        previous_targets,
        train_returns,
        train_paths,
        initial_weights,
        args,
    )

    test_states = torch.from_numpy(test_states_np).float().to(device)
    pretrained_weights = sample_policy_sequence(
        pretrained_policy,
        test_states,
        initial_weights,
        args.evaluation_policy_samples,
        args.policy_flow_steps,
        args.seed + 20_000,
    ).cpu().numpy()
    nft_weights = sample_policy_sequence(
        nft_policy,
        test_states,
        initial_weights,
        args.evaluation_policy_samples,
        args.policy_flow_steps,
        args.seed + 20_000,
    ).cpu().numpy()
    scenario_weights = scenario_policy_sequence(
        test_paths_np, equal_weight_np, args, device
    )
    policies = {
        "Equal Weight": np.repeat(equal_weight_np[None], len(test_indices), axis=0),
        "Inverse Volatility": inverse_volatility_sequence(test_paths_np),
        "Scenario Optimizer": scenario_weights,
        "Diffusion Policy without Reward": pretrained_weights,
        "DiffusionNFT Policy": nft_weights,
    }

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    daily, summary = evaluate_policies(
        frame.date.iloc[test_indices],
        raw[test_indices],
        policies,
        equal_weight_np,
        transaction_cost=args.transaction_cost_bps / 10_000,
        alpha=args.cvar_alpha,
    )
    daily.to_csv(output, index=False)
    summary.to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    pd.DataFrame(pretrain_history + nft_history).to_csv(
        output.with_name(f"{output.stem}_training_history.csv"), index=False
    )
    save_wealth_plot(daily, output.with_name(f"{output.stem}_wealth.png"))
    torch.save(
        {
            "pretrained_policy": pretrained_policy.state_dict(),
            "nft_policy": nft_policy.state_dict(),
            "assets": assets,
            "hidden": args.policy_hidden,
            "market_checkpoint": args.checkpoint,
            "policy_train_start": int(train_indices[0]),
            "policy_train_end": int(train_indices[-1]) + 1,
            "test_start": int(test_indices[0]),
            "test_end": int(test_indices[-1]) + 1,
            "seed": args.seed,
            "selected_nft_iteration": selected_nft_iteration,
            "selected_validation_utility": selected_validation_utility,
        },
        output.with_name(f"{output.stem}_models.pt"),
    )
    config_output = {
        **vars(args),
        "selected_nft_iteration": selected_nft_iteration,
        "selected_validation_utility": selected_validation_utility,
    }
    output.with_name(f"{output.stem}_config.json").write_text(
        json.dumps(config_output, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

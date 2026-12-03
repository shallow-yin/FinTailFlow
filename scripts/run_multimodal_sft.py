"""Conditional SFT on an existing multi-modal BC checkpoint.

Phase 1 (multimodal FM pretraining) is already done.  This script keeps that
checkpoint and continues the *same* flow-matching loss, changing only the
distribution of training endpoints:

    for each training state s:
        generate K plans from the current flow;
        roll each plan through the same 20-day closed-loop environment;
        A_k(s) = R_k(s) - mean_j R_j(s);
        q_k(s) = softmax(A_k(s) / T);
        sample k ~ q(s) and regress the flow toward W_k.

A fraction of states uses a plan drawn from the frozen pre-SFT multimodal BC
as a mixing term, so SFT does not collapse onto a few high-reward modes.

Realised returns are used only for training labels inside the training split.
They are never an inference input, and the test split is never used to train
or select a checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_counterfactual_nft as cf
import run_conditional_rolling_strict as legacy
import run_cpre_continue as cpre
import run_cpre_multimodal as runner
from fintailflow.experiments.asset_subset_teacher import sample_teacher_indices
from fintailflow.experiments.bc_constraints import causal_ewma_covariances
from fintailflow.experiments.closed_loop_residual_nft import candidate_rewards

HORIZON, ASSETS = legacy.HORIZON, legacy.ASSETS
BRANCH_DAYS = 20


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", default="artifacts/multimodal_teacher_v2")
    parser.add_argument("--initial-checkpoint", default=None,
                        help="Multi-modal BC checkpoint; defaults to <run>/fold/selected.pt.")
    parser.add_argument("--out", default=None,
                        help="Output directory; defaults to <run>/fold/sft.")
    parser.add_argument("--iterations", type=int, default=3,
                        help="Outer rounds: refresh states/rewards, then train.")
    parser.add_argument("--epochs", type=int, default=10,
                        help="FM epochs per outer round.")
    parser.add_argument("--states", type=int, default=32)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="q temperature in reward units. 0 uses each state's "
                             "reward standard deviation.")
    parser.add_argument("--mix", type=float, default=0.2,
                        help="Fraction of states using a frozen pre-SFT BC plan as "
                             "the FM endpoint.")
    parser.add_argument("--trainable", choices=["all", "rolling"], default="all")
    parser.add_argument("--validation-k", type=int, default=32)
    parser.add_argument("--validation-executions", default="mean,random")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser


def _select_states(records: list[dict], settings, limit: int) -> list[dict]:
    birth = [row for row in records
             if int(row["mask"].sum()) == HORIZON and row["action"] == "REVISE"
             and row["index"] - settings.train_start + BRANCH_DAYS <= len(records)]
    if not birth:
        raise ValueError("no plan-birth training states for SFT")
    count = min(max(1, limit), len(birth))
    indices = (np.linspace(0, len(birth) - 1, count).astype(int)
               if count > 1 else np.asarray([0]))
    return [birth[int(index)] for index in indices]


def _tensors(selected: list[dict], device: torch.device) -> tuple[list[torch.Tensor], np.ndarray]:
    local = np.asarray([int(row["index"]) for row in selected])
    tensors = [
        torch.as_tensor(np.stack([row["panel"] for row in selected]),
                        dtype=torch.float32, device=device),
        torch.as_tensor(np.stack([row["holdings"] for row in selected]),
                        dtype=torch.float32, device=device),
        torch.as_tensor(np.stack([row["base"] for row in selected]),
                        dtype=torch.float32, device=device),
        torch.as_tensor(np.stack([row["feedback"] for row in selected]),
                        dtype=torch.float32, device=device),
        torch.as_tensor(np.stack([row["mask"] for row in selected]),
                        dtype=torch.float32, device=device),
        torch.as_tensor(np.stack([row["delta"] for row in selected]),
                        dtype=torch.float32, device=device),
        torch.zeros(len(selected), dtype=torch.long, device=device),
    ]
    return tensors, local


def _reward_arrays(selected: list[dict], settings, paths) -> tuple[np.ndarray, ...]:
    local = np.asarray([int(row["index"]) - settings.train_start for row in selected])
    mask_full = np.zeros((len(paths), HORIZON), np.float32)
    holdings = np.zeros((len(paths), ASSETS), np.float32)
    base = np.zeros((len(paths), HORIZON, ASSETS), np.float32)
    mask_full[local] = np.stack([row["mask"] for row in selected])
    holdings[local] = np.stack([row["holdings"] for row in selected])
    base[local] = np.stack([row["base"] for row in selected])
    return local, holdings, base, mask_full


def _candidates(flow, tensors, settings, count: int, device, generator):
    panel, holding, base, feedback, mask, delta, mode = tensors
    n = len(panel)
    with torch.no_grad():
        condition = flow.condition_with_rolling(
            panel, holding, base, feedback, mask, base, mask,
            mask.sum(-1, keepdim=True), delta, mode)
        noise = torch.randn(n, count, HORIZON, ASSETS, generator=generator,
                            device=device, dtype=torch.float32)
        clean = flow.sample_residuals(
            condition, mask, samples=count, steps=settings.flow_steps,
            initial_noise=noise)
        expanded_base = base[:, None].expand(-1, count, -1, -1).reshape(
            -1, HORIZON, ASSETS)
        expanded_mask = mask[:, None].expand(-1, count, -1).reshape(-1, HORIZON)
        plans = flow.apply(expanded_base, clean.reshape(-1, HORIZON, ASSETS),
                           expanded_mask).reshape(n, count, HORIZON, ASSETS)
    return condition, noise, plans


def _reference_plan(reference, condition, tensors, settings, device, generator):
    _panel, _holding, base, _feedback, mask, _delta, _mode = tensors
    n = len(base)
    with torch.no_grad():
        noise = torch.randn(n, 1, HORIZON, ASSETS, generator=generator,
                            device=device, dtype=torch.float32)
        clean = reference.sample_residuals(
            condition, mask, samples=1, steps=settings.flow_steps,
            initial_noise=noise)
        expanded_base = base[:, None].expand(-1, 1, -1, -1).reshape(
            -1, HORIZON, ASSETS)
        expanded_mask = mask[:, None].expand(-1, 1, -1).reshape(-1, HORIZON)
        return reference.apply(expanded_base, clean.reshape(-1, HORIZON, ASSETS),
                               expanded_mask).reshape(n, 1, HORIZON, ASSETS)


def _weights(rewards: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    advantages = rewards - rewards.mean(axis=1, keepdims=True)
    if temperature > 0:
        scale = np.full((len(rewards), 1), float(temperature))
    else:
        scale = np.maximum(rewards.std(axis=1, ddof=0, keepdims=True), 1e-6)
    logits = advantages / scale
    logits = np.clip(logits, -50.0, 0.0)
    weights = np.exp(logits)
    weights = weights / weights.sum(axis=1, keepdims=True)
    return advantages, weights


def _validation(flow, ctx, options, settings, device) -> dict:
    covariances = causal_ewma_covariances(ctx["raw"])
    eval_settings = copy.copy(settings)
    eval_settings.execution_path_source = "scoring"
    result = {}
    for execution in [item.strip() for item in options.validation_executions.split(",")
                      if item.strip()]:
        rows = runner.evaluate_policy(
            flow, ctx["gate"], ctx["val"], ctx["raw"], covariances, eval_settings,
            device, settings.val_start, settings.val_days,
            options.validation_k, execution, settings.seed)
        metrics = cf.performance(rows, ctx["val"], eval_settings)
        result[execution] = metrics
        result[f"{execution}_objective"] = float(metrics["validation_objective"])
    return result


def main() -> None:
    options = build_parser().parse_args()
    if options.smoke:
        options.iterations = 1
        options.epochs = 2
        options.states = 2
        options.candidates = 4
        options.validation_k = 4
    ctx = runner.load_setup(SimpleNamespace(
        fold=options.fold, device=options.device, out_root=options.run_root, seed=None))
    settings, device = ctx["settings"], ctx["device"]
    settings.seed = int(options.seed if options.seed is not None else settings.seed)
    settings.branch_days = BRANCH_DAYS
    out = (Path(options.out) if options.out else ctx["out"] / "sft")
    out.mkdir(parents=True, exist_ok=True)
    initial_path = (Path(options.initial_checkpoint) if options.initial_checkpoint
                    else ctx["out"] / "selected.pt")
    if not initial_path.exists():
        raise FileNotFoundError(f"initial multi-modal BC checkpoint not found: {initial_path}")
    flow = runner._load_flow_from(ctx["B"], initial_path, device)
    reference = copy.deepcopy(flow).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    trainable = runner._configure_trainable(flow, options.trainable)
    optimizer = torch.optim.AdamW(trainable, lr=options.learning_rate,
                                  weight_decay=1e-4)
    reward_args = legacy.reward_args(settings, device)
    reward_args.branch_days = BRANCH_DAYS
    generator = torch.Generator(device=device).manual_seed(settings.seed + 810_000)
    reference_generator = torch.Generator(device=device).manual_seed(
        settings.seed + 820_000)
    rng = np.random.default_rng(settings.seed + 830_000)
    history, reward_rows = [], []
    best_objective = -float("inf")
    torch.save(dict(flow=flow.state_dict(), iteration=0,
                    initial_checkpoint=str(initial_path)), out / "r0.pt")

    for iteration in range(1, options.iterations + 1):
        records = runner.collect_policy_states(flow, ctx)
        selected = _select_states(records, settings, options.states)
        tensors, _ = _tensors(selected, device)
        local, reward_holdings, reward_base, reward_mask = _reward_arrays(
            selected, settings, ctx["train"][0])
        condition, noise, plans = _candidates(
            flow, tensors, settings, options.candidates, device, generator)
        rewards = candidate_rewards(
            plans.detach().cpu().numpy(), local, flow, None, ctx["train"][0],
            reward_holdings, reward_base, reward_mask, ctx["train"][1],
            ctx["train"][2], 0.0, reward_args, device,
            candidate_noises=noise.cpu().numpy())
        advantages, weights = _weights(rewards, options.temperature)
        entropy = float((-(weights * np.log(np.maximum(weights, 1e-12))).sum(1)).mean())
        print("SFT_ROUND", json.dumps(dict(
            iteration=iteration, states=len(selected), candidates=options.candidates,
            reward_mean=float(rewards.mean()), reward_std=float(rewards.std()),
            advantage_min=float(advantages.min()), advantage_max=float(advantages.max()),
            q_entropy=entropy, positive_fraction=float((rewards > 0).mean()))), flush=True)
        for row, plan_rewards in enumerate(rewards):
            reward_rows.append(dict(
                iteration=iteration,
                date=str(legacy.raw_date(int(selected[row]["index"]))),
                index=int(selected[row]["index"]),
                reward_mean=float(plan_rewards.mean()),
                reward_std=float(plan_rewards.std()),
                advantage_min=float(advantages[row].min()),
                advantage_max=float(advantages[row].max()),
                q_entropy=float(-(weights[row] * np.log(np.maximum(
                    weights[row], 1e-12))).sum()),
                positive_fraction=float((plan_rewards > 0).mean()),
            ))

        for epoch in range(1, options.epochs + 1):
            flow.train()
            chosen = sample_teacher_indices(weights, rng)
            targets = plans[
                torch.arange(len(selected), device=device),
                torch.as_tensor(chosen, device=device)].clone()
            mix_mask = rng.random(len(selected)) < options.mix
            if mix_mask.any():
                reference_plans = _reference_plan(
                    reference, condition, tensors, settings, device,
                    reference_generator)
                mix_index = torch.as_tensor(np.where(mix_mask)[0], device=device)
                targets[mix_index] = reference_plans[mix_index, 0]
            order = torch.randperm(len(selected), generator=generator, device=device)
            total = 0.0
            for start in range(0, len(order), options.batch_size):
                batch = order[start:start + options.batch_size]
                loss = runner.flow_matching_loss(
                    flow, *(value[batch] for value in tensors), targets[batch])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            entry = dict(iteration=iteration, epoch=epoch,
                         fm_loss=total / len(selected),
                         mix_fraction=float(mix_mask.mean()),
                         reward_mean=float(rewards.mean()),
                         reward_std=float(rewards.std()),
                         reward_positive_fraction=float((rewards > 0).mean()),
                         q_entropy=entropy)
            history.append(entry)
            print(entry, flush=True)

        torch.save(dict(flow=flow.state_dict(), iteration=iteration,
                        initial_checkpoint=str(initial_path),
                        reward_mean=float(rewards.mean()),
                        reward_std=float(rewards.std()),
                        q_entropy=entropy), out / f"r{iteration}.pt")
        torch.save(dict(flow=flow.state_dict(), iteration=iteration,
                        initial_checkpoint=str(initial_path)), out / "latest.pt")
        validation = _validation(flow, ctx, options, settings, device)
        for execution in [item.strip() for item in options.validation_executions.split(",")
                          if item.strip()]:
            objective = validation[f"{execution}_objective"]
            if objective > best_objective:
                best_objective = objective
                torch.save(dict(flow=flow.state_dict(), iteration=iteration,
                                validation_execution=execution,
                                validation=validation[execution],
                                initial_checkpoint=str(initial_path)),
                           out / "selected.pt")
        history[-1].update({
            f"val_{execution}_{key}": value
            for execution in [item.strip() for item in
                              options.validation_executions.split(",")
                              if item.strip()]
            for key, value in validation[execution].items()
            if isinstance(value, (int, float))
        })
        history[-1]["validation_objective_best"] = best_objective
        print("SFT_VALIDATION", json.dumps(validation), flush=True)

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    pd.DataFrame(reward_rows).to_csv(out / "reward_audit.csv", index=False)
    (out / "config.json").write_text(json.dumps(vars(options), indent=2) + "\n")
    if not (out / "selected.pt").exists():
        torch.save(dict(flow=flow.state_dict(), iteration=options.iterations,
                        initial_checkpoint=str(initial_path)), out / "selected.pt")
    print("SFT_DONE", json.dumps(dict(initial=str(initial_path),
                                      output=str(out),
                                      best_validation_objective=best_objective)),
          flush=True)


if __name__ == "__main__":
    main()

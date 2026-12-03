"""Fine-tune Direct BC on states reached by its own executed portfolio."""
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
from .closed_loop import PlanState
from .closed_loop_evaluate import load_models
from .closed_loop_residual_nft import feedback_sequence, model_candidate
from .ewma_teacher import ewma_target, risk_budget_target, risk_budget_moments
from .risk_state import risk_feedback
from .scenario_alignment import load_panel
from .trajectory import execute_first_target


def teacher_variance_history(raw: np.ndarray, decay: float) -> np.ndarray:
    variance = np.maximum(np.var(raw[:60], axis=0), 1e-8)
    result = np.empty_like(raw)
    for index, daily in enumerate(raw):
        result[index] = variance
        variance = decay * variance + (1 - decay) * daily ** 2
    return result


def collect(model, paths, realized, feedback, raw, absolute_start, variances, moments,
            config, args, device):
    held = np.full(model.assets, 1 / model.assets, dtype=np.float32)
    state = None
    holdings, bases, masks, targets, logs, teacher_l1 = [], [], [], [], [], []
    for day in range(len(paths)):
        index = absolute_start + day
        if state is None or state.expired:
            state = PlanState(np.repeat(held[None], model.horizon, axis=0))
        aligned, mask = state.aligned()
        candidate = model_candidate(model, paths[day, :args.proposal_scenarios], held,
                                    state, feedback[day], args.seed + index, args, device)
        if config.get("teacher_method") == "ewma_risk_budget_net_excess_return":
            teacher = risk_budget_target(
                raw[:index], held, decay=float(config["ewma_decay"]),
                risk_budget=float(config["risk_budget"]),
                max_weight=float(config["max_weight"]), bil_cap=float(config["bil_cap"]),
                bil_index=int(config["bil_index"]),
                cost=args.transaction_cost_bps / 10_000,
                moments=(moments[0][index], moments[1][index]))
        else:
            teacher = ewma_target(raw[:index], held, decay=float(config["ewma_decay"]),
                                  turnover_limit=float(config["ewma_turnover_limit"]),
                                  momentum_weight=float(config["ewma_momentum_weight"]),
                                  momentum_days=int(config["ewma_momentum_days"]),
                                  variance=variances[index])
        holdings.append(held.copy()); bases.append(aligned); masks.append(mask)
        targets.append(np.repeat(teacher[None], model.horizon, axis=0))
        teacher_l1.append(float(np.abs(candidate[0] - teacher).sum()))
        _, _, net, held = execute_first_target(
            held, candidate[0], realized[day], args.transaction_cost_bps / 10000)
        logs.append(np.log1p(net))
        state.revise(candidate); state.consume()
    return (np.asarray(holdings, np.float32), np.asarray(bases, np.float32),
            np.asarray(masks, np.float32), np.asarray(targets, np.float32),
            np.asarray(logs), float(np.mean(teacher_l1)))


def bc_loss(model, scenarios, held, base, feedback, mask, target,
            weight_coef: float, turnover_coef: float):
    clean = model.target_residual(base, target, mask)
    noise = torch.randn_like(clean)
    noise = (noise - noise.mean(dim=-1, keepdim=True)) * mask[:, :, None]
    time = torch.rand(len(clean), 1, device=clean.device)
    noised = (1 - time[:, :, None]) * noise + time[:, :, None] * clean
    velocity = model(noised, time, model.condition(scenarios, held, base, feedback, mask), mask)
    fm = ((velocity - (clean - noise)).square() * mask[:, :, None]).sum() / (mask.sum().clamp_min(1) * model.assets)
    estimated = torch.softmax(noised + (1 - time[:, :, None]) * velocity, dim=-1)
    valid = mask[:, :, None]
    weight = ((estimated - target).abs() * valid).sum() / (mask.sum().clamp_min(1) * model.assets)
    turnover = .5 * (estimated[:, 0] - held).abs().sum(-1)
    teacher_turnover = .5 * (target[:, 0] - held).abs().sum(-1)
    excess = torch.relu(turnover - teacher_turnover).mean()
    return fm + weight_coef * weight + turnover_coef * excess, (float(fm.detach()), float(weight.detach()), float(excess.detach()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--market-checkpoint", required=True)
    p.add_argument("--scenario-cache", required=True); p.add_argument("--controller", required=True)
    p.add_argument("--training-days", type=int, default=2016)
    p.add_argument("--validation-days", type=int, default=252)
    p.add_argument("--proposal-scenarios", type=int, default=64)
    p.add_argument("--scoring-scenarios", type=int, default=64)
    p.add_argument("--residual-flow-steps", type=int, default=20)
    p.add_argument("--latent-mode", default="plan")
    p.add_argument("--transaction-cost-bps", type=float, default=10.)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-loss", type=float, default=1.)
    p.add_argument("--turnover-loss", type=float, default=.1)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    market = torch.load(args.market_checkpoint, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data)); raw = frame[market["cols"]].to_numpy(np.float32)
    start = int(market["val_end"]) - args.training_days - args.validation_days
    total = args.training_days + args.validation_days
    if start < int(market["L"]) or args.epochs < 1:
        raise ValueError("invalid on-policy training range or epoch count")
    paths = load_panel(args.scenario_cache, "all_paths", frame, market, start, total,
                       args.proposal_scenarios + args.scoring_scenarios)
    realized = raw[start:start + total]
    base_policy, model, _, eta, config = load_models(args.controller, device)
    if base_policy is not None or config["residual_architecture"] != "direct_v3":
        raise ValueError("on-policy trainer requires Direct V3 BC")
    if config.get("teacher_method") not in ("ewma_inverse_vol", "ewma_risk_budget_net_excess_return"):
        raise ValueError("unknown controller teacher provenance")
    for name in ("proposal_scenarios", "scoring_scenarios", "transaction_cost_bps"):
        if name in config and getattr(args, name) != config[name]:
            raise ValueError(f"{name} differs from controller training")
    if config["teacher_method"] == "ewma_risk_budget_net_excess_return":
        # Older controllers did not persist the teacher's portfolio caps.
        with np.load(config["teacher_cache"], allow_pickle=False) as teacher_file:
            for key in ("risk_budget", "max_weight", "bil_cap"):
                if key in teacher_file:
                    cached = float(teacher_file[key])
                    if config.get(key) is not None and not np.isclose(float(config[key]), cached):
                        raise ValueError(f"controller {key} disagrees with teacher cache")
                    config[key] = cached
        for key in ("risk_budget", "max_weight", "bil_cap"):
            if config.get(key) is None:
                raise ValueError(f"risk-budget controller missing {key} provenance")
    config["bil_index"] = list(market["cols"]).index("BIL")
    feedback = feedback_sequence(paths, realized)
    if config.get("direct_risk_features"):
        feedback = risk_feedback(feedback, raw, np.arange(start, start + total))
    variances = teacher_variance_history(raw, float(config["ewma_decay"]))
    moments = risk_budget_moments(raw, float(config["ewma_decay"])) if config["teacher_method"] == "ewma_risk_budget_net_excess_return" else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.scenario_encoder.requires_grad_(False)
    best = float("inf"); best_state = copy.deepcopy(model.state_dict()); history = []
    for epoch in range(1, args.epochs + 1):
        model.eval()
        held, base, masks, target, _, train_l1 = collect(
            model, paths[:args.training_days], realized[:args.training_days],
            feedback[:args.training_days], raw, start, variances, moments, config, args,
            device)
        tensors = [torch.from_numpy(value).float().to(device) for value in
                   (paths[:args.training_days, :args.proposal_scenarios], held, base, feedback[:args.training_days], masks, target)]
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        order = torch.randperm(args.training_days, generator=generator, device=device)
        model.train(); losses = []
        for offset in range(0, args.training_days, args.batch_size):
            selected = order[offset:offset + args.batch_size]
            loss, parts = bc_loss(model, *(tensor[selected] for tensor in tensors),
                                  args.weight_loss, args.turnover_loss)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            losses.append((float(loss.detach()), *parts))
        model.eval()
        _, _, _, _, val_logs, val_l1 = collect(
            model, paths[args.training_days:], realized[args.training_days:],
            feedback[args.training_days:], raw, start + args.training_days,
            variances, moments, config, args, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses, axis=0)[0]),
                        "train_teacher_l1": train_l1, "validation_teacher_l1": val_l1,
                        "validation_annualized_net_return": float(np.expm1(val_logs.mean() * 252))})
        print(history[-1], flush=True)
        if val_l1 < best:
            best = val_l1; best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    saved = torch.load(args.controller, map_location="cpu", weights_only=False)
    saved["residual_bc"] = model.state_dict(); saved["residual_nft"] = model.state_dict()
    saved["selected_nft_iteration"] = 0
    saved["config"] = {**saved["config"], "stage": "on_policy_bc",
                       "on_policy_bc": {k: v for k, v in vars(args).items() if k != "out"}}
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, output)
    pd.DataFrame(history).to_csv(output.with_name(f"{output.stem}_history.csv"), index=False)
    output.with_name(f"{output.stem}_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    print(f"saved={output} best_validation_teacher_l1={best:.6g}", flush=True)


if __name__ == "__main__":
    main()

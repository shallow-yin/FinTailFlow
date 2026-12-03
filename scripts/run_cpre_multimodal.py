"""Multi-teacher FM, original NFT, and validation-selected execution for C-pre.

The current protocol supports Mean/Random evaluation; Best-of-K remains an
explicit diagnostic option. Historical artifacts are documented in docs/AUDIT.md.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_counterfactual_nft as cf
import run_conditional_rolling_strict as legacy
import run_cpre_continue as cpre
from fintailflow.experiments.asset_subset_teacher import (
    build_subset_teacher_plans,
    enumerate_subsets,
    plan_utility,
    sample_teacher_indices,
    select_teachers,
    smooth_teacher_plan,
)
from fintailflow.experiments.bc_constraints import (
    annualized_ex_ante_volatility,
    causal_ewma_covariances,
)
from fintailflow.experiments.closed_loop import PlanState
from fintailflow.experiments.ewma_teacher import risk_budget_moments
from fintailflow.experiments.multimodal_execution import select_candidate
from fintailflow.experiments.trajectory import execute_first_target

ASSETS, HORIZON = legacy.ASSETS, legacy.HORIZON


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny teacher/flow run for wiring checks; not an experiment.")
    parser.add_argument("--out-root", default="artifacts/multimodal_teacher_v2")
    parser.add_argument("--mode", choices=["train", "evaluate", "all"], default="all")
    parser.add_argument("--provenance", choices=["none", "hash", "replay"], default="hash",
                        help="C-pre checkpoint provenance gate before any teacher is built.")
    parser.add_argument("--state-source", choices=["fm", "cpre"], default="fm",
                        help="Policy that supplies on-policy states. fm is the pre-NFT "
                             "single-teacher flow; cpre is the archived NFT policy.")
    parser.add_argument("--initialize", choices=["fm", "cpre"], default="fm",
                        help="Initial flow. fm keeps the comparison against C-pre "
                             "attributable to teacher data and execution only.")
    parser.add_argument("--initial-checkpoint", default=None,
                        help="Optional explicit flow checkpoint; overrides --initialize.")
    parser.add_argument("--checkpoint", default=None,
                        help="Checkpoint used by --mode evaluate (default: selected/latest).")

    # teacher generation
    parser.add_argument("--subset-size", type=int, default=4,
                        help="Top-K asset subset. Three assets are infeasible once "
                             "max weight is 30%% and BIL is capped at 20%%.")
    parser.add_argument("--teacher-objective", choices=["risk_budget", "scenario"],
                        default="risk_budget",
                        help="risk_budget reuses C-pre risk_budget_target and its 10%% "
                             "vol budget; scenario keeps the earlier scenario-utility "
                             "solver, now with the same caps.")
    parser.add_argument("--teacher-max-weight", type=float, default=0.30)
    parser.add_argument("--teacher-bil-cap", type=float, default=0.20)
    parser.add_argument("--teacher-bil-index", type=int, default=9)
    parser.add_argument("--teacher-risk-budget", type=float, default=0.10,
                        help="Annualised volatility budget used by risk_budget.")
    parser.add_argument("--teacher-decay", type=float, default=0.94,
                        help="EWMA decay for the C-pre risk-budget moments.")
    parser.add_argument("--teacher-count", type=int, default=3,
                        help="Maximum number of economic modes kept per state.")
    parser.add_argument("--teacher-temperature", type=float, default=0.0,
                        help="J temperature. 0 selects one standard deviation of kept J.")
    parser.add_argument("--teacher-utility-margin", type=float, default=0.0,
                        help="Drop solutions this far below the best five-day utility. "
                             "0 keeps the top --teacher-count only.")
    parser.add_argument("--teacher-min-plan-l1", type=float, default=0.0,
                        help="Reject a teacher whose mean absolute plan distance to an "
                             "already kept teacher is below this value (0 disables).")
    parser.add_argument("--teacher-min-support-distance", type=int, default=0,
                        help="Reject subsets whose symmetric difference from a kept "
                             "support is smaller than this (0 disables).")
    parser.add_argument("--teacher-zero-floor", type=float, default=1e-4,
                        help="Mass reserved for excluded assets before logit encoding. "
                             "Softmax cannot represent an exact zero.")
    parser.add_argument("--teacher-path-source", choices=["proposal", "scoring", "all"],
                        default="all", help="Scenarios used to solve subset teachers.")
    parser.add_argument("--teacher-score-source", choices=["proposal", "scoring", "all"],
                        default="all", help="Scenarios used to rank and weight teachers.")
    parser.add_argument("--teacher-cvar-alpha", type=float, default=0.05)
    parser.add_argument("--teacher-risk-weight", type=float, default=0.10)
    parser.add_argument("--teacher-eta", type=float, default=0.0,
                        help="Fixed tail threshold in five-day utility. C-pre Stage 4 uses 0.")
    parser.add_argument("--teacher-solver-steps", type=int, default=20,
                        help="C-pre risk_budget_target uses 20 projected-ascent steps.")
    parser.add_argument("--teacher-solver-lr", type=float, default=0.05)
    parser.add_argument("--teacher-solver-restarts", type=int, default=2)
    parser.add_argument("--teacher-solver-turnover-penalty", type=float, default=0.0,
                        help="Extra soft exit charge in the teacher solve. Real 10 bps "
                             "cost is already deducted inside the net return.")
    parser.add_argument("--teacher-states", type=int, default=128,
                        help="Number of plan-birth REVISE states carrying teacher sets.")

    # flow-matching adaptation
    parser.add_argument("--trainable", choices=["all", "rolling"], default="all",
                        help="all fine-tunes the pre-NFT flow except the frozen "
                             "scenario encoder, matching the parameter set used by "
                             "C-pre Stage 4; rolling freezes the trunk and trains only "
                             "the C-pre Stage-2 adapters.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--teacher-resample", choices=["once", "epoch", "batch"],
                        default="epoch")
    parser.add_argument("--validation-frequency", type=int, default=20,
                        help="Evaluate validation every N epochs; 0 disables selection.")
    parser.add_argument("--validation-k", type=int, default=32)
    parser.add_argument("--validation-execution", choices=["mean", "random", "best"],
                        default="mean")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None,
                        help="Defaults to the fold's C-pre seed.")

    # original DiffusionNFT on top of the multi-teacher FM
    parser.add_argument("--nft", choices=["none", "mc", "qmc"], default="mc",
                        help="Run the original C-pre Stage-4 NFT after multi-teacher "
                             "FM. mc/qmc only change candidate noise; reward, loss, "
                             "branch length and optimizer stay original.")
    parser.add_argument("--nft-iterations", type=int, default=None)
    parser.add_argument("--nft-rollout-dates", type=int, default=None)
    parser.add_argument("--nft-candidates", type=int, default=None)
    parser.add_argument("--nft-lr", type=float, default=None)
    parser.add_argument("--nft-beta", type=float, default=None)
    parser.add_argument("--nft-bc-scale", type=float, default=None)
    parser.add_argument("--nft-out", default=None,
                        help="NFT output directory; defaults to <fold out>/nft.")

    # evaluation
    parser.add_argument("--k-candidates", type=int, default=128)
    parser.add_argument("--eval-executions", default="mean,random",
                        help="Comma-separated execution rules. Random is the main "
                             "generative-policy mechanism check; Mean128 is the robust "
                             "execution control. Best-of-K is diagnostic only.")
    parser.add_argument("--execution-path-source", choices=["proposal", "scoring", "all"],
                        default="scoring",
                        help="Scenarios used by Best-of-K selection. Mean/Random ignore it.")
    parser.add_argument("--baseline-k", type=int, default=8,
                        help="C-pre original Mean execution uses eight candidates.")
    parser.add_argument("--skip-baseline", action="store_true")
    return parser


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recorded_cpre_sha(fold: str) -> str | None:
    for candidate in sorted((Path("artifacts/c_pre_horizons") / fold).glob("*/r0.pt")):
        payload = torch.load(candidate, map_location="cpu", weights_only=False)
        if payload.get("archived_c_pre_sha256"):
            return payload["archived_c_pre_sha256"]
    return None


def load_setup(options: argparse.Namespace):
    tag = options.fold.replace("fold", "")
    source = f"artifacts/etf10_wf_{tag}_conditional_rolling_tempmid"
    nft_path = Path(source + "_nft.pt")
    fm_path = Path(source + "_fm_only.pt")
    out = Path(options.out_root) / options.fold
    setup_dir = out / "setup"
    setup_dir.mkdir(parents=True, exist_ok=True)
    sys.argv = ["cpre_multimodal", "--source", source, "--out", str(setup_dir),
                "--device", options.device, "--c-pre-horizons", "--development-test"]
    settings, device, B, clbc, gate, raw, train, val, test = cf.setup()
    settings.seed = int(options.seed if options.seed is not None else settings.seed)
    r0, _saved = cpre.load_flow(B, nft_path, device)
    return dict(source=source, nft_path=nft_path, fm_path=fm_path, out=out,
                settings=settings, device=device, B=B, clbc=clbc, gate=gate,
                raw=raw, train=train, val=val, test=test, r0=r0)


def provenance_gate(options, ctx, covariances) -> dict:
    if options.provenance == "none":
        return {"checked": False}
    settings, nft_path = ctx["settings"], ctx["nft_path"]
    payload = {"fold": options.fold, "checkpoint": str(nft_path),
               "sha256": _sha256(nft_path)}
    recorded = _recorded_cpre_sha(options.fold)
    payload["recorded_sha256"] = recorded
    payload["sha256_match"] = (recorded == payload["sha256"]) if recorded else None
    if recorded and recorded != payload["sha256"]:
        raise AssertionError("archived C-pre SHA256 does not match recorded provenance")
    if options.provenance == "replay":
        if ctx["test"] is None:
            raise ValueError("replay provenance needs the development test split")
        hist = pd.read_csv(f"{ctx['source']}_eval.csv")
        hist = hist[hist.method == "C-pre: NFT + Gate B"].reset_index(drop=True)
        replay = cpre.evaluate(
            ctx["r0"], ctx["gate"], ctx["test"], ctx["raw"], covariances, settings,
            ctx["device"], settings.test_start, settings.test_days, k=1,
        )
        diffs = {}
        for column in ("gross_return", "transaction_cost", "net_return", "turnover"):
            replay_values = np.asarray([row[column] for row in replay])
            diffs[column] = float(np.abs(
                replay_values - hist[column].to_numpy()[:len(replay)]).max())
        payload["max_abs_daily_diff"] = diffs
        payload["bit_exact"] = all(value < 1e-9 for value in diffs.values())
        if not payload["bit_exact"]:
            raise AssertionError(f"archived C-pre replay is not bit-exact: {diffs}")
    return payload


def collect_policy_states(policy, ctx) -> list[dict]:
    settings = ctx["settings"]
    moments = risk_budget_moments(ctx["raw"], 0.94)
    return legacy.collect_student(
        policy, *ctx["gate"], *ctx["train"], ctx["raw"], moments,
        len(ctx["train"][0]), settings.seed, settings, ctx["device"],
    )[0]


def collect_states(ctx) -> list[dict]:
    settings = ctx["settings"]
    policy = ctx["B"] if settings.multimodal_state_source == "fm" else ctx["r0"]
    return collect_policy_states(policy, ctx)


def select_states(records: list[dict], limit: int) -> list[dict]:
    birth = [row for row in records
             if int(row["mask"].sum()) == HORIZON and row["action"] == "REVISE"]
    if not birth:
        raise ValueError("no plan-birth REVISE states were collected")
    count = min(max(1, limit), len(birth))
    indices = (np.linspace(0, len(birth) - 1, count).astype(int)
               if count > 1 else np.asarray([0]))
    return [birth[int(index)] for index in indices]


def _state_paths(record: dict, train_paths: np.ndarray, settings,
                 source: str) -> np.ndarray:
    local = int(record["index"]) - int(settings.train_start)
    proposal = train_paths[local, :settings.proposal_scenarios]
    scoring = train_paths[
        local, settings.proposal_scenarios:
        settings.proposal_scenarios + settings.scoring_scenarios]
    if source == "proposal":
        return proposal
    if source == "scoring":
        return scoring
    return np.concatenate([proposal, scoring], axis=0)


def build_teacher_bank(selected: list[dict], train_paths: np.ndarray,
                       raw: np.ndarray,
                       moments: tuple[np.ndarray, np.ndarray],
                       settings, options: argparse.Namespace,
                       device: torch.device) -> dict:
    supports = enumerate_subsets(ASSETS, options.subset_size)
    if not len(supports):
        raise ValueError("the asset subset search produced no subsets")
    kept_plans, kept_supports, kept_utilities, kept_probabilities = [], [], [], []
    all_plans, all_utilities, solve_utilities = [], [], []
    rows = []
    for record in selected:
        solve_paths = _state_paths(record, train_paths, settings,
                                   options.teacher_path_source)
        score_paths = _state_paths(record, train_paths, settings,
                                   options.teacher_score_source)
        index = int(record["index"])
        plans = build_subset_teacher_plans(
            supports, record["holdings"], solve_paths, raw[:index],
            (moments[0][index], moments[1][index]),
            objective=options.teacher_objective,
            transaction_cost=settings.cost,
            alpha=options.teacher_cvar_alpha,
            risk_weight=options.teacher_risk_weight,
            eta=options.teacher_eta,
            risk_budget=options.teacher_risk_budget,
            max_weight=options.teacher_max_weight,
            bil_cap=options.teacher_bil_cap,
            bil_index=options.teacher_bil_index,
            decay=options.teacher_decay,
            steps=options.teacher_solver_steps,
            learning_rate=options.teacher_solver_lr,
            restarts=options.teacher_solver_restarts,
            turnover_penalty=options.teacher_solver_turnover_penalty,
            device=device, seed=settings.seed + index,
        )
        solve_j = np.asarray([
            plan_utility(solve_paths, plan, record["holdings"],
                         transaction_cost=settings.cost,
                         alpha=options.teacher_cvar_alpha,
                         risk_weight=options.teacher_risk_weight,
                         eta=options.teacher_eta)
            for plan in plans
        ])
        score_j = np.asarray([
            plan_utility(score_paths, plan, record["holdings"],
                         transaction_cost=settings.cost,
                         alpha=options.teacher_cvar_alpha,
                         risk_weight=options.teacher_risk_weight,
                         eta=options.teacher_eta)
            for plan in plans
        ])
        teacher = select_teachers(
            plans, score_j, supports,
            max_teachers=options.teacher_count,
            utility_margin=options.teacher_utility_margin,
            temperature=options.teacher_temperature,
            min_plan_l1=options.teacher_min_plan_l1,
            min_support_distance=options.teacher_min_support_distance,
        )
        kept = teacher.count
        if kept < options.teacher_count:
            pad = options.teacher_count - kept
            teacher_plans = np.concatenate(
                [teacher.plans, np.repeat(teacher.plans[:1], pad, axis=0)], axis=0)
            teacher_supports = np.concatenate(
                [teacher.supports, np.repeat(teacher.supports[:1], pad, axis=0)], axis=0)
            teacher_utilities = np.concatenate(
                [teacher.utilities, np.full(pad, teacher.utilities[0] - 1.0)], axis=0)
            teacher_probabilities = np.concatenate(
                [teacher.probabilities, np.zeros(pad)], axis=0)
        else:
            teacher_plans, teacher_supports = teacher.plans, teacher.supports
            teacher_utilities, teacher_probabilities = (
                teacher.utilities, teacher.probabilities)
        kept_plans.append(teacher_plans)
        kept_supports.append(teacher_supports)
        kept_utilities.append(teacher_utilities)
        kept_probabilities.append(teacher_probabilities)
        all_plans.append(plans)
        all_utilities.append(score_j)
        solve_utilities.append(solve_j)
        rows.append(dict(
            date=str(legacy.raw_date(int(record["index"]))),
            index=int(record["index"]),
            teacher_count=kept,
            best_subset=",".join(legacy.ETF10[i] for i in teacher.supports[0]),
            kept_subsets="|".join(",".join(legacy.ETF10[i] for i in support)
                                  for support in teacher.supports),
            best_utility=float(teacher.utilities.max()),
            mean_kept_utility=float(teacher.utilities.mean()),
            probability_entropy=float(
                -(teacher.probabilities * np.log(np.maximum(
                    teacher.probabilities, 1e-12))).sum()),
            best_solve_utility=float(solve_j.max()),
            best_score_utility=float(score_j.max()),
        ))
    return dict(
        plans=np.stack(kept_plans).astype(np.float32),
        supports=np.stack(kept_supports),
        utilities=np.stack(kept_utilities).astype(np.float32),
        probabilities=np.stack(kept_probabilities).astype(np.float32),
        all_plans=np.stack(all_plans).astype(np.float32),
        all_utilities=np.stack(all_utilities).astype(np.float32),
        all_solve_utilities=np.stack(solve_utilities).astype(np.float32),
        subset_supports=supports.astype(np.int16),
        indices=np.asarray([int(row["index"]) for row in selected], dtype=np.int64),
        dates=np.asarray([str(legacy.raw_date(int(row["index"])))
                          for row in selected], dtype=str),
        holdings=np.stack([row["holdings"] for row in selected]).astype(np.float32),
        diagnostics=pd.DataFrame(rows),
    )


def _configure_trainable(flow, mode: str) -> list[torch.nn.Parameter]:
    for parameter in flow.parameters():
        parameter.requires_grad_(False)
    if mode == "rolling":
        marker = ("plan_encoder", "market_encoder", "mode_embedding", "rolling_adapter")
        for name, parameter in flow.named_parameters():
            if any(key in name for key in marker):
                parameter.requires_grad_(True)
    elif mode == "all":
        for parameter in flow.parameters():
            parameter.requires_grad_(True)
        flow.scenario_encoder.requires_grad_(False)
    else:
        raise ValueError("trainable must be 'rolling' or 'all'")
    selected = [parameter for parameter in flow.parameters() if parameter.requires_grad]
    if not selected:
        raise ValueError("no trainable parameters were selected")
    return selected


def flow_matching_loss(flow, panel, holdings, base, feedback, mask, delta, mode,
                       targets) -> torch.Tensor:
    clean = flow.target_residual(base, targets, mask)
    noise = torch.randn_like(clean)
    noise = (noise - noise.mean(dim=-1, keepdim=True)) * mask[:, :, None]
    time = torch.rand(len(clean), 1, device=clean.device)
    noised = (1 - time[:, :, None]) * noise + time[:, :, None] * clean
    condition = flow.condition_with_rolling(
        panel, holdings, base, feedback, mask, base, mask,
        mask.sum(-1, keepdim=True), delta, mode)
    prediction = flow(noised, time, condition, mask)
    squared = (prediction - (clean - noise)).square() * mask[:, :, None]
    return squared.sum() / (mask.sum().clamp_min(1) * flow.assets)


def train_flow(flow, tensors, teacher_plans, teacher_probabilities, settings,
               options, out: Path, validation_fn=None):
    torch.manual_seed(settings.seed + 120_000)
    trainable = _configure_trainable(flow, options.trainable)
    optimizer = torch.optim.AdamW(trainable, lr=options.learning_rate,
                                  weight_decay=1e-4)
    generator = torch.Generator(device=settings.device).manual_seed(
        settings.seed + 120_000)
    rng = np.random.default_rng(settings.seed + 130_000)
    count = len(teacher_plans)
    fixed_teacher = sample_teacher_indices(teacher_probabilities.cpu().numpy(), rng) \
        if options.teacher_resample == "once" else None
    history, best = [], -float("inf")
    for epoch in range(1, options.epochs + 1):
        flow.train()
        if options.teacher_resample == "epoch":
            teacher_index = sample_teacher_indices(
                teacher_probabilities.cpu().numpy(), rng)
        order = torch.randperm(count, generator=generator, device=settings.device)
        total = 0.0
        for start in range(0, count, options.batch_size):
            batch = order[start:start + options.batch_size]
            if options.teacher_resample == "batch":
                index = sample_teacher_indices(
                    teacher_probabilities[batch].cpu().numpy(), rng)
            elif options.teacher_resample == "once":
                index = fixed_teacher[batch.cpu().numpy()]
            else:
                index = teacher_index[batch.cpu().numpy()]
            targets = teacher_plans[
                batch, torch.as_tensor(index, device=settings.device)]
            loss = flow_matching_loss(
                flow, *(value[batch] for value in tensors), targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        history.append({"epoch": epoch, "fm_loss": total / count,
                        "trainable_parameters": sum(
                            parameter.numel() for parameter in trainable)})
        if options.save_every and epoch % options.save_every == 0:
            torch.save(dict(flow=flow.state_dict(), epoch=epoch,
                            history=history[-1]), out / f"r{epoch}.pt")
        if validation_fn is not None and options.validation_frequency:
            if epoch % options.validation_frequency == 0:
                metrics = validation_fn(flow, epoch)
                history[-1].update(metrics)
                objective = metrics.get("validation_objective", -float("inf"))
                if objective > best:
                    best = objective
                    torch.save(dict(flow=flow.state_dict(), epoch=epoch,
                                    history=history[-1]), out / "selected.pt")
        print(history[-1], flush=True)
    torch.save(dict(flow=flow.state_dict(), epoch=options.epochs,
                    history=history[-1]), out / "latest.pt")
    if not (out / "selected.pt").exists():
        torch.save(dict(flow=flow.state_dict(), epoch=options.epochs,
                        history=history[-1]), out / "selected.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    return flow, history


def evaluate_policy(policy, gate, split, raw, covariances, settings, device,
                    start: int, days: int, k: int, execution: str,
                    seed: int) -> list[dict]:
    paths, feedback, actual = split
    held = np.full(ASSETS, 1.0 / ASSETS, dtype=np.float32)
    state = None
    rows = []
    caps = np.full(ASSETS, 0.3)
    caps[legacy.ETF10.index("BIL")] = 0.2
    for day in range(days):
        index = int(start) + day
        if state is None or state.expired:
            state = PlanState(np.repeat(held[None], HORIZON, axis=0))
        aligned, mask = state.aligned()
        if state.age == 0:
            action_index = 2
        else:
            action_index, _ = legacy.gate_decision(
                gate[0], gate[1], gate[2], gate[3], gate[4], held, aligned, mask,
                feedback[day], paths[day], 1, device)
        action = legacy.ACTION_NAMES[action_index]
        diagnostics = {}
        if action == "REVISE":
            candidates = cpre.mean_candidates(
                policy, paths[day, :settings.proposal_scenarios], held, state,
                feedback[day], settings.seed + index, settings, device, k)
            proposal = paths[day, :settings.proposal_scenarios]
            scoring = paths[
                day, settings.proposal_scenarios:
                settings.proposal_scenarios + settings.scoring_scenarios]
            source = getattr(settings, "execution_path_source", "scoring")
            selection_paths = (proposal if source == "proposal" else
                               scoring if source == "scoring" else
                               np.concatenate([proposal, scoring], axis=0))
            choice = select_candidate(
                candidates, execution, selection_paths, held, mask,
                transaction_cost=settings.cost, eta=0.0, alpha=0.05,
                risk_weight=0.1,
                rng=np.random.default_rng(settings.seed + index))
            diagnostics = choice.diagnostics
            plan = choice.plan
            target = plan[0]
            state.revise(plan)
        elif action == "KEEP":
            target = aligned[0]
        else:
            target = held
        gross, cost, net, held = execute_first_target(
            held, target, raw[index], settings.cost)
        state.consume()
        volatility = annualized_ex_ante_volatility(target, covariances[index])
        rows.append(dict(
            date=legacy.raw_date(index), action=action, execution=execution,
            gross_return=gross, transaction_cost=cost, net_return=net,
            turnover=cost / settings.cost, ex_ante_volatility=volatility,
            risk_budget_violation=int(volatility > 0.1 + 1e-8),
            weight_cap_violation=int(np.any(target > caps + 1e-6)
                                     or np.any(target < -1e-8)),
            max_weight=float(target.max()),
            bil=float(target[legacy.ETF10.index("BIL")]),
            hhi=float(np.square(target).sum()),
            **{key: float(value) for key, value in diagnostics.items()},
        ))
    return rows


def _load_flow_from(base, path: Path, device: torch.device):
    return cpre.load_flow(base, path, device)[0]


def main() -> None:
    options = build_parser().parse_args()
    if options.smoke:
        options.teacher_states = 2
        options.teacher_solver_steps = 8
        options.teacher_solver_restarts = 1
        options.epochs = 2
        options.validation_frequency = 0
        options.validation_k = 2
        options.k_candidates = 4
        if options.nft_iterations is None:
            options.nft_iterations = 1
        if options.nft_rollout_dates is None:
            options.nft_rollout_dates = 4
        if options.nft_candidates is None:
            options.nft_candidates = 3
    ctx = load_setup(options)
    settings, device, out = ctx["settings"], ctx["device"], ctx["out"]
    settings.multimodal_state_source = options.state_source
    settings.execution_path_source = options.execution_path_source
    ctx["out"].mkdir(parents=True, exist_ok=True)
    covariances = causal_ewma_covariances(ctx["raw"])
    provenance = provenance_gate(options, ctx, covariances)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    selected = None
    bank = None
    if options.mode in {"train", "all"}:
        records = collect_states(ctx)
        selected = select_states(records, options.teacher_states)
        np.savez_compressed(
            out / "selected_states.npz",
            indices=np.asarray([int(row["index"]) for row in selected]),
            dates=np.asarray([str(legacy.raw_date(int(row["index"])))
                              for row in selected], dtype=str),
            holdings=np.stack([row["holdings"] for row in selected]),
        )
        moments = risk_budget_moments(ctx["raw"], options.teacher_decay)
        bank = build_teacher_bank(selected, ctx["train"][0], ctx["raw"], moments,
                                  settings, options, device)
        bank["diagnostics"].to_csv(out / "teacher_diagnostics.csv", index=False)
        np.savez_compressed(
            out / "teacher_bank.npz",
            plans=bank["plans"], supports=bank["supports"],
            utilities=bank["utilities"], probabilities=bank["probabilities"],
            all_plans=bank["all_plans"], all_utilities=bank["all_utilities"],
            all_solve_utilities=bank["all_solve_utilities"],
            subset_supports=bank["subset_supports"], indices=bank["indices"],
            dates=bank["dates"], holdings=bank["holdings"],
        )
        print("TEACHER_BANK", json.dumps(dict(
            states=int(len(bank["indices"])),
            subsets=int(len(bank["subset_supports"])),
            teacher_count=int(bank["plans"].shape[1]),
            mean_kept=float(bank["diagnostics"].teacher_count.mean()),
            mean_entropy=float(bank["diagnostics"].probability_entropy.mean()),
            mean_best_utility=float(bank["diagnostics"].best_utility.mean()),
        )), flush=True)

        if options.initialize == "cpre":
            flow = copy.deepcopy(ctx["r0"])
            initialization = "cpre"
        else:
            flow = copy.deepcopy(ctx["B"])
            initialization = "fm"
        if options.initial_checkpoint:
            flow = _load_flow_from(ctx["B"], Path(options.initial_checkpoint), device)
            initialization = str(options.initial_checkpoint)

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
        teacher_plans = np.stack([
            smooth_teacher_plan(plan, support, options.teacher_zero_floor)
            for plan, support in zip(bank["plans"], bank["supports"], strict=True)
        ]).astype(np.float32)
        teacher_plans = torch.as_tensor(teacher_plans, dtype=torch.float32, device=device)
        teacher_probabilities = torch.as_tensor(
            bank["probabilities"], dtype=torch.float32, device=device)

        def validation(flow, epoch):
            rows = evaluate_policy(
                flow, ctx["gate"], ctx["val"], ctx["raw"], covariances, settings,
                device, settings.val_start, settings.val_days,
                options.validation_k, options.validation_execution, settings.seed)
            metrics = cf.performance(rows, ctx["val"], settings)
            print({"epoch": epoch, "validation": options.validation_execution,
                   **metrics}, flush=True)
            return {key: value for key, value in metrics.items()
                    if isinstance(value, (int, float))}

        flow, history = train_flow(
            flow, tensors, teacher_plans, teacher_probabilities, settings,
            options, out, validation_fn=validation if options.validation_frequency else None)
        torch.save(dict(flow=flow.state_dict(), initialization=initialization,
                        teacher_config={key: value for key, value in vars(options).items()
                                        if key.startswith("teacher_")},
                        seed=settings.seed), out / "final.pt")

        if options.nft != "none":
            nft_dir = Path(options.nft_out) if options.nft_out else out / "nft"
            fm_checkpoint = out / "selected.pt"
            if not fm_checkpoint.exists():
                fm_checkpoint = out / "latest.pt"
            nft_settings = copy.copy(settings)
            for name in ("nft_iterations", "nft_rollout_dates", "nft_candidates",
                         "nft_lr", "nft_beta", "nft_bc_scale"):
                value = getattr(options, name)
                if value is not None:
                    setattr(nft_settings, name, value)
            nft_flow = _load_flow_from(ctx["B"], fm_checkpoint, device)
            nft_records = collect_policy_states(nft_flow, ctx)
            print("NFT_START", json.dumps(dict(
                initialization=str(fm_checkpoint),
                noise_mode=options.nft.upper(),
                iterations=nft_settings.nft_iterations,
                rollout_dates=nft_settings.nft_rollout_dates,
                candidates=nft_settings.nft_candidates,
                states=len(nft_records),
            )), flush=True)
            cpre.train_arm(nft_flow, nft_records, ctx["train"], nft_settings,
                           device, nft_dir, noise_mode=options.nft.upper())
            print("NFT_DONE", flush=True)

    if options.mode in {"evaluate", "all"}:
        checkpoint = Path(options.checkpoint) if options.checkpoint else out / "selected.pt"
        if not checkpoint.exists():
            checkpoint = out / "latest.pt"
        nft_dir = Path(options.nft_out) if options.nft_out else out / "nft"
        nft_iterations = (options.nft_iterations if options.nft_iterations is not None
                          else int(getattr(settings, "nft_iterations", 2)))
        models = [("multimodal-FM", checkpoint)]
        if options.nft != "none":
            for round_index in range(1, nft_iterations + 1):
                candidate = nft_dir / f"r{round_index}.pt"
                if candidate.exists():
                    models.append((f"multimodal-FM+NFT-r{round_index}", candidate))
        executions = [name.strip() for name in options.eval_executions.split(",")
                      if name.strip()]
        summary = []
        splits = [("validation", ctx["val"], settings.val_start, settings.val_days)]
        if ctx["test"] is not None:
            splits.append(("development_test", ctx["test"],
                           settings.test_start, settings.test_days))
        if not options.skip_baseline:
            for split_name, split, start, days in splits:
                # Historical C-pre evaluation: one conditional sample.  This
                # is the only baseline that reproduces the recorded CSV.
                rows = cpre.evaluate(
                    ctx["r0"], ctx["gate"], split, ctx["raw"], covariances,
                    settings, device, start, days, k=1)
                summary.append(dict(variant="A:C-pre-original", split=split_name,
                                    fold=options.fold, execution="sample", k=1,
                                    **cf.performance(rows, split, settings)))
                pd.DataFrame(rows).to_csv(
                    out / f"daily_A_C-pre-original_{split_name}.csv", index=False)
                for baseline_k in sorted({options.baseline_k,
                                          options.k_candidates}):
                    rows = cpre.evaluate(
                        ctx["r0"], ctx["gate"], split, ctx["raw"], covariances,
                        settings, device, start, days, k=baseline_k)
                    summary.append(dict(
                        variant=f"A:C-pre-mean{baseline_k}", split=split_name,
                        fold=options.fold, execution="mean", k=baseline_k,
                        **cf.performance(rows, split, settings)))
                    pd.DataFrame(rows).to_csv(
                        out / f"daily_A_C-pre-mean{baseline_k}_{split_name}.csv",
                        index=False)
                # Execution control: the original single-teacher FM under the
                # same Mean/Random/Best-of-K rules.  Without this, a Best-of-K
                # gain could be misattributed to the multi-teacher data.
                for execution in executions:
                    rows = evaluate_policy(
                        ctx["B"], ctx["gate"], split, ctx["raw"], covariances,
                        settings, device, start, days, options.k_candidates,
                        execution, settings.seed)
                    summary.append(dict(
                        variant=f"B0:single-teacher-fm-{execution}",
                        split=split_name, fold=options.fold,
                        execution=execution, k=options.k_candidates,
                        **cf.performance(rows, split, settings)))
                    pd.DataFrame(rows).to_csv(
                        out / f"daily_B0_single-fm_{execution}_{split_name}.csv",
                        index=False)
        for model_label, model_path in models:
            model = _load_flow_from(ctx["B"], model_path, device)
            safe_label = model_label.replace("+", "plus")
            for execution in executions:
                for split_name, split, start, days in splits:
                    rows = evaluate_policy(
                        model, ctx["gate"], split, ctx["raw"], covariances,
                        settings, device, start, days, options.k_candidates,
                        execution, settings.seed)
                    summary.append(dict(
                        variant=f"{model_label}-{execution}",
                        split=split_name, fold=options.fold,
                        execution=execution, k=options.k_candidates,
                        **cf.performance(rows, split, settings)))
                    pd.DataFrame(rows).to_csv(
                        out / f"daily_{safe_label}_{execution}_{split_name}.csv",
                        index=False)
        frame = pd.DataFrame(summary)
        frame.to_csv(out / "performance.csv", index=False)
        columns = ["variant", "split", "execution", "k", "annualized_net_return",
                   "sharpe", "cvar_5", "maximum_drawdown", "average_turnover",
                   "risk_budget_violation_rate"]
        print(frame[columns].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

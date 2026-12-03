"""Check whether multi-teacher FM actually learned distinguishable modes.

Fixed state, 512 different initial noises, two or more checkpoints.  Reports
the four pre-registered diagnostics:

* PCA projection of the generated plans;
* top-three asset-combination frequency;
* HHI of the generated configurations;
* utility gap to the asset-subset teachers.

This script does not train anything and does not use realised returns to
condition the model.  Run it before spending time on RL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_cpre_multimodal as runner
import run_conditional_rolling_strict as legacy
import run_cpre_continue as cpre
from fintailflow.experiments.asset_subset_teacher import (
    build_subset_teacher_plans,
    enumerate_subsets,
    plan_utility,
    select_teachers,
)
from fintailflow.experiments.ewma_teacher import risk_budget_moments
from fintailflow.experiments.multimodal_diagnostics import (
    diagnose_plans,
    sample_flow_plans,
    write_diagnostics,
)

ASSETS, HORIZON = legacy.ASSETS, legacy.HORIZON


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-root", default="artifacts/multimodal_teacher")
    parser.add_argument("--out", default=None,
                        help="Diagnostics directory; defaults to out-root/fold/diagnostics.")
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="label=path. May be repeated. Defaults to the original FM "
                             "checkpoint and the trained selected.pt if present.")
    parser.add_argument("--state-source", choices=["fm", "cpre"], default="fm")
    parser.add_argument("--state-date", default=None,
                        help="Use the plan-birth state nearest this YYYY-MM-DD date.")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--subset-size", type=int, default=4)
    parser.add_argument("--teacher-objective", choices=["risk_budget", "scenario"],
                        default="risk_budget")
    parser.add_argument("--teacher-max-weight", type=float, default=0.30)
    parser.add_argument("--teacher-bil-cap", type=float, default=0.20)
    parser.add_argument("--teacher-bil-index", type=int, default=9)
    parser.add_argument("--teacher-risk-budget", type=float, default=0.10)
    parser.add_argument("--teacher-decay", type=float, default=0.94)
    parser.add_argument("--teacher-count", type=int, default=3)
    parser.add_argument("--teacher-temperature", type=float, default=0.0)
    parser.add_argument("--teacher-utility-margin", type=float, default=0.0)
    parser.add_argument("--teacher-zero-floor", type=float, default=1e-4)
    parser.add_argument("--teacher-path-source", choices=["proposal", "scoring", "all"],
                        default="all")
    parser.add_argument("--teacher-score-source", choices=["proposal", "scoring", "all"],
                        default="all")
    parser.add_argument("--teacher-cvar-alpha", type=float, default=0.05)
    parser.add_argument("--teacher-risk-weight", type=float, default=0.10)
    parser.add_argument("--teacher-eta", type=float, default=0.0)
    parser.add_argument("--teacher-solver-steps", type=int, default=20)
    parser.add_argument("--teacher-solver-lr", type=float, default=0.05)
    parser.add_argument("--teacher-solver-restarts", type=int, default=2)
    return parser


def _checkpoints(options, ctx: dict) -> list[tuple[str, Path]]:
    if options.checkpoint:
        result = []
        for item in options.checkpoint:
            if "=" in item:
                label, path = item.split("=", 1)
            else:
                path = item
                label = Path(item).stem
            result.append((label, Path(path)))
        return result
    result = [("original-fm", ctx["fm_path"])]
    trained = ctx["out"] / "selected.pt"
    if trained.exists():
        result.append(("multimodal-fm", trained))
    return result


def _choose_state(records: list[dict], date: str | None) -> dict:
    birth = [row for row in records
             if int(row["mask"].sum()) == HORIZON and row["action"] == "REVISE"]
    if not birth:
        raise ValueError("no plan-birth REVISE state is available")
    if date is None:
        return birth[len(birth) // 2]
    dates = np.asarray([str(legacy.raw_date(int(row["index"]))) for row in birth])
    target = pd.Timestamp(date)
    distances = np.abs((pd.to_datetime(dates) - target).days.to_numpy())
    return birth[int(distances.argmin())]


def main() -> None:
    options = build_parser().parse_args()
    setup_options = SimpleNamespace(fold=options.fold, device=options.device,
                                    out_root=options.out_root, seed=options.seed)
    ctx = runner.load_setup(setup_options)
    settings, device = ctx["settings"], ctx["device"]
    settings.multimodal_state_source = options.state_source
    output = Path(options.out) if options.out else ctx["out"] / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)

    records = runner.collect_states(ctx)
    record = _choose_state(records, options.state_date)
    index = int(record["index"])
    state_date = str(legacy.raw_date(index))
    np.savez_compressed(
        output / "state.npz", index=index,
        holdings=record["holdings"], base=record["base"], mask=record["mask"],
        feedback=record["feedback"], panel=record["panel"],
    )

    train_paths = ctx["train"][0]
    solve_paths = runner._state_paths(record, train_paths, settings,
                                      options.teacher_path_source)
    score_paths = runner._state_paths(record, train_paths, settings,
                                      options.teacher_score_source)
    supports = enumerate_subsets(ASSETS, options.subset_size)
    moments = risk_budget_moments(ctx["raw"], options.teacher_decay)
    teacher_plans = build_subset_teacher_plans(
        supports, record["holdings"], solve_paths, ctx["raw"][:index],
        (moments[0][index], moments[1][index]),
        objective=options.teacher_objective,
        transaction_cost=settings.cost, alpha=options.teacher_cvar_alpha,
        risk_weight=options.teacher_risk_weight, eta=options.teacher_eta,
        risk_budget=options.teacher_risk_budget,
        max_weight=options.teacher_max_weight,
        bil_cap=options.teacher_bil_cap,
        bil_index=options.teacher_bil_index,
        decay=options.teacher_decay,
        steps=options.teacher_solver_steps, learning_rate=options.teacher_solver_lr,
        restarts=options.teacher_solver_restarts, device=device,
        seed=settings.seed + index,
    )
    teacher_utilities = np.asarray([
        plan_utility(score_paths, plan, record["holdings"],
                     transaction_cost=settings.cost, alpha=options.teacher_cvar_alpha,
                     risk_weight=options.teacher_risk_weight, eta=options.teacher_eta)
        for plan in teacher_plans
    ])
    teacher_set = select_teachers(
        teacher_plans, teacher_utilities, supports,
        max_teachers=options.teacher_count,
        utility_margin=options.teacher_utility_margin,
        temperature=options.teacher_temperature,
    )
    np.savez_compressed(
        output / "teachers.npz", plans=teacher_set.plans,
        supports=teacher_set.supports, utilities=teacher_set.utilities,
        probabilities=teacher_set.probabilities,
        all_plans=teacher_plans, all_utilities=teacher_utilities,
        subset_supports=supports,
    )

    seed = int(options.seed if options.seed is not None else settings.seed)
    generator = torch.Generator(device=device).manual_seed(seed + 510_000)
    initial_noise = torch.randn(
        1, options.samples, HORIZON, ASSETS, generator=generator,
        device=device, dtype=torch.float32).cpu().numpy()
    np.savez_compressed(output / "initial_noise.npz", noise=initial_noise)

    summary = []
    for label, path in _checkpoints(options, ctx):
        flow = cpre.load_flow(ctx["B"], path, device)[0]
        plans, _ = sample_flow_plans(
            flow, record, record["panel"], settings, samples=options.samples,
            seed=seed, device=device, initial_noise=initial_noise,
        )
        diagnostics = diagnose_plans(
            plans, asset_names=legacy.ETF10, holdings=record["holdings"],
            score_paths=score_paths, teacher_plans=teacher_set.plans,
            teacher_utilities=teacher_set.utilities,
            transaction_cost=settings.cost, alpha=options.teacher_cvar_alpha,
            risk_weight=options.teacher_risk_weight, eta=options.teacher_eta,
        )
        write_diagnostics(output / label, label, diagnostics, legacy.ETF10)
        summary.append(dict(
            label=label, checkpoint=str(path), state_date=state_date,
            samples=options.samples,
            teacher_modes=teacher_set.count,
            teacher_utility_best=float(teacher_set.utilities.max()),
            teacher_utility_mean=float(teacher_set.utilities.mean()),
            **{key: value for key, value in diagnostics.items()
               if key not in {"plans", "pca", "teacher_pca", "combinations",
                              "hhi_first_day", "hhi_plan", "utilities",
                              "explained_variance_ratio",
                              "teacher_utility_mean", "teacher_utility_best"}},
        ))
        print({"label": label, "state_date": state_date,
               "utility_mean": diagnostics["utility_mean"],
               "teacher_gap_mean": diagnostics.get("teacher_utility_gap_mean"),
               "distinct_top3": diagnostics["distinct_combinations"],
               "hhi_first_day_mean": float(diagnostics["hhi_first_day"].mean())},
              flush=True)

    frame = pd.DataFrame(summary)
    frame.to_csv(output / "comparison.csv", index=False)
    (output / "config.json").write_text(json.dumps(vars(options), indent=2) + "\n")
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Add multi-seed Random / Mean128 backtests to existing checkpoints.

No training and no state collection.  The script loads the C-pre setup, the
single-teacher BC/FM flow, the multi-teacher BC checkpoint, and the existing
NFT rounds, then evaluates every checkpoint under both execution rules for a
fixed list of evaluation seeds.

Random is the main mechanism check for a generative policy; Mean128 is the
robust execution control.  Both are retained.  Deployment selection is made
on the validation split only; test metrics are reported for the selected
pair and never used to choose it.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_counterfactual_nft as cf
import run_cpre_continue as cpre
import run_cpre_multimodal as runner
from fintailflow.experiments.bc_constraints import causal_ewma_covariances


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", default="artifacts/multimodal_teacher_v2")
    parser.add_argument("--out", default=None,
                        help="Output directory; defaults to <run-root>/<fold>/eval_seeds.")
    parser.add_argument("--executions", default="mean,random")
    parser.add_argument("--k-candidates", type=int, default=128)
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--seeds", default="",
                        help="Comma-separated evaluation seeds; overrides --seed-count.")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--save-daily", action="store_true")
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="label=path. Evaluate only these flow checkpoints; "
                             "baseline controls are controlled by --skip-baseline.")
    return parser


def _evaluation_seeds(settings, options) -> list[int]:
    if options.seeds.strip():
        return [int(value) for value in options.seeds.split(",") if value.strip()]
    base = int(settings.seed)
    return [base + 1000 * index for index in range(options.seed_count)]


def _checkpoints(ctx: dict, options) -> list[tuple[str, object]]:
    if options.checkpoint:
        result = []
        for item in options.checkpoint:
            label, path = item.split("=", 1) if "=" in item else (Path(item).stem, item)
            result.append((label, runner._load_flow_from(
                ctx["B"], Path(path), ctx["device"])))
        return result
    variants = [
        ("A:C-pre", ctx["r0"]),
        ("BC:closed-loop", ctx["clbc"]),
        ("B0:single-teacher-FM", ctx["B"]),
    ]
    selected = ctx["out"] / "selected.pt"
    if selected.exists():
        variants.append(("multimodal-BC",
                         runner._load_flow_from(ctx["B"], selected, ctx["device"])))
    nft_dir = ctx["out"] / "nft"
    for path in sorted(nft_dir.glob("r*.pt")):
        match = re.fullmatch(r"r(\d+)\.pt", path.name)
        if not match or int(match.group(1)) == 0:
            continue
        variants.append((f"multimodal-NFT-r{match.group(1)}",
                         runner._load_flow_from(ctx["B"], path, ctx["device"])))
    sft_dir = ctx["out"] / "sft"
    selected_sft = sft_dir / "selected.pt"
    if selected_sft.exists():
        variants.append(("multimodal-SFT",
                         runner._load_flow_from(ctx["B"], selected_sft,
                                                ctx["device"])))
    for path in sorted(sft_dir.glob("r*.pt")):
        match = re.fullmatch(r"r(\d+)\.pt", path.name)
        if not match or int(match.group(1)) == 0:
            continue
        variants.append((f"multimodal-SFT-r{match.group(1)}",
                         runner._load_flow_from(ctx["B"], path, ctx["device"])))
    return variants


def _row(rows, split_name, split_data, settings, variant, execution, seed, k):
    return dict(
        variant=variant, split=split_name, execution=execution, seed=int(seed), k=int(k),
        **cf.performance(rows, split_data, settings),
    )


def main() -> None:
    options = build_parser().parse_args()
    ctx = runner.load_setup(SimpleNamespace(
        fold=options.fold, device=options.device, out_root=options.run_root, seed=None))
    settings, device = ctx["settings"], ctx["device"]
    settings.execution_path_source = "scoring"
    output = (Path(options.out) if options.out
              else ctx["out"] / "eval_seeds")
    output.mkdir(parents=True, exist_ok=True)
    covariances = causal_ewma_covariances(ctx["raw"])
    seeds = _evaluation_seeds(settings, options)
    executions = [name.strip() for name in options.executions.split(",") if name.strip()]
    splits = [("validation", ctx["val"], settings.val_start, settings.val_days)]
    if ctx["test"] is not None:
        splits.append(("development_test", ctx["test"],
                       settings.test_start, settings.test_days))
    records = []

    if not options.skip_baseline:
        base_settings = copy.copy(settings)
        for split_name, split, start, days in splits:
            rows = cpre.evaluate(
                ctx["r0"], ctx["gate"], split, ctx["raw"], covariances,
                base_settings, device, start, days, k=1)
            records.append(_row(rows, split_name, split, base_settings,
                                "A:C-pre-original", "sample", settings.seed, 1))

    for variant, flow in _checkpoints(ctx, options):
        for execution in executions:
            for seed in seeds:
                eval_settings = copy.copy(settings)
                eval_settings.seed = int(seed)
                for split_name, split, start, days in splits:
                    rows = runner.evaluate_policy(
                        flow, ctx["gate"], split, ctx["raw"], covariances,
                        eval_settings, device, start, days,
                        options.k_candidates, execution, int(seed))
                    records.append(_row(
                        rows, split_name, split, eval_settings, variant,
                        execution, seed, options.k_candidates))
                    if options.save_daily:
                        safe = variant.replace(":", "_").replace("+", "plus")
                        pd.DataFrame(rows).to_csv(
                            output / f"daily_{safe}_{execution}_{split_name}_seed{seed}.csv",
                            index=False)

    frame = pd.DataFrame(records)
    frame.to_csv(output / "per_seed.csv", index=False)
    metrics = ["validation_objective", "annualized_net_return", "sharpe",
               "cvar_5", "maximum_drawdown", "average_turnover",
               "risk_budget_violation_rate"]
    grouped = frame.groupby(["variant", "execution", "split"])[metrics]
    aggregate = grouped.agg(["mean", "std"])
    aggregate.columns = [f"{name}_{stat}" for name, stat in aggregate.columns]
    aggregate.reset_index().to_csv(output / "summary_mean_std.csv", index=False)

    validation = frame[frame.split == "validation"]
    test = frame[frame.split == "development_test"]
    validation_mean = validation.groupby(
        ["variant", "execution"]).validation_objective.mean().unstack("execution")
    selection = []
    for variant in validation_mean.index:
        row = {"variant": variant}
        for execution in executions:
            value = (validation_mean.loc[variant, execution]
                     if execution in validation_mean.columns else np.nan)
            row[f"validation_{execution}_objective_mean"] = float(value)
            subset = test[(test.variant == variant) & (test.execution == execution)]
            row[f"test_{execution}_annualized_return_mean"] = (
                float(subset.annualized_net_return.mean()) if len(subset) else np.nan)
            row[f"test_{execution}_sharpe_mean"] = (
                float(subset.sharpe.mean()) if len(subset) else np.nan)
            row[f"test_{execution}_cvar5_mean"] = (
                float(subset.cvar_5.mean()) if len(subset) else np.nan)
            row[f"test_{execution}_maxdd_mean"] = (
                float(subset.maximum_drawdown.mean()) if len(subset) else np.nan)
            row[f"test_{execution}_turnover_mean"] = (
                float(subset.average_turnover.mean()) if len(subset) else np.nan)
        available = [name for name in executions
                     if f"validation_{name}_objective_mean" in row
                     and np.isfinite(row[f"validation_{name}_objective_mean"])]
        if not available:
            continue
        selected = max(available, key=lambda name: row[
            f"validation_{name}_objective_mean"])
        row["validation_selected_execution"] = selected
        selection.append(row)
    selection_frame = pd.DataFrame(selection)
    selection_frame.to_csv(output / "validation_selection.csv", index=False)

    deployment = None
    if selection:
        selected_rows = [row for row in selection
                         if row["validation_selected_execution"] is not None]
        if selected_rows:
            deployment = max(selected_rows, key=lambda row: row[
                f"validation_{row['validation_selected_execution']}_objective_mean"])
            deployment = {
                "variant": deployment["variant"],
                "execution": deployment["validation_selected_execution"],
                "validation_objective_mean": deployment[
                    f"validation_{deployment['validation_selected_execution']}_objective_mean"],
                "test_annualized_return_mean": deployment[
                    f"test_{deployment['validation_selected_execution']}_annualized_return_mean"],
                "test_sharpe_mean": deployment[
                    f"test_{deployment['validation_selected_execution']}_sharpe_mean"],
                "test_cvar5_mean": deployment[
                    f"test_{deployment['validation_selected_execution']}_cvar5_mean"],
                "test_maxdd_mean": deployment[
                    f"test_{deployment['validation_selected_execution']}_maxdd_mean"],
                "note": "selection uses validation only; test is reported, not used",
            }
    (output / "deployment_selection.json").write_text(
        json.dumps(deployment, indent=2) + "\n")
    (output / "config.json").write_text(json.dumps(vars(options), indent=2) + "\n")

    print(selection_frame.to_string(index=False), flush=True)
    print("DEPLOYMENT", json.dumps(deployment), flush=True)


if __name__ == "__main__":
    main()

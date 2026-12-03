"""Verify and publish compact, reviewable results from nine independent folds."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fold_data import resolve_data


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"Direct V3 BC": "On-policy Direct V3 BC"}
COPY = (
    "manifest.json", "conditional_config.json", "conditional_eval.csv",
    "conditional_eval_summary.csv", "independent_replay_eval.csv",
    "baseline_eval.csv", "baseline_eval_summary.csv",
    "conditional_training_history.csv", "conditional_candidate_rewards.csv",
    "conditional_candidate_reward_summary.csv", "conditional_gate_action_rates.csv",
    "conditional_gate_action_differences.csv", "conditional_gate_validation_metrics.csv",
    "market_training_history.csv", "direct_v3_bc_history.csv",
    "on_policy_bc_history.csv",
)


def same_daily(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for column in a:
        if pd.api.types.is_numeric_dtype(a[column]):
            if not np.allclose(a[column], b[column], rtol=1e-5, atol=1e-7, equal_nan=True):
                return False
        elif list(a[column].astype(str)) != list(b[column].astype(str)):
            return False
    return True


def check_dates(data: pd.DataFrame, expected: set[str], label: str) -> None:
    if "method" not in data or "date" not in data:
        raise ValueError(f"{label}: missing method/date")
    for method, group in data.groupby("method"):
        actual = list(group.date.astype(str).str[:10])
        if len(actual) != 252 or len(set(actual)) != 252 or set(actual) != expected:
            raise ValueError(f"{label}: {method} does not have every test date once")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/independent")
    parser.add_argument("--out", type=Path, default=ROOT / "results/independent")
    args = parser.parse_args()
    rows, manifests, checks = [], [], []
    sampling_rows, sampling_patterns = [], []
    copies = []
    for fold in range(9):
        candidates = []
        for path in (args.runs / f"fold{fold:02d}").glob("*/manifest.json"):
            item = json.loads(path.read_text())
            if item.get("status") == "complete" and not item.get("smoke"):
                candidates.append((path.parent, item))
        if len(candidates) != 1:
            raise ValueError(f"fold {fold:02d}: expected one complete full run, found {len(candidates)}")
        run, item = candidates[0]
        if item["fold"] != fold or item["train_days"] != 2016 or item["test_days"] != 252:
            raise ValueError(f"fold {fold:02d}: manifest split mismatch")
        if len(item["stages"]) != 8 or any(stage.get("status") != "complete" for stage in item["stages"]):
            raise ValueError(f"fold {fold:02d}: incomplete stage")
        split = item["splits"]
        if split["test"]["start"] != split["validation"]["end_exclusive"]:
            raise ValueError(f"fold {fold:02d}: split boundary mismatch")
        raw_dates = pd.read_csv(resolve_data(run), usecols=["date"]).date.astype(str).str[:10]
        start, end = split["test"]["start"], split["test"]["end_exclusive"]
        expected = set(raw_dates.iloc[start:end])
        if end - start != 252 or len(expected) != 252 or raw_dates.iloc[start] != split["test"]["first_date"] or raw_dates.iloc[end-1] != split["test"]["last_date"]:
            raise ValueError(f"fold {fold:02d}: manifest test dates mismatch")
        cond = pd.read_csv(run / "conditional_eval.csv")
        replay = pd.read_csv(run / "independent_replay_eval.csv")
        baseline = pd.read_csv(run / "baseline_eval.csv")
        check_dates(cond, expected, "conditional")
        check_dates(replay, expected, "replay")
        check_dates(baseline, expected, "baseline")
        if not same_daily(cond, replay):
            raise ValueError(f"fold {fold:02d}: independent replay mismatch")
        bc = baseline[baseline.method == "Direct V3 BC"].reset_index(drop=True)
        nft = baseline[baseline.method == "Direct V3 NFT"].reset_index(drop=True)
        if len(bc) != 252 or len(nft) != 252:
            raise ValueError(f"fold {fold:02d}: missing Direct V3 daily evidence")
        for column in ("gross_return", "net_return", "turnover", "transaction_cost", "max_weight", "hhi"):
            if not np.allclose(bc[column], nft[column], rtol=1e-8, atol=1e-10):
                raise ValueError(f"fold {fold:02d}: Direct V3 BC/NFT differ in {column}")
        config = json.loads((run / "conditional_config.json").read_text())
        if Path(config["controller"]).name != "on_policy_bc.pt" or not (run / "on_policy_bc.pt").is_file():
            raise ValueError(f"fold {fold:02d}: conditional controller is not fold-local on-policy BC")
        baseline_config = json.loads((run / "baseline_eval_config.json").read_text())
        if Path(baseline_config["controller"]).name != "on_policy_bc.pt":
            raise ValueError(f"fold {fold:02d}: baseline controller is not on-policy BC")
        controller = torch.load(run / "on_policy_bc.pt", map_location="cpu", weights_only=False)
        if controller.get("selected_nft_iteration") != 0 or any(
            not torch.equal(controller["residual_bc"][key], controller["residual_nft"][key])
            for key in controller["residual_bc"]):
            raise ValueError(f"fold {fold:02d}: Direct V3 BC/NFT weights differ")
        reward = pd.read_csv(run / "conditional_candidate_rewards.csv")
        if reward.empty or reward.state_index.min() < 0 or (reward.state_index + int(config["branch_days"])).max() > 2016:
            raise ValueError(f"fold {fold:02d}: NFT branch exits training dates")
        for source in ("conditional_eval_summary.csv", "baseline_eval_summary.csv"):
            table = pd.read_csv(run / source)
            if table.method.duplicated().any() or not table.days.eq(252).all():
                raise ValueError(f"fold {fold:02d}: summary methods or day counts invalid")
            for _, record in table.iterrows():
                if record.method == "Direct V3 NFT":
                    continue
                row = record.to_dict()
                row["source_method"] = row["method"]
                row["method"] = LABELS.get(row["method"], row["method"])
                row["fold"] = fold
                row["source"] = source
                rows.append(row)
        manifests.append({"fold": fold, "run_id": item["run_id"], "run": str(run),
                          "test_first_date": split["test"]["first_date"],
                          "test_last_date": split["test"]["last_date"],
                          "source_sha256": item["source_sha256"].get("scripts/train_conditional_fold.py"),
                          "data_sha256": item["data_sha256"]})
        checks.append({"fold": fold, "conditional_rows": len(cond), "replay_exact": True,
                       "baseline_rows": len(baseline), "direct_v3_bc_nft_daily_equal": True,
                       "direct_v3_bc_nft_weights_equal": True,
                       "nft_branches": len(reward), "nft_max_training_index_exclusive": int((reward.state_index + int(config["branch_days"])).max())})
        seed_detail = run / "seed_comparison.csv"
        seed_summary = run / "seed_comparison_summary.csv"
        if seed_detail.is_file() and seed_summary.is_file():
            detail = pd.read_csv(seed_detail)
            supplementary = pd.read_csv(seed_summary)
            pattern = sorted((str(arm), str(mode), tuple(sorted(group.seed_offset.astype(int))))
                             for (arm, mode), group in detail.groupby(["arm", "mode"]))
            sampling_patterns.append((fold, pattern))
            for _, record in supplementary.iterrows():
                row = record.to_dict()
                row.update({"fold_index": fold, "run_id": item["run_id"],
                            "source": str(seed_summary.relative_to(args.runs))})
                sampling_rows.append(row)
            checks[-1]["sampling_seed_rows"] = len(detail)
            checks[-1]["sampling_modes"] = sorted(detail["mode"].unique().tolist())
            checks[-1]["sampling_seed_offsets"] = sorted(detail.seed_offset.astype(int).unique().tolist())
        else:
            checks[-1]["sampling_seed_files"] = "missing or incomplete"
        copies.append((fold, run))
    args.out.mkdir(parents=True, exist_ok=True)
    for fold, run in copies:
        destination = args.out / f"fold{fold:02d}"
        destination.mkdir(parents=True, exist_ok=True)
        for name in COPY:
            source = run / name
            if source.is_file():
                shutil.copy2(source, destination / name)
        supplementary_dir = destination / "sampling_seeds"
        for name in ("seed_comparison.csv", "seed_comparison_summary.csv"):
            source = run / name
            if source.is_file():
                supplementary_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, supplementary_dir / name)
        if (run / "seed_comparison.csv").is_file() and (run / "seed_comparison_summary.csv").is_file():
            detail = pd.read_csv(run / "seed_comparison.csv")
            (supplementary_dir / "configuration.json").write_text(json.dumps({
                "source": "observed seed_comparison.csv; original CLI configuration was not saved",
                "trained_checkpoint": "same fold-local fixed checkpoints as conditional evaluation",
                "modes": sorted(detail["mode"].unique().tolist()),
                "arms": sorted(detail["arm"].unique().tolist()),
                "seed_offsets": sorted(detail.seed_offset.astype(int).unique().tolist()),
                "seeds": sorted(detail.seed.astype(int).unique().tolist()),
                "training_seeds": False,
            }, indent=2) + "\n")
    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(args.out / "summary_by_fold.csv", index=False)
    numeric = [column for column in by_fold.select_dtypes(include="number") if column not in ("fold", "days")]
    means = by_fold.groupby("method", sort=False)[numeric].mean().reset_index()
    means.insert(1, "folds", 9)
    means.insert(2, "aggregation", "arithmetic mean of nine fold metrics")
    means.to_csv(args.out / "summary_mean.csv", index=False)
    pd.DataFrame(manifests).to_csv(args.out / "fold_manifest.csv", index=False)
    if sampling_rows:
        pd.DataFrame(sampling_rows).to_csv(args.out / "supplementary_sampling_seeds.csv", index=False)
    sampling_consistent = (len(sampling_patterns) == 9 and
                           all(pattern == sampling_patterns[0][1] for _, pattern in sampling_patterns))
    (args.out / "verification.json").write_text(json.dumps({
        "folds": checks, "label_mapping": LABELS,
        "excluded_duplicate": "Direct V3 NFT: NFT iterations=0, daily BC/NFT outputs identical",
        "mean_definition": "arithmetic mean of nine fold metrics, not pooled-date CAGR",
        "sampling_seeds": {"interpretation": "fixed trained checkpoints; sampling seeds are not independent training seeds",
                           "available_folds": [fold for fold, _ in sampling_patterns],
                           "arm_mode_seed_coverage_consistent": sampling_consistent,
                           "configuration_source": "observed seed detail CSV and evaluator defaults; no separate seed CLI config was saved"},
    }, indent=2) + "\n")
    print(f"verified_folds=9 methods={by_fold.method.nunique()} rows={len(by_fold)} output={args.out}")


if __name__ == "__main__":
    main()

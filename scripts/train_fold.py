"""Train one independent ETF10 fold from raw data. No checkpoint reuse."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/etf10_daily_returns.csv"
SEED = 20261130


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stages(fold: int, run: Path, smoke: bool, device: str) -> list[tuple[str, list[str]]]:
    train_start = 60 + 252 * fold
    train_days, val_days, test_days = (64, 32, 20) if smoke else (2016, 252, 252)
    train_end = train_start + train_days
    test_start = train_end + val_days
    market, scenarios, teacher = (run / name for name in ("market.pt", "scenarios.npz", "teacher.npz"))
    bc, closed = run / "direct_v3_bc.pt", run / "on_policy_bc.pt"
    common = ["--data", str(DATA)]
    return [
        ("market", ["-m", "fintailflow.training", *common, "--encoder", "tcn", "--window", "60", "--horizon", "5", "--epochs", "2" if smoke else "40", "--patience", "8", "--train-start-index", str(train_start), "--train-end-index", str(train_end), "--validation-end-index", str(test_start), "--seed", str(SEED), "--device", device, "--out", str(market)]),
        ("scenarios", ["-m", "fintailflow.experiments.generate_etf_scenarios", *common, "--checkpoint", str(market), "--training-days", str(train_days), "--validation-days", str(val_days), "--test-days", str(test_days), "--scenarios", "128", "--steps", "2" if smoke else "20", "--seed", str(SEED), "--device", device, "--out", str(scenarios)]),
        ("teacher", ["-m", "fintailflow.experiments.ewma_teacher", *common, "--checkpoint", str(market), "--scenario-cache", str(scenarios), "--decay", ".94", "--turnover-limit", ".05", "--momentum-weight", "0", "--out", str(teacher)]),
        ("direct_v3_bc", ["-m", "fintailflow.experiments.closed_loop_residual_nft", *common, "--checkpoint", str(market), "--scenario-cache", str(scenarios), "--teacher-cache", str(teacher), "--training-days", str(train_days), "--validation-days", str(val_days), "--proposal-scenarios", "64", "--scoring-scenarios", "64", "--residual-architecture", "direct_v3", "--direct-risk-features", "--ood-bc-augmentation", "--gate-mode", "none", "--latent-mode", "plan", "--nft-iterations", "0", "--residual-epochs", "2" if smoke else "300", "--residual-patience", "30", "--seed", str(SEED), "--device", device, "--out", str(bc)]),
        ("on_policy_bc", ["-m", "fintailflow.experiments.train_on_policy_bc", *common, "--market-checkpoint", str(market), "--scenario-cache", str(scenarios), "--controller", str(bc), "--training-days", str(train_days), "--validation-days", str(val_days), "--epochs", "1" if smoke else "3", "--weight-loss", "1", "--turnover-loss", ".1", "--seed", str(SEED), "--device", device, "--out", str(closed)]),
        ("conditional", ["scripts/train_conditional_fold.py", *common, "--market", str(market), "--scenario-cache", str(scenarios), "--controller", str(closed), "--out-dir", str(run), "--prefix", "conditional", "--train-start", str(train_start), "--train-days", str(train_days), "--val-start", str(train_end), "--test-start", str(test_start), "--test-days", str(test_days), "--proposal-scenarios", "64", "--scoring-scenarios", "64", "--seed", "20261201", "--device", device, *(["--smoke"] if smoke else [])]),
        ("independent_replay", ["scripts/evaluate_fold.py", str(run), "--device", device]),
        ("baseline", ["-m", "fintailflow.experiments.closed_loop_evaluate", *common, "--market-checkpoint", str(market), "--scenario-cache", str(scenarios), "--controller", str(closed), "--test-offset", "0", "--test-days", str(test_days), "--proposal-scenarios", "64", "--scoring-scenarios", "64", "--gate-mode", "none", "--latent-mode", "plan", "--seed", str(SEED), "--device", device, "--out", str(run / "baseline_eval.csv")]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=range(9), metavar="FOLD")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    run_id = args.run_id or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                             + "-" + uuid.uuid4().hex[:8])
    if not run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("run-id must contain only letters, digits, hyphens, and underscores")
    run = ROOT / "runs/independent" / f"fold{args.fold:02d}" / run_id
    commands = stages(args.fold, run, args.smoke, args.device)
    train_start = 60 + 252 * args.fold
    train_days, validation_days, test_days = (64, 32, 20) if args.smoke else (2016, 252, 252)
    boundaries = [train_start, train_start + train_days,
                  train_start + train_days + validation_days,
                  train_start + train_days + validation_days + test_days]
    dates = pd.read_csv(DATA, usecols=["date"])["date"]
    if boundaries[-1] > len(dates):
        parser.error("fold test dates extend past input data")
    source_hashes = {str(path.relative_to(ROOT)): sha256(path)
                     for tree in (ROOT / "src", ROOT / "scripts")
                     for path in tree.rglob("*.py")}
    manifest = {"fold": args.fold, "run_id": run_id, "smoke": args.smoke,
                "protocol_version": "independent-fold-v2",
                "seed": SEED, "data": str(DATA), "data_sha256": sha256(DATA),
                "source_sha256": source_hashes,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "status": "planned" if args.dry_run else "running",
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "splits": {name: {"start": start, "end_exclusive": end,
                                  "first_date": str(dates.iloc[start]),
                                  "last_date": str(dates.iloc[end - 1])}
                           for name, start, end in zip(
                               ("train", "validation", "test"), boundaries[:-1], boundaries[1:])},
                "runtime": {"python": sys.version, "torch": torch.__version__,
                            "torch_cuda": torch.version.cuda,
                            "cudnn": torch.backends.cudnn.version(),
                            "deterministic_algorithms": True,
                            "cudnn_benchmark": False,
                            "cudnn_deterministic": True,
                            "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                "train_start": 60 + 252 * args.fold,
                "train_days": 64 if args.smoke else 2016,
                "validation_days": 32 if args.smoke else 252,
                "test_days": 20 if args.smoke else 252,
                "stages": [{"name": name, "seed": 20261201 if name in ("conditional", "independent_replay") else SEED,
                            "argv": [sys.executable, *argv]} for name, argv in commands]}
    if args.dry_run:
        print(json.dumps(manifest, indent=2)); return
    run.mkdir(parents=True, exist_ok=False)
    (run / "sitecustomize.py").write_text(
        "import torch\n"
        "torch.use_deterministic_algorithms(True)\n"
        "torch.backends.cudnn.benchmark = False\n"
        "torch.backends.cudnn.deterministic = True\n")
    manifest_path = run / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(run) + os.pathsep + str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = str(SEED)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for stage in manifest["stages"]:
        print(f"stage={stage['name']} run={run}", flush=True)
        with (run / f"{stage['name']}.log").open("w") as log:
            result = subprocess.run(stage["argv"], cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            stage["status"] = "failed"
            stage["returncode"] = result.returncode
            manifest["status"] = "failed"
            manifest["ended_at"] = datetime.now(timezone.utc).isoformat()
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            raise SystemExit(f"stage {stage['name']} failed ({result.returncode}); see {run / (stage['name'] + '.log')}")
        stage["completed"] = True
        stage["status"] = "complete"
        if stage["name"] == "baseline":
            baseline = pd.read_csv(run / "baseline_eval.csv")
            expected_dates = set(dates.iloc[boundaries[2]:boundaries[3]].astype(str).str[:10])
            if any(set(group["date"].astype(str).str[:10]) != expected_dates
                   for _, group in baseline.groupby("method")):
                stage["status"] = manifest["status"] = "failed"
                stage["error"] = "baseline date coverage mismatch"
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                raise ValueError(stage["error"])
        stage["outputs"] = {str(path.relative_to(run)): sha256(path) for path in run.rglob("*") if path.is_file() and path not in (manifest_path,)}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["status"] = "complete"
    manifest["ended_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"completed={run}")


if __name__ == "__main__":
    main()

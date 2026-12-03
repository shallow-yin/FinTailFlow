"""Generate dated H=5 scenario panels for the adjusted ETF10 universe."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data import load_ff10
from ..models import VectorField
from .policy_compare import sample_scenario_panel
from .scenario_alignment import check_range


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/etf10_daily_returns.csv")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training-days", type=int, default=3200)
    parser.add_argument("--validation-days", type=int, default=500)
    parser.add_argument("--test-days", type=int, default=700)
    parser.add_argument("--scenarios", type=int, default=128)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise ValueError(f"scenario cache exists: {output}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data))
    expected = ["SPY", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "GLD", "DBC", "BIL"]
    if checkpoint["cols"] != expected:
        raise ValueError("market checkpoint asset order differs from ETF10")
    raw = frame[expected].to_numpy(np.float32)
    val_end = int(checkpoint["val_end"])
    start = val_end - args.training_days - args.validation_days
    if start < int(checkpoint["L"]):
        raise ValueError("policy training begins before MarketFlow lookback is available")
    check_range(start, args.training_days + args.validation_days, len(raw))
    check_range(val_end, args.test_days, len(raw))
    model = VectorField(int(checkpoint["L"]) * 10, int(checkpoint["horizon"]) * 10,
                        encoder=checkpoint["encoder"], window=int(checkpoint["L"]), assets=10)
    device = torch.device(args.device)
    model.to(device).eval()
    model.load_state_dict(checkpoint["model"])
    mean, scale = checkpoint["mu"].numpy(), checkpoint["sd"].numpy()
    standardized = (raw - mean) / scale
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    train_indices = np.arange(start, val_end)
    test_indices = np.arange(val_end, val_end + args.test_days)
    _, all_paths = sample_scenario_panel(model, standardized, train_indices, mean, scale,
        int(checkpoint["L"]), int(checkpoint["horizon"]), 10, args.scenarios,
        args.steps, args.batch_size, device)
    _, test_paths = sample_scenario_panel(model, standardized, test_indices, mean, scale,
        int(checkpoint["L"]), int(checkpoint["horizon"]), 10, args.scenarios,
        args.steps, args.batch_size, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, all_paths=all_paths, test_paths=test_paths,
        all_indices=train_indices, test_indices=test_indices,
        all_dates=frame.date.iloc[train_indices].dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        test_dates=frame.date.iloc[test_indices].dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        asset_columns=np.asarray(expected, dtype=str))
    print(f"saved={output} train={frame.date.iloc[start].date()}..{frame.date.iloc[val_end-1].date()} "
          f"test={frame.date.iloc[val_end].date()}..{frame.date.iloc[val_end+args.test_days-1].date()}", flush=True)


if __name__ == "__main__":
    main()

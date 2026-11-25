"""Stable command-line entry points; notebooks should call package APIs instead."""
import argparse
from pathlib import Path
from .config import DataConfig
from .data import chronological_splits, download_ff10

def prepare():
    config = DataConfig()
    parser = argparse.ArgumentParser(description="Download and clean official FF10 daily returns")
    parser.add_argument("--out", type=Path, default=config.path)
    args = parser.parse_args()
    frame = download_ff10(args.out)
    train, validation, test = chronological_splits(frame, config)
    print(f"Wrote {args.out} ({len(frame)} rows)")
    print(f"Train={len(train)}, validation={len(validation)}, test={len(test)}")

def train():
    from .training import main
    main()

def evaluate():
    from .evaluation.backtest import main
    main()

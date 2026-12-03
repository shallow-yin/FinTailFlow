"""Resolve released fold data and verify it matches the training manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_data(run: Path, override: Path | None = None) -> Path:
    manifest = json.loads((run / "manifest.json").read_text())
    candidates = ([override] if override is not None else [
        ROOT / "data/etf10_daily_returns.csv", Path(manifest["data"])])
    for candidate in candidates:
        if candidate is None or not candidate.is_file():
            continue
        digest = hashlib.sha256()
        with candidate.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != manifest["data_sha256"]:
            raise ValueError(f"dataset hash differs from fold manifest: {candidate}")
        return candidate
    raise FileNotFoundError("fold dataset unavailable; provide --data with the original ETF10 CSV")

"""Fama-French 10 Industry daily data access and time-series preparation."""
from __future__ import annotations
import io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_Daily_CSV.zip"
INDUSTRIES = ["NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm", "Shops", "Hlth", "Utils", "Other"]

def download_ff10(destination: Path) -> pd.DataFrame:
    response = requests.get(URL, timeout=60, headers={"User-Agent": "FinTailFlow/0.1"})
    response.raise_for_status()
    frame = _parse_zip(response.content)
    destination.parent.mkdir(parents=True, exist_ok=True); frame.to_csv(destination, index=False)
    return frame

def _parse_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    start = next(i for i, line in enumerate(lines) if line[:8].isdigit())
    rows = []
    for line in lines[start:]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 11 and len(parts[0]) == 8 and parts[0].isdigit(): rows.append(parts[:11])
        elif rows and not line.strip(): break
    frame = pd.DataFrame(rows, columns=["date", *INDUSTRIES]); frame.date = pd.to_datetime(frame.date, format="%Y%m%d")
    for col in INDUSTRIES: frame[col] = pd.to_numeric(frame[col], errors="coerce") / 100.0
    return frame.replace([np.inf, -np.inf], np.nan).dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)

def load_ff10(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

def chronological_splits(frame: pd.DataFrame, config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(frame); first = int(n * config.train_fraction); second = int(n * (config.train_fraction + config.validation_fraction))
    return frame.iloc[:first].copy(), frame.iloc[first:second].copy(), frame.iloc[second:].copy()

def make_windows(values: np.ndarray, window: int = 60) -> tuple[np.ndarray, np.ndarray]:
    return np.stack([values[i-window:i] for i in range(window, len(values))]), np.stack([values[i] for i in range(window, len(values))])

def make_horizon_windows(values: np.ndarray, window: int = 60, horizon: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return past windows and contiguous future paths without shuffling time."""
    stop = len(values) - horizon + 1
    return (np.stack([values[i-window:i] for i in range(window, stop)]),
            np.stack([values[i:i+horizon] for i in range(window, stop)]))

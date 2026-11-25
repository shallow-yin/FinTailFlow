"""Download and prepare daily Fama-French 10 Industry portfolios."""
from __future__ import annotations
import io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_Daily_CSV.zip"
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "ff10_daily.csv"

def download() -> bytes:
    r = requests.get(URL, timeout=60, headers={"User-Agent": "FinTailFlow/0.1"})
    r.raise_for_status(); return r.content

def parse(raw: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw)); name = z.namelist()[0]
    text = z.read(name).decode("latin1").splitlines()
    # Locate the first line whose first field is an 8-digit date.
    start = next(i for i, line in enumerate(text) if line[:8].isdigit())
    rows = []
    for line in text[start:]:
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 11 and parts[0].isdigit() and len(parts[0]) == 8:
            rows.append(parts[:11])
        elif rows and not line.strip():
            break
    cols = ["date", "NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm", "Shops", "Hlth", "Utils", "Other"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df.date, format="%Y%m%d")
    for c in cols[1:]: df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
    return df.dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)

def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    df = parse(download()); df.to_csv(OUT, index=False)
    n = len(df); a, b = int(.7*n), int(.85*n)
    print(f"wrote {OUT} ({n} rows); chronological splits: train={a}, val={b-a}, test={n-b}")

if __name__ == "__main__": main()

"""Build the strict ETF10 panel from a published adjusted-close mirror."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


TICKERS = ["SPY", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "GLD", "DBC", "BIL"]
SOURCE = "https://github.com/manisahni/marketdata/blob/main/daily_adjclose_wide.csv"


def main() -> None:
    source = Path("artifacts/daily_adjclose_wide_source.csv")
    raw = pd.read_csv(source, parse_dates=["Date"]).set_index("Date").sort_index()
    missing_columns = sorted(set(TICKERS) - set(raw.columns))
    if missing_columns:
        raise RuntimeError(f"source lacks requested assets: {missing_columns}")
    # Published integrity anchors from the mirror README.
    if round(float(raw.loc["2020-03-16", "^VIX"]), 2) != 82.69:
        raise RuntimeError("source integrity anchor failed for 2020 VIX")
    if round(float(raw.loc["2018-02-05", "^VIX"]), 2) != 37.32:
        raise RuntimeError("source integrity anchor failed for 2018 VIX")
    requested = raw.loc["2007-06-01":, TICKERS]
    prices = requested.dropna(how="any")
    if prices.shape[1] != 10 or list(prices.columns) != TICKERS:
        raise RuntimeError("ETF panel is not exactly the requested 10 dimensions")
    if prices.index.min() > pd.Timestamp("2007-06-30"):
        raise RuntimeError("common adjusted-price panel does not begin in June 2007")
    returns = prices.pct_change(fill_method=None).dropna()
    if not np.isfinite(prices.to_numpy()).all() or not np.isfinite(returns.to_numpy()).all():
        raise RuntimeError("aligned panel contains non-finite values")
    bil_checks = {}
    for year in (2023, 2024):
        bil = prices.loc[prices.index.year == year, "BIL"]
        annualized = float((bil.iloc[-1] / bil.iloc[0]) ** (252 / (len(bil) - 1)) - 1)
        bil_checks[str(year)] = {"observations": len(bil), "annualized_total_return": annualized}
        if not .035 <= annualized <= .070:
            raise RuntimeError(f"BIL {year} return {annualized:.2%} is not near 5%")
    output = Path("data"); output.mkdir(exist_ok=True)
    prices.rename_axis("date").reset_index().to_csv(
        output / "etf10_adjusted_close.csv", index=False, date_format="%Y-%m-%d")
    returns.rename_axis("date").reset_index().to_csv(
        output / "etf10_daily_returns.csv", index=False, date_format="%Y-%m-%d")
    metadata = {
        "source": SOURCE,
        "source_claim": "dividend/split adjusted Close produced with yfinance auto_adjust=True",
        "tickers": TICKERS, "dimensions": 10,
        "alignment": "intersection of non-missing dates across all 10 ETFs",
        "price_start": prices.index.min().date().isoformat(),
        "price_end": prices.index.max().date().isoformat(),
        "price_rows": len(prices), "return_rows": len(returns),
        "bil_adjustment_check": bil_checks,
        "integrity_checks": {"VIX_2020-03-16": 82.69, "VIX_2018-02-05": 37.32},
    }
    (output / "etf10_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

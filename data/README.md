# ETF10 data

The current panel contains 4,835 daily simple-return rows and 4,836 adjusted-price rows, beginning in June 2007. Each published fold records the input return-file SHA256 in [provenance.json](../results/published/provenance.json). The build script also writes dataset metadata locally.

## Source and preparation

The archived source is [marketdata/daily_adjclose_wide.csv](https://github.com/manisahni/marketdata/blob/main/daily_adjclose_wide.csv). Its publisher describes prices as adjusted with `yfinance auto_adjust=True`; the original metadata records that as a source claim, not independent verification.

Place the source snapshot at `artifacts/daily_adjclose_wide_source.csv` (create the directory first), and run:

```bash
python build_etf10_from_adjusted.py
```

Preparation checks the VIX integrity anchors, intersects non-missing ETF dates, preserves asset order, and computes simple returns with `pct_change(fill_method=None)`. A newly downloaded upstream file may differ from the archived snapshot; verify its SHA before claiming exact reproduction.

## Storage

- `raw/`: original adjusted-price snapshot.
- `processed/`: aligned prices, returns and metadata.
- `cache/`: historical scenarios and teacher banks.
- New independent runs store fitted caches inside their own fold/run directory.

Raw and processed data are not included in the Git source repository. Source attribution and reconstruction instructions are provided instead. All model/scenario fitting uses the current fold's training interval; a shared read-only input dataset does not mean shared learned artifacts.

## Date contract

For fold `f` (0 through 8): `train_start = 60 + 252*f`, train length 2016, validation length 252, test length 252. Indices are zero-based and interval ends are exclusive. Histories preceding a prediction date are allowed; future realized returns are never inference inputs. Complete NFT branches must end before `train_end`.

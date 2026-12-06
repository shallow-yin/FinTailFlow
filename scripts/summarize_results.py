"""Recompute the published model-vs-equal-weight summary from compact evidence."""
from pathlib import Path
import argparse
import csv
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("annualized_net_return", "sharpe", "maximum_drawdown", "average_turnover")

def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/published")
    args = parser.parse_args()
    seeds = read(args.results / "per_seed.csv")
    folds = read(args.results / "per_fold.csv")
    if len(seeds) != 45 or len(folds) != 18:
        raise ValueError("expected nine folds, five model sampling seeds, and two methods")
    for fold in range(9):
        sample = [r for r in seeds if int(r["fold"]) == fold]
        if len(sample) != 5 or {int(r["seed_offset"]) for r in sample} != set(range(5)):
            raise ValueError(f"fold {fold}: sampling seed coverage differs")
        model = [r for r in folds if int(r["fold"]) == fold and r["method"] == "FinTailFlow"]
        equal = [r for r in folds if int(r["fold"]) == fold and r["method"] == "Equal Weight"]
        if len(model) != 1 or len(equal) != 1:
            raise ValueError(f"fold {fold}: missing or duplicate method")
        if any(abs(mean(float(r[k]) for r in sample) - float(model[0][k])) > 1e-12 for k in METRICS):
            raise ValueError(f"fold {fold}: per-fold model mean differs from seed evidence")
    rows = [dict(method=m, **{k: mean(float(r[k]) for r in folds if r["method"] == m)
                             for k in METRICS}) for m in ("FinTailFlow", "Equal Weight")]
    with (args.results / "summary.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["method", *METRICS])
        writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(f"{row['method']}: net={row['annualized_net_return']:.2%}, "
              f"Sharpe={row['sharpe']:.3f}, MDD={row['maximum_drawdown']:.2%}, "
              f"turnover={row['average_turnover']:.2%}")

if __name__ == "__main__":
    main()

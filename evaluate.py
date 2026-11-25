"""Compatibility wrapper; use ``uv run fintailflow-evaluate`` for new work."""
from fintailflow.evaluation.backtest import main

if __name__ == "__main__":
    main()

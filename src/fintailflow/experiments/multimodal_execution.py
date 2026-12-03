"""Execution-time candidate selection for a multi-modal policy flow.

The trained flow can generate several portfolio modes from different initial
noise.  Deployment still has to choose one target.  This module implements the
three pre-registered rules:

* ``mean``   - average every candidate (the historical C-pre mean execution);
* ``random`` - execute one uniformly chosen candidate;
* ``best``   - evaluate each candidate with the existing scenario utility and
  execute the highest one.  This is selection, not a new trained network.

All rules use only information available at the decision date.  The utility is
the same five-day scenario utility used by the teacher generator and the gate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .closed_loop import schedule_utility

__all__ = ["ExecutionChoice", "select_candidate"]


@dataclass(frozen=True)
class ExecutionChoice:
    plan: np.ndarray
    index: int
    diagnostics: dict[str, float] = field(default_factory=dict)


def _candidate_utilities(
    candidates: np.ndarray,
    scoring_paths: np.ndarray,
    holdings: np.ndarray,
    count: int,
    *,
    transaction_cost: float,
    eta: float,
    alpha: float,
    risk_weight: float,
) -> np.ndarray:
    paths = np.asarray(scoring_paths, dtype=float)[:, :count]
    result = np.empty(len(candidates), dtype=float)
    for index, candidate in enumerate(candidates):
        result[index] = schedule_utility(
            paths, np.asarray(candidate, dtype=float)[:count],
            np.asarray(holdings, dtype=float),
            transaction_cost=transaction_cost, eta=eta, alpha=alpha,
            risk_weight=risk_weight,
        )
    return result


def select_candidate(
    candidates: np.ndarray,
    mode: str,
    scoring_paths: np.ndarray,
    holdings: np.ndarray,
    mask: np.ndarray,
    *,
    transaction_cost: float,
    eta: float,
    alpha: float = 0.05,
    risk_weight: float = 0.10,
    rng: np.random.Generator | None = None,
) -> ExecutionChoice:
    """Choose one padded ``[H, A]`` plan from ``[K, H, A]`` candidates."""
    candidates = np.asarray(candidates, dtype=float)
    if candidates.ndim != 3:
        raise ValueError("candidates must have shape [K, horizon, assets]")
    if mode not in {"mean", "random", "best"}:
        raise ValueError("mode must be 'mean', 'random' or 'best'")
    mask = np.asarray(mask, dtype=float)
    count = int(mask.sum())
    if count < 1:
        raise ValueError("a live plan needs at least one valid row")
    diagnostics: dict[str, float] = {
        "candidate_count": float(len(candidates)),
        "valid_rows": float(count),
    }
    if mode == "mean":
        plan = candidates.mean(axis=0)
        index = -1
        utility = schedule_utility(
            np.asarray(scoring_paths, dtype=float)[:, :count], plan[:count],
            np.asarray(holdings, dtype=float), transaction_cost=transaction_cost,
            eta=eta, alpha=alpha, risk_weight=risk_weight,
        )
        diagnostics.update(selected_index=-1.0, selected_utility=float(utility))
        return ExecutionChoice(plan=plan, index=index, diagnostics=diagnostics)

    if mode == "random":
        if rng is None:
            rng = np.random.default_rng()
        index = int(rng.integers(0, len(candidates)))
        plan = candidates[index]
    else:
        utilities = _candidate_utilities(
            candidates, scoring_paths, holdings, count,
            transaction_cost=transaction_cost, eta=eta, alpha=alpha,
            risk_weight=risk_weight,
        )
        index = int(np.argmax(utilities))
        plan = candidates[index]
        diagnostics.update(
            best_utility=float(utilities[index]),
            mean_candidate_utility=float(utilities.mean()),
            candidate_utility_std=float(utilities.std(ddof=1)) if len(utilities) > 1 else 0.0,
            selected_rank=1.0,
            positive_utility_fraction=float((utilities > 0).mean()),
        )

    utility = schedule_utility(
        np.asarray(scoring_paths, dtype=float)[:, :count], plan[:count],
        np.asarray(holdings, dtype=float), transaction_cost=transaction_cost,
        eta=eta, alpha=alpha, risk_weight=risk_weight,
    )
    diagnostics.update(selected_index=float(index), selected_utility=float(utility))
    return ExecutionChoice(plan=plan, index=index, diagnostics=diagnostics)

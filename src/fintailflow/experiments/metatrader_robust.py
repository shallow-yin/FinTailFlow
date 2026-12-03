"""Market perturbations and critic-free conservative scenario scores.

Inspired by MetaTrader's F1/F2 transformations and worst-case TD target.
The flow policy has no Q critic, so its conservative target is a paired
scenario-utility difference, not a TD estimate.
"""
from __future__ import annotations

import numpy as np

from .closed_loop import schedule_utility


def transform_scenarios(paths: np.ndarray, kind: str, top_fraction: float = .1) -> np.ndarray:
    """Transform only supplied forecast paths; no realized future data is used."""
    values = np.asarray(paths, dtype=np.float32)
    if values.ndim < 3 or not np.isfinite(values).all():
        raise ValueError("scenario paths must be finite with [..., horizon, assets] dimensions")
    if kind == "original":
        return values.copy()
    if kind == "shock":
        if not 0 < top_fraction <= 1:
            raise ValueError("top_fraction must lie in (0, 1]")
        result = values.copy()
        count = max(1, int(np.ceil(values.shape[-1] * top_fraction)))
        top = np.argpartition(values, -count, axis=-1)[..., -count:]
        selected = np.take_along_axis(values, top, axis=-1)
        inverted = -selected / np.maximum(1 + selected, 1e-6)
        np.put_along_axis(result, top, np.clip(inverted, -.95, 2), axis=-1)
        return result
    if kind == "reverse":
        return np.flip(values, axis=-2).copy()
    raise ValueError(f"unknown market transformation: {kind}")


def conservative_scenario_advantage(
    scoring_paths: np.ndarray, candidates: np.ndarray, reference: np.ndarray,
    holdings: np.ndarray, *, transaction_cost: float, eta: float,
    alpha: float, risk_weight: float, top_fraction: float = .1,
) -> np.ndarray:
    """Minimum paired utility improvement over original, shock, and reversal."""
    if candidates.ndim != 3 or reference.shape != candidates.shape[1:]:
        raise ValueError("candidates/reference must have [K,H,A]/[H,A] shapes")
    scores = []
    for kind in ("original", "shock", "reverse"):
        panel = transform_scenarios(scoring_paths, kind, top_fraction)
        kwargs = dict(transaction_cost=transaction_cost, eta=eta,
                      alpha=alpha, risk_weight=risk_weight)
        baseline = schedule_utility(panel, reference, holdings, **kwargs)
        scores.append([schedule_utility(panel, candidate, holdings, **kwargs) - baseline
                       for candidate in candidates])
    return np.min(np.asarray(scores, dtype=np.float32), axis=0)

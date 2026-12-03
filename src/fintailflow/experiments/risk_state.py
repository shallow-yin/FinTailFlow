"""Causal risk features for the ETF Direct Flow condition."""
from __future__ import annotations

import numpy as np


def causal_ewma_logvol(returns: np.ndarray, decay: float = .94) -> np.ndarray:
    """At row t, use only returns strictly before t."""
    raw = np.asarray(returns, dtype=np.float32)
    if raw.ndim != 2 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError("returns must be a finite [T,A] array with at least two dates")
    if not 0 < decay < 1:
        raise ValueError("decay must lie in (0, 1)")
    variance = np.full(raw.shape[1], 1e-4, dtype=np.float64)
    result = np.empty_like(raw)
    for index, daily in enumerate(raw):
        result[index] = np.clip(np.log(np.sqrt(variance) / .01), -5, 5)
        variance = decay * variance + (1 - decay) * daily.astype(np.float64) ** 2
    return result


def risk_feedback(forecast_feedback: np.ndarray, returns: np.ndarray,
                  indices: np.ndarray) -> np.ndarray:
    feedback = np.asarray(forecast_feedback, dtype=np.float32)
    indices = np.asarray(indices, dtype=np.int64)
    if feedback.shape != (len(indices), returns.shape[1]):
        raise ValueError("feedback and return asset dimensions disagree")
    return np.stack([feedback, causal_ewma_logvol(returns)[indices]], axis=-1)

"""Causal portfolio projections used by the ETF10 BC evaluation protocol."""
from __future__ import annotations

import numpy as np


def capped_simplex(weights: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w: sum(w)=1, 0<=w<=caps}."""
    values = np.asarray(weights, dtype=np.float64)
    bounds = np.asarray(caps, dtype=np.float64)
    if values.ndim != 1 or bounds.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("weights and caps must be finite one-dimensional arrays")
    if np.any(bounds <= 0) or bounds.sum() < 1 - 1e-12:
        raise ValueError("caps must permit a fully invested portfolio")
    low = float(np.min(values - bounds)) - 1
    high = float(np.max(values)) + 1
    for _ in range(80):
        middle = (low + high) / 2
        projected = np.clip(values - middle, 0, bounds)
        if projected.sum() > 1:
            low = middle
        else:
            high = middle
    result = np.clip(values - (low + high) / 2, 0, bounds)
    if abs(result.sum() - 1) > 1e-9:
        raise ArithmeticError("capped simplex projection failed")
    return result.astype(np.float32)


def causal_ewma_covariances(returns: np.ndarray, decay: float = .94) -> np.ndarray:
    """Covariance at t contains returns through t-1 only."""
    raw = np.asarray(returns, dtype=np.float64)
    if raw.ndim != 2 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError("returns must be finite [T,A] with at least two dates")
    covariance = np.eye(raw.shape[1]) * 1e-4
    output = np.empty((len(raw), raw.shape[1], raw.shape[1]), dtype=np.float64)
    for day, vector in enumerate(raw):
        output[day] = covariance
        covariance = decay * covariance + (1 - decay) * np.outer(vector, vector)
    return output


def annualized_ex_ante_volatility(weights: np.ndarray, covariance: np.ndarray) -> float:
    held = np.asarray(weights, dtype=np.float64)
    return float(np.sqrt(252 * max(0., held @ covariance @ held)))

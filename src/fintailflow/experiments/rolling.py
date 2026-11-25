"""Rolling execution utilities for a one-week MarketFlow plan.

At each decision date a five-day path is generated, only day one is used, and
the realized day-one error shifts and corrects the remaining plan. This module
keeps market forecasting separate from portfolio policy selection.
"""
from __future__ import annotations
import numpy as np


def residual_correct(plan: np.ndarray, realized_first_day: np.ndarray, gate: float = 0.5) -> np.ndarray:
    """Correct days 2..H using the first-day forecast residual.

    ``plan`` contains the forecast path including the executed first day. The
    returned path contains only the remaining H-1 days.
    """
    plan = np.asarray(plan, dtype=float)
    if plan.ndim != 2:
        raise ValueError("plan must have shape [horizon, assets]")
    if len(plan) <= 1:
        return plan[0:0]
    residual = np.asarray(realized_first_day, dtype=float) - plan[0]
    decay = gate ** np.arange(1, len(plan))[:, None]
    return plan[1:] + decay * residual


def roll_plan(plan: np.ndarray, realized_first_day: np.ndarray, gate: float = 0.5) -> np.ndarray:
    """Shift a plan after execution and apply residual correction."""
    return residual_correct(plan, realized_first_day, gate)


def equal_weight(assets: int) -> np.ndarray:
    return np.full(assets, 1.0 / assets)


def inverse_volatility_weights(scenarios: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """A transparent no-reward reference policy from generated scenarios."""
    scenarios = np.asarray(scenarios)
    vol = scenarios.reshape(-1, scenarios.shape[-1]).std(axis=0)
    inv = 1.0 / np.maximum(vol, eps)
    return inv / inv.sum()

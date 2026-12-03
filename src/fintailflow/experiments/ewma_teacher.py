"""Causal risk-budget teacher for Direct Policy Flow.

The label maximises EWMA expected net return subject to a portfolio volatility
budget and long-only box constraints.  ``--unconstrained`` keeps the historical
inverse-volatility baseline for an apples-to-apples control.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data import load_ff10
from .scenario_alignment import panel_indices
from .trajectory import execute_first_target


def ewma_target(history: np.ndarray, holdings: np.ndarray, *, decay: float = .94,
                turnover_limit: float = .05, momentum_weight: float = 0.,
                momentum_days: int = 60, variance: np.ndarray | None = None) -> np.ndarray:
    """Use returns strictly before the decision date; cap one-sided turnover."""
    if not 0 < decay < 1 or not 0 < turnover_limit <= 1:
        raise ValueError("decay and turnover_limit must be in (0, 1]")
    if history.ndim != 2 or history.shape[1] != len(holdings):
        raise ValueError("history/holdings asset mismatch")
    if len(history) < 2:
        return np.asarray(holdings, dtype=np.float32).copy()
    if variance is None:
        variance = np.maximum(np.var(history[:min(60, len(history))], axis=0), 1e-8)
        for returns in history:
            variance = decay * variance + (1 - decay) * np.square(returns)
    scores = 1 / np.sqrt(np.maximum(variance, 1e-8))
    if momentum_weight:
        recent = history[-momentum_days:]
        momentum = np.log1p(recent).sum(axis=0)
        normalized = (momentum - momentum.mean()) / (momentum.std() + 1e-8)
        scores *= np.exp(np.clip(momentum_weight * normalized, -3, 3))
    desired = scores / scores.sum()
    turnover = .5 * np.abs(desired - holdings).sum()
    fraction = min(1., turnover_limit / max(turnover, 1e-12))
    target = holdings + fraction * (desired - holdings)
    return (target / target.sum()).astype(np.float32)


def _bounded_simplex(w: np.ndarray, cap: float, bil_index: int | None,
                     bil_cap: float) -> np.ndarray:
    """Project onto long-only simplex with per-asset and BIL caps."""
    w = np.maximum(np.asarray(w, dtype=np.float64), 0.)
    w /= max(w.sum(), 1e-12)
    caps = np.full(len(w), cap, dtype=np.float64)
    if bil_index is not None:
        caps[bil_index] = min(caps[bil_index], bil_cap)
    if caps.sum() < 1 - 1e-9:
        raise ValueError("weight caps cannot contain the simplex")
    # Water filling is exact for this small ETF universe.
    for _ in range(100):
        over = w > caps
        if not over.any():
            break
        excess = float((w[over] - caps[over]).sum())
        w[over] = caps[over]
        free = ~over
        if not free.any():
            break
        w[free] += excess * w[free] / max(w[free].sum(), 1e-12)
    return (w / w.sum()).astype(np.float32)


def _bounded_simplex_subset(w: np.ndarray, cap: float, bil_index: int | None,
                            bil_cap: float, support: np.ndarray) -> np.ndarray:
    """Project onto the subset simplex with per-asset and BIL caps."""
    w = np.asarray(w, dtype=np.float64)
    support = np.asarray(support, dtype=bool)
    if support.shape != w.shape:
        raise ValueError("support must match the weight vector")
    w = np.where(support, np.maximum(w, 0.), 0.)
    if w.sum() <= 0:
        w = support.astype(np.float64)
    w = w / max(w.sum(), 1e-12)
    caps = np.where(support, float(cap), 0.)
    if bil_index is not None and support[bil_index]:
        caps[bil_index] = min(caps[bil_index], float(bil_cap))
    if caps.sum() < 1. - 1e-9:
        raise ValueError("weight caps cannot contain the subset simplex")
    for _ in range(100):
        over = w > caps + 1e-12
        if not over.any():
            break
        excess = float((w[over] - caps[over]).sum())
        w[over] = caps[over]
        free = support & ~over
        if not free.any():
            break
        w[free] += excess * w[free] / max(w[free].sum(), 1e-12)
    w[~support] = 0.
    return (w / max(w.sum(), 1e-12)).astype(np.float32)


def risk_budget_target(history: np.ndarray, holdings: np.ndarray, *, decay: float,
                       risk_budget: float, max_weight: float, bil_cap: float,
                       bil_index: int | None, cost: float, steps: int = 20,
                       moments: tuple[np.ndarray, np.ndarray] | None = None,
                       support: np.ndarray | None = None) -> np.ndarray:
    """Maximise EWMA mean return minus turnover cost under annualised vol budget.

    ``support`` optionally restricts the optimiser to a long-only asset subset
    while keeping the C-pre caps and risk budget.  A three-asset subset is
    infeasible once max weight is 30% and BIL is capped at 20%; four or five
    assets are required.
    """
    if len(history) < 2:
        return holdings.astype(np.float32, copy=True)
    if moments is None:
        mu = np.zeros(history.shape[1], dtype=np.float64)
        cov = np.cov(history[:min(60, len(history))].T, ddof=1)
        cov = np.atleast_2d(cov).astype(np.float64) + np.eye(len(holdings)) * 1e-8
        for r in history:
            mu = decay * mu + (1 - decay) * r
            cov = decay * cov + (1 - decay) * np.outer(r, r)
    else:
        mu, cov = moments
    support = None if support is None else np.asarray(support, dtype=bool)
    if support is not None and support.shape != holdings.shape:
        raise ValueError("support must match holdings")

    def project(value: np.ndarray) -> np.ndarray:
        if support is None:
            return _bounded_simplex(value, max_weight, bil_index, bil_cap).astype(np.float64)
        return _bounded_simplex_subset(
            value, max_weight, bil_index, bil_cap, support).astype(np.float64)

    daily_budget = float(risk_budget) / np.sqrt(252.)
    w = project(holdings)
    # Projected ascent on the linear net-return objective; risk is enforced by
    # radial shrinkage towards the previous holdings after every step.
    score = mu - cost * np.sign(w - holdings)
    for _ in range(steps):
        w = project(w + 0.02 * score)
        vol = float(np.sqrt(max(w @ cov @ w, 0.)))
        if vol > daily_budget and vol > 0:
            blend = min(1., daily_budget / vol)
            w = project(holdings + blend * (w - holdings))
    return w.astype(np.float32)


def risk_budget_moments(raw: np.ndarray, decay: float) -> tuple[np.ndarray, np.ndarray]:
    """Causal EWMA moments matching risk_budget_target's 60-day seed."""
    mu = np.zeros(raw.shape[1], dtype=np.float64)
    cov = np.atleast_2d(np.cov(raw[:min(60, len(raw))].T, ddof=1)).astype(np.float64)
    cov += np.eye(raw.shape[1]) * 1e-8
    means = np.empty((len(raw) + 1, raw.shape[1]), dtype=np.float64)
    covariances = np.empty((len(raw) + 1, raw.shape[1], raw.shape[1]), dtype=np.float64)
    means[0], covariances[0] = mu, cov
    for index, returns in enumerate(raw):
        mu = decay * mu + (1 - decay) * returns
        cov = decay * cov + (1 - decay) * np.outer(returns, returns)
        means[index + 1], covariances[index + 1] = mu, cov
    return means, covariances


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--scenario-cache", required=True)
    parser.add_argument("--decay", type=float, default=.94)
    parser.add_argument("--turnover-limit", type=float, default=.05)
    parser.add_argument("--momentum-weight", type=float, default=0.)
    parser.add_argument("--momentum-days", type=int, default=60)
    parser.add_argument("--cost-bps", type=float, default=10.)
    parser.add_argument("--risk-budget", type=float, default=.10,
                        help="annualised EWMA volatility budget")
    parser.add_argument("--max-weight", type=float, default=.30)
    parser.add_argument("--bil-cap", type=float, default=.20)
    parser.add_argument("--unconstrained", action="store_true",
                        help="retain the legacy EWMA inverse-volatility label")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise ValueError(f"teacher cache already exists: {output}")
    market = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = load_ff10(Path(args.data))
    raw = frame[market["cols"]].to_numpy(np.float32)
    with np.load(args.scenario_cache, allow_pickle=False) as cache:
        indices = panel_indices(cache, "all_paths", args.scenario_cache, frame, market)
    holdings = np.full(raw.shape[1], 1 / raw.shape[1], dtype=np.float32)
    bil_index = list(market["cols"]).index("BIL") if "BIL" in list(market["cols"]) else None
    variance = np.maximum(np.var(raw[:60], axis=0), 1e-8)
    variances = np.empty_like(raw)
    for index, returns in enumerate(raw):
        variances[index] = variance
        variance = args.decay * variance + (1 - args.decay) * np.square(returns)
    held_rows, plans = [], []
    for index in indices:
        held_rows.append(holdings.copy())
        if args.unconstrained:
            target = ewma_target(raw[:index], holdings, decay=args.decay,
                                 turnover_limit=args.turnover_limit,
                                 momentum_weight=args.momentum_weight,
                                 momentum_days=args.momentum_days, variance=variances[index])
        else:
            target = risk_budget_target(raw[:index], holdings, decay=args.decay,
                                        risk_budget=args.risk_budget,
                                        max_weight=args.max_weight, bil_cap=args.bil_cap,
                                        bil_index=bil_index, cost=args.cost_bps / 10_000)
        plans.append(np.repeat(target[None], int(market["horizon"]), axis=0))
        holdings = execute_first_target(holdings, target, raw[index], args.cost_bps / 10_000)[-1]
    plans = np.asarray(plans, dtype=np.float32)
    held_rows = np.asarray(held_rows, dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, all_holdings=held_rows, all_priors=np.repeat(
        held_rows[:, None], plans.shape[1], axis=1), all_targets=plans,
        all_indices=indices, all_dates=frame.date.iloc[indices].dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        cols=np.asarray(market["cols"], dtype=str),
        teacher_method="ewma_inverse_vol" if args.unconstrained else "ewma_risk_budget_net_excess_return",
        risk_budget=args.risk_budget, max_weight=args.max_weight, bil_cap=args.bil_cap,
        ewma_decay=args.decay,
        ewma_turnover_limit=args.turnover_limit,
        ewma_momentum_weight=args.momentum_weight, ewma_momentum_days=args.momentum_days)
    print(f"saved={output} dates={len(indices)} teacher_turnover_limit={args.turnover_limit}")


if __name__ == "__main__":
    main()

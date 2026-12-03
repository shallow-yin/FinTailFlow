"""Causal plan lifecycle, gating, and reward utilities for closed-loop policies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trajectory import drift_weights


@dataclass
class PlanState:
    """A dated finite-horizon plan whose rows are consumed once per trading day."""

    plan: np.ndarray
    age: int = 0
    forecast_mean: np.ndarray | None = None
    forecast_std: np.ndarray | None = None
    latent_noise: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.plan = np.asarray(self.plan, dtype=float)
        if self.plan.ndim != 2:
            raise ValueError("plan must have shape [horizon, assets]")
        if not 0 <= self.age <= len(self.plan):
            raise ValueError("age must be between zero and the plan horizon")

    @property
    def expired(self) -> bool:
        return self.age >= len(self.plan)

    def aligned(self) -> tuple[np.ndarray, np.ndarray]:
        """Return remaining rows padded to H and a validity mask."""
        horizon = len(self.plan)
        if self.expired:
            raise ValueError("expired plans must be regenerated before alignment")
        remaining = self.plan[self.age :]
        padded = np.concatenate(
            [remaining, np.repeat(remaining[-1:], self.age, axis=0)], axis=0
        )
        mask = np.zeros(horizon, dtype=np.float32)
        mask[: len(remaining)] = 1.0
        return padded, mask

    def revise(self, candidate: np.ndarray) -> None:
        candidate = np.asarray(candidate, dtype=float)
        aligned, mask = self.aligned()
        if candidate.shape != aligned.shape:
            raise ValueError("candidate must have the padded plan shape")
        count = int(mask.sum())
        self.plan[self.age :] = candidate[:count]

    def consume(self) -> None:
        if self.expired:
            raise ValueError("cannot consume an expired plan")
        self.age += 1

    def persistent_noise(self, seed: int) -> np.ndarray:
        """One relative-horizon latent for this plan's lifetime.

        It conditions the updated policy every day; it is not a dated return
        forecast or a frozen action. A new PlanState owns a fresh latent.
        """
        if self.expired:
            raise ValueError("expired plans cannot supply latent noise")
        if self.latent_noise is None:
            self.latent_noise = np.random.default_rng(seed).standard_normal(self.plan.shape).astype(np.float32)
        if self.latent_noise.shape != self.plan.shape or not np.isfinite(self.latent_noise).all():
            raise ValueError("latent noise must be finite and match the full plan")
        return self.latent_noise.copy()


def standardized_feedback(
    realized: np.ndarray,
    forecast_mean: np.ndarray | None,
    forecast_std: np.ndarray | None,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Causal forecast error using a forecast stored before realization."""
    realized = np.asarray(realized, dtype=float)
    if forecast_mean is None or forecast_std is None:
        return np.zeros_like(realized)
    return (realized - forecast_mean) / np.maximum(forecast_std, epsilon)


def action_schedule(
    action: str,
    aligned_plan: np.ndarray,
    mask: np.ndarray,
    holdings: np.ndarray,
    candidate: np.ndarray | None = None,
) -> np.ndarray:
    """Return the remaining dated schedule for KEEP, HOLD, or REVISE."""
    count = int(np.asarray(mask).sum())
    if count < 1:
        raise ValueError("a live plan needs at least one valid row")
    aligned_plan = np.asarray(aligned_plan, dtype=float)
    if action == "KEEP":
        return aligned_plan[:count].copy()
    if action == "HOLD":
        schedule = aligned_plan[:count].copy()
        schedule[0] = np.asarray(holdings, dtype=float)
        return schedule
    if action == "REVISE":
        if candidate is None or np.asarray(candidate).shape != aligned_plan.shape:
            raise ValueError("REVISE requires a padded candidate plan")
        return np.asarray(candidate, dtype=float)[:count].copy()
    raise ValueError(f"unknown action {action!r}")


def scenario_log_paths(
    paths: np.ndarray,
    schedule: np.ndarray,
    holdings: np.ndarray,
    transaction_cost: float,
) -> np.ndarray:
    """Self-financing net log returns for every scenario and scheduled day."""
    paths = np.asarray(paths, dtype=float)
    schedule = np.asarray(schedule, dtype=float)
    if paths.ndim != 3 or schedule.shape != paths.shape[1:]:
        raise ValueError("paths and schedule must have shapes [S,H,A] and [H,A]")
    scenario_holdings = np.repeat(np.asarray(holdings, dtype=float)[None], len(paths), axis=0)
    result = []
    for day, target in enumerate(schedule):
        turnover = 0.5 * np.abs(target[None] - scenario_holdings).sum(axis=1)
        gross = paths[:, day] @ target
        net = (1.0 - transaction_cost * turnover) * (1.0 + gross) - 1.0
        result.append(np.log1p(np.maximum(net, -1 + 1e-8)))
        scenario_holdings = target[None] * (1.0 + paths[:, day])
        scenario_holdings /= (1.0 + gross)[:, None]
    return np.stack(result, axis=1)


def tail_proxy(losses: np.ndarray, eta: float, alpha: float) -> float:
    """Fixed-threshold Rockafellar-Uryasev CVaR proxy in loss units."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    losses = np.asarray(losses, dtype=float)
    return float(eta + np.maximum(losses - eta, 0.0).mean() / alpha)


def log_utility(
    log_returns: np.ndarray,
    *,
    eta: float,
    alpha: float,
    risk_weight: float,
) -> float:
    """Daily-scale mean log return minus a five-day loss-tail proxy."""
    values = np.asarray(log_returns, dtype=float)
    if values.ndim == 1:
        values = values[None]
    horizon = values.shape[1]
    cumulative_loss = -values.sum(axis=1)
    return float(values.sum(axis=1).mean() / horizon - risk_weight * tail_proxy(
        cumulative_loss, eta, alpha
    ) / horizon)


def realized_long_utility(
    log_returns: np.ndarray,
    *,
    eta: float,
    alpha: float,
    risk_weight: float,
    risk_horizon: int = 5,
) -> float:
    """Long-rollout utility using overlapping fixed-horizon realized losses."""
    values = np.asarray(log_returns, dtype=float)
    if values.ndim != 1 or len(values) < risk_horizon:
        raise ValueError("a long rollout needs at least risk_horizon observations")
    windows = np.lib.stride_tricks.sliding_window_view(values, risk_horizon)
    losses = -windows.sum(axis=1)
    return float(values.mean() - risk_weight * tail_proxy(losses, eta, alpha) / risk_horizon)


def schedule_utility(
    paths: np.ndarray,
    schedule: np.ndarray,
    holdings: np.ndarray,
    *,
    transaction_cost: float,
    eta: float,
    alpha: float,
    risk_weight: float,
) -> float:
    return log_utility(
        scenario_log_paths(paths[:, : len(schedule)], schedule, holdings, transaction_cost),
        eta=eta,
        alpha=alpha,
        risk_weight=risk_weight,
    )


def paired_utility_differences(
    paths: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    holdings: np.ndarray,
    *,
    transaction_cost: float,
    eta: float,
    alpha: float,
    risk_weight: float,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap utility differences using identical resampled scenario indices."""
    count = len(paths)
    output = np.empty(bootstrap_samples, dtype=float)
    horizon = min(len(left), len(right))
    for index in range(bootstrap_samples):
        selected = rng.integers(0, count, size=count)
        panel = paths[selected, :horizon]
        output[index] = schedule_utility(
            panel, left[:horizon], holdings, transaction_cost=transaction_cost,
            eta=eta, alpha=alpha, risk_weight=risk_weight,
        ) - schedule_utility(
            panel, right[:horizon], holdings, transaction_cost=transaction_cost,
            eta=eta, alpha=alpha, risk_weight=risk_weight,
        )
    return output


def choose_action(
    scoring_paths: np.ndarray,
    aligned_plan: np.ndarray,
    mask: np.ndarray,
    holdings: np.ndarray,
    candidate: np.ndarray,
    *,
    transaction_cost: float,
    eta: float,
    alpha: float,
    risk_weight: float,
    bootstrap_samples: int,
    confidence: float,
    rng: np.random.Generator,
    mode: str = "strict",
) -> tuple[str, dict[str, float]]:
    """Choose a legal action with either expected-utility or confidence gating.

    ``eta`` is calibrated on five-day losses.  A shorter live schedule therefore
    uses the explicit linear proxy ``eta_m = eta * m / 5``.  This is not an
    empirical CVaR estimate; diagnostics retain the scaled value for audit.
    """
    if mode == "none":
        # Execute the sampled residual directly. Plan validity and execution
        # accounting still apply; neither scenario scores nor a confidence test
        # can veto the candidate. This does not extend the plan's expiry date.
        action_schedule("REVISE", aligned_plan, mask, holdings, candidate)
        return "REVISE", {"gate_bypassed": 1.0}
    schedules = {
        name: action_schedule(name, aligned_plan, mask, holdings, candidate)
        for name in ("KEEP", "HOLD", "REVISE")
    }
    horizon = min(len(value) for value in schedules.values())
    scaled_eta = eta * horizon / 5.0
    utilities = {
        name: schedule_utility(
            scoring_paths[:, :horizon], schedule[:horizon], holdings,
            transaction_cost=transaction_cost, eta=scaled_eta, alpha=alpha,
            risk_weight=risk_weight,
        )
        for name, schedule in schedules.items()
    }
    if mode == "expected":
        action = max(("HOLD", "KEEP", "REVISE"), key=utilities.__getitem__)
        return action, {
            "revise_minus_keep_expected": utilities["REVISE"] - utilities["KEEP"],
            "revise_minus_hold_expected": utilities["REVISE"] - utilities["HOLD"],
            "gate_eta": scaled_eta,
        }
    if mode != "strict":
        raise ValueError("gate mode must be 'none', 'expected' or 'strict'")
    if bootstrap_samples < 256:
        raise ValueError("strict confidence gating requires at least 256 bootstrap samples")
    # Two comparisons use a Bonferroni-adjusted one-sided lower quantile.
    quantile = (1.0 - confidence) / 2.0
    revise_keep = paired_utility_differences(
        scoring_paths, schedules["REVISE"], schedules["KEEP"], holdings,
        transaction_cost=transaction_cost, eta=scaled_eta, alpha=alpha,
        risk_weight=risk_weight, bootstrap_samples=bootstrap_samples, rng=rng,
    )
    revise_hold = paired_utility_differences(
        scoring_paths, schedules["REVISE"], schedules["HOLD"], holdings,
        transaction_cost=transaction_cost, eta=scaled_eta, alpha=alpha,
        risk_weight=risk_weight, bootstrap_samples=bootstrap_samples, rng=rng,
    )
    lower_rk = float(np.quantile(revise_keep, quantile))
    lower_rh = float(np.quantile(revise_hold, quantile))
    if lower_rk > 0 and lower_rh > 0:
        action = "REVISE"
    else:
        keep_hold = paired_utility_differences(
            scoring_paths, schedules["KEEP"], schedules["HOLD"], holdings,
            transaction_cost=transaction_cost, eta=scaled_eta, alpha=alpha,
            risk_weight=risk_weight, bootstrap_samples=bootstrap_samples, rng=rng,
        )
        action = "KEEP" if float(np.quantile(keep_hold, 1.0 - confidence)) > 0 else "HOLD"
    diagnostics = {
        "revise_minus_keep_lower": lower_rk,
        "revise_minus_hold_lower": lower_rh,
        "gate_eta": scaled_eta,
    }
    return action, diagnostics


def execute_action(
    state: PlanState,
    action: str,
    holdings: np.ndarray,
    realized_returns: np.ndarray,
    transaction_cost: float,
    candidate: np.ndarray | None = None,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Apply one dated action, consume one plan row, and drift actual holdings."""
    aligned, mask = state.aligned()
    if action == "REVISE":
        state.revise(np.asarray(candidate))
        aligned, mask = state.aligned()
    target = np.asarray(holdings, dtype=float) if action == "HOLD" else aligned[0]
    turnover = float(0.5 * np.abs(target - holdings).sum())
    cost = transaction_cost * turnover
    gross = float(target @ np.asarray(realized_returns, dtype=float))
    net = (1.0 - cost) * (1.0 + gross) - 1.0
    next_holdings = drift_weights(target, realized_returns)
    state.consume()
    return gross, cost, net, next_holdings, target

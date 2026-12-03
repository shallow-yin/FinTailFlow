"""Causal utilities for finite-horizon portfolio planning and execution."""
from __future__ import annotations

import math

import numpy as np
import torch


def drift_weights(weights: np.ndarray, realized_returns: np.ndarray) -> np.ndarray:
    """Return holdings after one day of returns, before the next rebalance."""
    weights = np.asarray(weights, dtype=float)
    realized_returns = np.asarray(realized_returns, dtype=float)
    gross = 1.0 + float(weights @ realized_returns)
    if gross <= 0:
        raise ValueError("portfolio wealth is non-positive; cannot compute holdings")
    drifted = weights * (1.0 + realized_returns) / gross
    return drifted / drifted.sum()


def optimize_trajectory_policy(
    paths: np.ndarray,
    holdings: np.ndarray,
    *,
    cvar_weight: float,
    transaction_cost: float,
    alpha: float,
    steps: int,
    learning_rate: float,
    device: torch.device,
) -> np.ndarray:
    """Optimize a self-financing H-day long-only plan on scenario paths.

    Each generated scenario carries its own post-return holdings.  Thus the
    cost of trading into day ``h+1`` is measured from that scenario's drifted
    holdings after day ``h``, rather than from the previous target weights.
    All H targets remain one joint optimization variable.
    """
    if paths.ndim != 3:
        raise ValueError("paths must have shape [scenarios, horizon, assets]")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    scenarios, horizon, assets = paths.shape
    if np.asarray(holdings).shape != (assets,):
        raise ValueError("holdings must have shape [assets]")
    returns = torch.as_tensor(paths, dtype=torch.float32, device=device)
    held = torch.as_tensor(holdings, dtype=torch.float32, device=device)
    logits = torch.log(held.clamp_min(1e-8)).repeat(horizon, 1)
    logits = logits.detach().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    tail_count = max(1, math.ceil(alpha * scenarios))

    for _ in range(steps):
        plan = torch.softmax(logits, dim=-1)
        scenario_holdings = held.unsqueeze(0).expand(scenarios, -1)
        net_by_day = []
        for day in range(horizon):
            target = plan[day]
            turnover = 0.5 * torch.abs(target.unsqueeze(0) - scenario_holdings).sum(dim=-1)
            gross = returns[:, day] @ target
            # Transaction costs are paid before the market move.  Relative
            # holdings after the move do not depend on this cash deduction.
            net_by_day.append((1.0 - transaction_cost * turnover) * (1.0 + gross) - 1.0)
            scenario_holdings = target.unsqueeze(0) * (1.0 + returns[:, day])
            scenario_holdings = scenario_holdings / (1.0 + gross).unsqueeze(-1)
        daily_net = torch.stack(net_by_day, dim=1)
        cumulative = torch.prod(1.0 + daily_net, dim=1) - 1.0
        cvar = torch.topk(cumulative, tail_count, largest=False).values.mean()
        utility = cumulative.mean() + cvar_weight * cvar
        optimizer.zero_grad()
        (-utility).backward()
        optimizer.step()
    return torch.softmax(logits.detach(), dim=-1).cpu().numpy()


def optimize_fixed_weight_policy(
    paths: np.ndarray,
    holdings: np.ndarray,
    *,
    cvar_weight: float,
    transaction_cost: float,
    alpha: float,
    steps: int,
    learning_rate: float,
    device: torch.device,
) -> np.ndarray:
    """Optimize one target weight using the full H-day cumulative risk.

    This is the control for testing whether an H-day MarketFlow adds decision
    value *before* allowing a multi-period action sequence.  The objective
    prices the one rebalance made today and holds that target through the
    forecast horizon; real backtests still execute only today's trade.
    """
    if paths.ndim != 3:
        raise ValueError("paths must have shape [scenarios, horizon, assets]")
    scenarios, _, assets = paths.shape
    if np.asarray(holdings).shape != (assets,):
        raise ValueError("holdings must have shape [assets]")
    returns = torch.as_tensor(paths, dtype=torch.float32, device=device)
    held = torch.as_tensor(holdings, dtype=torch.float32, device=device)
    logits = torch.log(held.clamp_min(1e-8)).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    tail_count = max(1, math.ceil(alpha * scenarios))
    for _ in range(steps):
        weights = torch.softmax(logits, dim=-1)
        daily = torch.einsum("sha,a->sh", returns, weights)
        turnover = 0.5 * torch.abs(weights - held).sum()
        daily[:, 0] = daily[:, 0] - transaction_cost * turnover
        cumulative = torch.prod(1.0 + daily, dim=1) - 1.0
        cvar = torch.topk(cumulative, tail_count, largest=False).values.mean()
        utility = cumulative.mean() + cvar_weight * cvar
        optimizer.zero_grad()
        (-utility).backward()
        optimizer.step()
    return torch.softmax(logits.detach(), dim=-1).cpu().numpy()


def trajectory_plan_utility(
    paths: np.ndarray,
    plan: np.ndarray,
    holdings: np.ndarray,
    *,
    cvar_weight: float,
    transaction_cost: float,
    alpha: float,
) -> dict[str, float]:
    """Evaluate a fixed plan with the strict self-financing teacher objective."""
    paths = np.asarray(paths, dtype=float)
    plan = np.asarray(plan, dtype=float)
    holdings = np.asarray(holdings, dtype=float)
    if paths.ndim != 3 or plan.shape != paths.shape[1:]:
        raise ValueError("paths and plan must have shapes [S,H,A] and [H,A]")
    scenario_holdings = np.repeat(holdings[None], len(paths), axis=0)
    wealth = np.ones(len(paths), dtype=float)
    turnover_by_day = []
    for day, target in enumerate(plan):
        turnover = 0.5 * np.abs(target[None] - scenario_holdings).sum(axis=1)
        gross = paths[:, day] @ target
        wealth *= (1.0 - transaction_cost * turnover) * (1.0 + gross)
        scenario_holdings = target[None] * (1.0 + paths[:, day])
        scenario_holdings /= (1.0 + gross)[:, None]
        turnover_by_day.append(turnover)
    cumulative = wealth - 1.0
    tail_count = max(1, math.ceil(alpha * len(cumulative)))
    cvar = float(np.partition(cumulative, tail_count - 1)[:tail_count].mean())
    expected = float(cumulative.mean())
    return {
        "expected_cumulative_return": expected,
        "cvar": cvar,
        "utility": expected + cvar_weight * cvar,
        "mean_planned_turnover": float(np.stack(turnover_by_day, axis=1).mean()),
    }


def execute_first_target(
    holdings: np.ndarray,
    target: np.ndarray,
    realized_returns: np.ndarray,
    transaction_cost: float,
) -> tuple[float, float, float, np.ndarray]:
    """Execute only day one of a plan and return causal accounting fields."""
    holdings = np.asarray(holdings, dtype=float)
    target = np.asarray(target, dtype=float)
    turnover = float(0.5 * np.abs(target - holdings).sum())
    cost = transaction_cost * turnover
    gross = float(target @ np.asarray(realized_returns, dtype=float))
    net = (1.0 - cost) * (1.0 + gross) - 1.0
    return gross, cost, net, drift_weights(target, realized_returns)

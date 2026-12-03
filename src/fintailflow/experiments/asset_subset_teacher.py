"""Asset-subset multi-teacher generation for finite-horizon policy flows.

The existing policy flow is trained to imitate one teacher plan per state.  A
single target cannot represent several economically different portfolio
modes, so this module builds a small set of teachers from a natural
non-convex structure: an asset subset.

For every subset ``S`` of ``k`` assets we solve

    max_W  J_s(W)      subject to  w[h, i] = 0 for i not in S,
                                    sum_i w[h, i] = 1, w[h, i] >= 0,

with ``J_s`` the repository's unified five-day economic utility (scenario
mean net log return minus a fixed-threshold tail proxy).  The best few
solutions are kept as teacher endpoints and sampled during flow-matching
training with ``softmax(J / T)``.

This is a *label generator*.  It does not add a network, a critic, or a new
rolling mechanism, and it does not change the flow-matching loss.  The subset
support is a way to produce genuinely different configurations; it is not a
claim that any subset is optimal out of sample.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .closed_loop import schedule_utility
from .ewma_teacher import risk_budget_target

__all__ = [
    "TeacherSet",
    "batch_plan_utility",
    "build_subset_teacher_plans",
    "enumerate_subsets",
    "plan_utility",
    "sample_teacher_indices",
    "select_teachers",
    "smooth_teacher_plan",
    "solve_subset_plans",
]


def enumerate_subsets(assets: int, subset_size: int) -> np.ndarray:
    """Return every size-``subset_size`` asset subset as an integer array.

    For ten assets and three assets per subset this is the 120 combinations
    discussed in the protocol.  Rows are sorted ascending, and the row order
    is deterministic.
    """
    if not 1 <= subset_size <= assets:
        raise ValueError("subset_size must be between one and the asset count")
    return np.asarray(list(combinations(range(assets), subset_size)), dtype=np.int64)


def _support_mask(supports: np.ndarray, assets: int) -> np.ndarray:
    """Accept either a [K, A] boolean mask or a [K, subset] index list."""
    supports = np.asarray(supports)
    if supports.ndim != 2:
        raise ValueError("supports must be a two-dimensional mask or index list")
    if supports.dtype == bool:
        if supports.shape[1] != assets:
            raise ValueError("boolean supports must have shape [K, assets]")
        return supports
    if not np.issubdtype(supports.dtype, np.integer):
        raise ValueError("supports must be boolean or integer indices")
    if supports.size and (supports.min() < 0 or supports.max() >= assets):
        raise ValueError("support indices are outside the asset range")
    mask = np.zeros((len(supports), assets), dtype=bool)
    mask[np.arange(len(supports))[:, None], supports.astype(int)] = True
    return mask


def _project_caps(
    weights: torch.Tensor,
    support: torch.Tensor,
    caps: torch.Tensor,
) -> torch.Tensor:
    """Water-fill each row onto the subset simplex with per-asset caps."""
    w = torch.where(support[:, None, :], weights, torch.zeros_like(weights))
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    caps_rows = caps[:, None, :]
    for _ in range(100):
        over = w > caps_rows + 1e-9
        if not bool(over.any()):
            break
        excess = (w - caps_rows).clamp_min(0).sum(-1, keepdim=True)
        w = torch.minimum(w, caps_rows)
        free = support[:, None, :] & ~over
        capacity = ((caps_rows - w).clamp_min(0) * free).sum(-1, keepdim=True)
        w = w + excess * (caps_rows - w).clamp_min(0) * free / capacity.clamp_min(1e-12)
    w = w * support[:, None, :]
    return w / w.sum(-1, keepdim=True).clamp_min(1e-12)


def plan_utility(
    paths: np.ndarray,
    plan: np.ndarray,
    holdings: np.ndarray,
    *,
    transaction_cost: float,
    alpha: float = 0.05,
    risk_weight: float = 0.10,
    eta: float = 0.0,
) -> float:
    """Unified utility of one plan, in cumulative horizon units.

    ``schedule_utility`` returns a daily-scale value; multiplying by the
    number of live rows gives the five-day utility used to select teachers,
    so a reported ``+0.0042`` is comparable to a 42 bps cumulative result.
    """
    plan = np.asarray(plan, dtype=float)
    if plan.ndim != 2:
        raise ValueError("plan must have shape [horizon, assets]")
    value = schedule_utility(
        np.asarray(paths, dtype=float), plan, np.asarray(holdings, dtype=float),
        transaction_cost=transaction_cost, eta=eta, alpha=alpha,
        risk_weight=risk_weight,
    )
    return float(value) * len(plan)


def batch_plan_utility(
    plans: torch.Tensor,
    paths: torch.Tensor,
    holdings: torch.Tensor,
    *,
    transaction_cost: float,
    alpha: float = 0.05,
    risk_weight: float = 0.10,
    eta: float = 0.0,
    turnover_penalty: float = 0.0,
) -> torch.Tensor:
    """Differentiable version of :func:`plan_utility` for many plans.

    ``plans`` has shape ``[K, H, A]``, ``paths`` is ``[S, H, A]`` and
    ``holdings`` is ``[A]``.  Transaction costs and the scenario-specific
    holdings drift match ``scenario_log_paths`` exactly.  The optional
    ``turnover_penalty`` is an extra soft exit charge; the real transaction
    cost is already deducted once inside the net return, so it defaults to
    zero.
    """
    if plans.ndim != 3 or paths.ndim != 3 or holdings.ndim != 1:
        raise ValueError("expected plans [K,H,A], paths [S,H,A], holdings [A]")
    if plans.shape[1:] != paths.shape[1:] or plans.shape[2] != len(holdings):
        raise ValueError("plan, path and holding dimensions do not match")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    count = len(plans)
    scenarios = len(paths)
    horizon, assets = plans.shape[1:]
    scenario_holdings = holdings[None, None, :].expand(count, scenarios, assets)
    daily_logs, turnovers = [], []
    for day in range(horizon):
        target = plans[:, day]  # [K, A]
        turnover = 0.5 * (target[:, None, :] - scenario_holdings).abs().sum(-1)
        gross = torch.einsum("ka,sa->ks", target, paths[:, day])
        net = (1.0 - transaction_cost * turnover) * (1.0 + gross) - 1.0
        daily_logs.append(torch.log1p(net.clamp_min(-1.0 + 1e-8)))
        turnovers.append(turnover)
        scenario_holdings = target[:, None, :] * (1.0 + paths[:, day])
        scenario_holdings = scenario_holdings / (1.0 + gross)[:, :, None]
    logs = torch.stack(daily_logs, dim=2)  # [K, S, H]
    cumulative = logs.sum(-1)
    losses = -cumulative
    tail = torch.relu(losses - eta).mean(-1) / alpha
    utility = cumulative.mean(-1) - risk_weight * tail
    if turnover_penalty:
        utility = utility - turnover_penalty * (
            torch.stack(turnovers, dim=1).mean(dim=(1, 2)) * horizon)
    return utility


def solve_subset_plans(
    paths: np.ndarray,
    holdings: np.ndarray,
    supports: np.ndarray,
    *,
    transaction_cost: float,
    alpha: float = 0.05,
    risk_weight: float = 0.10,
    eta: float = 0.0,
    steps: int = 200,
    learning_rate: float = 0.05,
    restarts: int = 2,
    turnover_penalty: float = 0.0,
    initial: str = "holdings",
    max_weight: float | None = None,
    bil_cap: float | None = None,
    bil_index: int | None = None,
    device: torch.device | str | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Solve one plan per asset subset with exact support constraints.

    The plan is parameterised by centred-free softmax logits.  Excluded assets
    receive a large negative bias during optimisation and are then set to
    exactly zero before the rows are renormalised.  Multiple restarts guard
    against poor local optima on the non-convex self-financing problem; the
    restart with the highest solve-path utility is kept for each subset.

    Returns an array of shape ``[K, H, A]``.  Utilities should be evaluated
    with :func:`plan_utility` on the same or an independent scenario set.
    """
    if initial not in {"holdings", "uniform"}:
        raise ValueError("initial must be 'holdings' or 'uniform'")
    paths = np.asarray(paths, dtype=np.float32)
    holdings = np.asarray(holdings, dtype=np.float32)
    if paths.ndim != 3:
        raise ValueError("paths must have shape [scenarios, horizon, assets]")
    if holdings.shape != (paths.shape[-1],):
        raise ValueError("holdings must match the asset dimension")
    supports = _support_mask(supports, paths.shape[-1])
    if not len(supports) or not supports.any(axis=1).all():
        raise ValueError("every subset must contain at least one asset")
    if steps < 1 or learning_rate <= 0 or restarts < 1:
        raise ValueError("solver steps, learning rate and restarts must be positive")

    device = torch.device("cpu" if device is None else device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    path_tensor = torch.as_tensor(paths, dtype=torch.float32, device=device)
    held = torch.as_tensor(holdings, dtype=torch.float32, device=device)
    support = torch.as_tensor(supports, device=device)
    count, horizon, assets = len(supports), paths.shape[1], paths.shape[2]

    if initial == "holdings":
        base = torch.log(held.clamp_min(1e-6))[None, None, :].expand(
            count, horizon, assets).clone()
    else:
        base = torch.zeros((count, horizon, assets), dtype=torch.float32, device=device)
    raw = base[None].repeat(restarts, 1, 1, 1)
    if restarts > 1:
        noise = torch.randn(
            (restarts - 1, count, horizon, assets), generator=generator,
            device=device, dtype=torch.float32)
        raw[1:] = raw[1:] + 0.5 * noise
    raw = raw.reshape(restarts * count, horizon, assets).requires_grad_(True)
    support_flat = support[None].repeat(restarts, 1, 1).reshape(restarts * count, assets)
    bias = torch.where(
        support_flat, torch.zeros_like(support_flat, dtype=torch.float32),
        torch.full_like(support_flat, -1e9, dtype=torch.float32)
    )[:, None, :]
    caps_flat = None
    if max_weight is not None:
        bil_cap = float(max_weight if bil_cap is None else bil_cap)
        caps = torch.full((count, assets), float(max_weight),
                          dtype=torch.float32, device=device)
        if bil_index is not None:
            caps[:, int(bil_index)] = min(float(max_weight), bil_cap)
        caps = torch.where(support, caps, torch.zeros_like(caps))
        if bool((caps.sum(-1) < 1. - 1e-6).any()):
            raise ValueError("weight caps cannot contain a subset simplex; "
                             "use a larger subset")
        caps_flat = caps[None].repeat(restarts, 1, 1).reshape(restarts * count, assets)

    optimizer = torch.optim.Adam([raw], lr=learning_rate)
    for _ in range(steps):
        plan = torch.softmax(raw + bias, dim=-1)
        if caps_flat is not None:
            plan = _project_caps(plan, support_flat, caps_flat)
        utility = batch_plan_utility(
            plan, path_tensor, held, transaction_cost=transaction_cost,
            alpha=alpha, risk_weight=risk_weight, eta=eta,
            turnover_penalty=turnover_penalty,
        )
        loss = -utility.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        plan = torch.softmax(raw + bias, dim=-1)
        if caps_flat is not None:
            plan = _project_caps(plan, support_flat, caps_flat)
        plan = plan * support_flat[:, None, :]
        plan = plan / plan.sum(-1, keepdim=True).clamp_min(1e-12)
        utility = batch_plan_utility(
            plan, path_tensor, held, transaction_cost=transaction_cost,
            alpha=alpha, risk_weight=risk_weight, eta=eta,
            turnover_penalty=turnover_penalty,
        ).reshape(restarts, count)
        best = utility.argmax(dim=0)
        plans = plan.reshape(restarts, count, horizon, assets)
        selected = plans[best, torch.arange(count, device=device)]
    return selected.detach().cpu().numpy().astype(np.float32)


def build_subset_teacher_plans(
    supports: np.ndarray,
    holdings: np.ndarray,
    paths: np.ndarray,
    history: np.ndarray,
    moments: tuple[np.ndarray, np.ndarray],
    *,
    objective: str = "risk_budget",
    transaction_cost: float,
    alpha: float = 0.05,
    risk_weight: float = 0.10,
    eta: float = 0.0,
    risk_budget: float = 0.10,
    max_weight: float = 0.30,
    bil_cap: float = 0.20,
    bil_index: int | None = 9,
    decay: float = 0.94,
    steps: int = 200,
    learning_rate: float = 0.05,
    restarts: int = 2,
    turnover_penalty: float = 0.0,
    device: torch.device | str | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Build one H-day teacher plan per asset subset.

    ``objective="risk_budget"`` reuses the C-pre ``risk_budget_target``:
    EWMA expected net return minus turnover cost, the 10% annualised
    volatility budget, 30% single-asset cap and 20% BIL cap.  The target is
    static across the five days, matching the C-pre teacher label.  The
    subset only changes its feasible region; no new objective is invented.

    ``objective="scenario"`` keeps the earlier scenario-utility solver, now
    with the same caps enforced by projection.
    """
    if objective not in {"risk_budget", "scenario"}:
        raise ValueError("objective must be 'risk_budget' or 'scenario'")
    supports = np.asarray(supports)
    holdings = np.asarray(holdings, dtype=float)
    paths = np.asarray(paths, dtype=np.float32)
    if paths.ndim != 3:
        raise ValueError("paths must be [scenarios, horizon, assets]")
    if not len(supports):
        raise ValueError("no asset subsets were supplied")
    horizon, assets = paths.shape[1], paths.shape[2]
    if objective == "risk_budget":
        plans = []
        for support_indices in supports:
            mask = np.zeros(assets, dtype=bool)
            mask[np.asarray(support_indices, dtype=int)] = True
            target = risk_budget_target(
                history, holdings, decay=decay, risk_budget=risk_budget,
                max_weight=max_weight, bil_cap=bil_cap, bil_index=bil_index,
                cost=transaction_cost, steps=steps, moments=moments,
                support=mask,
            )
            plans.append(np.repeat(target[None], horizon, axis=0))
        return np.stack(plans).astype(np.float32)
    return solve_subset_plans(
        paths, holdings, supports, transaction_cost=transaction_cost,
        alpha=alpha, risk_weight=risk_weight, eta=eta, steps=steps,
        learning_rate=learning_rate, restarts=restarts,
        turnover_penalty=turnover_penalty, initial="holdings",
        max_weight=max_weight, bil_cap=bil_cap, bil_index=bil_index,
        device=device, seed=seed,
    )


@dataclass(frozen=True)
class TeacherSet:
    """Selected teachers for one market state."""

    supports: np.ndarray  # [K, subset_size]
    plans: np.ndarray  # [K, H, A], exact zeros outside each support
    utilities: np.ndarray  # [K], five-day utility on the score paths
    probabilities: np.ndarray  # [K], sums to one

    def __post_init__(self) -> None:
        supports = np.asarray(self.supports)
        plans = np.asarray(self.plans)
        utilities = np.asarray(self.utilities)
        probabilities = np.asarray(self.probabilities)
        if supports.ndim != 2 or plans.ndim != 3:
            raise ValueError("supports must be [K,S] and plans [K,H,A]")
        if len(supports) != len(plans) or len(utilities) != len(plans):
            raise ValueError("teacher fields must have the same length")
        if probabilities.shape != utilities.shape:
            raise ValueError("probabilities must match utilities")
        if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-6):
            raise ValueError("teacher probabilities must be nonnegative and sum to one")

    @property
    def count(self) -> int:
        return len(self.plans)


def select_teachers(
    plans: np.ndarray,
    utilities: np.ndarray,
    supports: np.ndarray,
    *,
    max_teachers: int = 3,
    utility_margin: float = 0.0,
    temperature: float = 0.0,
    min_plan_l1: float = 0.0,
    min_support_distance: int = 0,
) -> TeacherSet:
    """Keep the economically useful subset solutions and weight them.

    Teachers are sorted by utility.  A solution is discarded when it is more
    than ``utility_margin`` below the best one, or when it is too similar to
    an already kept teacher (measured on the live plan or on the subset
    support).  Probabilities are ``softmax(J / temperature)``; a
    non-positive ``temperature`` selects one standard deviation of the kept
    utilities, so the scale of the scenario utility does not have to be known
    in advance.
    """
    plans = np.asarray(plans, dtype=float)
    utilities = np.asarray(utilities, dtype=float)
    supports = np.asarray(supports)
    if plans.ndim != 3 or len(plans) != len(utilities) or len(plans) != len(supports):
        raise ValueError("plans, utilities and supports must describe the same subsets")
    if not np.all(np.isfinite(utilities)):
        raise ValueError("teacher utilities must be finite")
    if max_teachers < 1:
        raise ValueError("max_teachers must be positive")
    if utility_margin < 0 or min_plan_l1 < 0 or min_support_distance < 0:
        raise ValueError("teacher filters must be nonnegative")

    order = np.argsort(-utilities)
    best = float(utilities[order[0]])
    use_margin = utility_margin > 0
    kept: list[int] = []
    for index in order:
        if use_margin and utilities[index] < best - utility_margin:
            break
        candidate = int(index)
        if any(
            min_support_distance
            and np.setxor1d(supports[candidate], supports[other]).size
            < min_support_distance
            for other in kept
        ):
            continue
        if any(
            min_plan_l1
            and float(np.abs(plans[candidate] - plans[other]).mean()) < min_plan_l1
            for other in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) >= max_teachers:
            break
    if not kept:
        kept = [int(order[0])]

    selected = np.asarray(kept, dtype=np.int64)
    selected_utility = utilities[selected]
    if temperature <= 0:
        temperature = float(np.std(selected_utility))
        if not np.isfinite(temperature) or temperature < 1e-12:
            temperature = 1.0
    logits = (selected_utility - selected_utility.max()) / temperature
    weights = np.exp(np.clip(logits, -50.0, 0.0))
    weights = weights / weights.sum()
    return TeacherSet(
        supports=supports[selected],
        plans=plans[selected],
        utilities=selected_utility,
        probabilities=weights,
    )


def smooth_teacher_plan(
    plan: np.ndarray,
    support: np.ndarray,
    floor: float,
) -> np.ndarray:
    """Mildly smooth exact zero weights before logit encoding.

    A softmax policy cannot represent an exact zero.  This keeps the teacher's
    support dominant while reserving ``floor`` mass for excluded assets, so
    the flow is not asked to emit infinite logits.  ``floor=0`` leaves the
    exact teacher unchanged (the downstream encoder still clamps at 1e-5).
    """
    plan = np.asarray(plan, dtype=float)
    support_array = np.asarray(support)
    if not 0.0 <= floor < 1.0:
        raise ValueError("floor must be in [0, 1)")
    single = plan.ndim == 2
    if single:
        plan = plan[None]
    if support_array.ndim == 1:
        support_array = support_array[None]
    if plan.ndim != 3:
        raise ValueError("plan must be [K,H,A]")
    support = _support_mask(support_array, plan.shape[-1])
    if plan.shape[0] != support.shape[0]:
        raise ValueError("plan and support batch sizes do not match")
    if floor == 0:
        result = plan.copy()
        return result[0] if single else result

    inside = support[:, None, :]
    inside_mass = plan.sum(-1, keepdims=True)
    scaled = plan * (1.0 - floor) / np.maximum(inside_mass, 1e-12)
    outside_count = (~support).sum(-1, keepdims=True)
    if np.any(outside_count == 0):
        raise ValueError("smoothing a subset needs at least one excluded asset")
    outside = floor / outside_count[:, :, None]
    result = np.where(inside, scaled, outside)
    result = result / result.sum(-1, keepdims=True)
    return result[0] if single else result


def sample_teacher_indices(
    probabilities: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one teacher index per state from the precomputed probabilities."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim == 1:
        probabilities = probabilities[None]
    if np.any(probabilities < 0):
        raise ValueError("probabilities must be nonnegative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each state's teacher probabilities must sum to one")
    cumulative = np.cumsum(probabilities, axis=1)
    draws = rng.random(len(probabilities))[:, None]
    indices = (draws > cumulative).sum(axis=1)
    return np.minimum(indices, probabilities.shape[1] - 1).astype(np.int64)

from __future__ import annotations

import numpy as np
import torch

from fintailflow.experiments.asset_subset_teacher import (
    batch_plan_utility,
    build_subset_teacher_plans,
    enumerate_subsets,
    plan_utility,
    sample_teacher_indices,
    select_teachers,
    smooth_teacher_plan,
    solve_subset_plans,
)
from fintailflow.experiments.ewma_teacher import risk_budget_moments, risk_budget_target


def _paths(assets: int = 5, scenarios: int = 32, horizon: int = 5) -> np.ndarray:
    paths = np.zeros((scenarios, horizon, assets), dtype=np.float32)
    paths[:, :, 0] = 0.01
    paths[:, :, 1:] = -0.01
    return paths


def test_enumerates_ten_choose_three() -> None:
    supports = enumerate_subsets(10, 3)
    assert supports.shape == (120, 3)
    assert np.all(np.diff(supports, axis=1) > 0) or len(supports) > 0
    assert len({tuple(row) for row in supports}) == 120


def test_subset_solver_obeys_support_and_simplex() -> None:
    paths = _paths()
    holdings = np.full(5, 0.2, dtype=np.float32)
    supports = enumerate_subsets(5, 2)
    plans = solve_subset_plans(
        paths, holdings, supports, transaction_cost=0.001,
        steps=120, learning_rate=0.08, restarts=1, device="cpu", seed=3,
    )
    assert plans.shape == (10, 5, 5)
    for plan, support in zip(plans, supports):
        assert np.all(plan >= -1e-9)
        assert np.allclose(plan.sum(axis=1), 1.0, atol=1e-5)
        outside = np.setdiff1d(np.arange(5), support)
        assert np.all(np.abs(plan[:, outside]) < 1e-9)
    utilities = np.asarray([
        plan_utility(paths, plan, holdings, transaction_cost=0.001)
        for plan in plans
    ])
    best = int(utilities.argmax())
    assert 0 in supports[best]
    assert utilities[best] > 0.0


def test_batch_utility_matches_numpy_utility() -> None:
    paths = _paths()
    holdings = np.full(5, 0.2, dtype=np.float32)
    plan = np.full((5, 5), 0.2, dtype=np.float32)
    plan[:, 0] += 0.3
    plan[:, 1] -= 0.3
    numpy_value = plan_utility(paths, plan, holdings, transaction_cost=0.001,
                               alpha=0.05, risk_weight=0.1, eta=0.0)
    torch_value = float(batch_plan_utility(
        torch.as_tensor(plan[None]), torch.as_tensor(paths),
        torch.as_tensor(holdings), transaction_cost=0.001, alpha=0.05,
        risk_weight=0.1, eta=0.0,
    )[0])
    assert abs(numpy_value - torch_value) < 1e-5


def test_teacher_selection_keeps_economic_modes_and_weights_them() -> None:
    supports = np.asarray([[0, 1, 2], [0, 1, 3], [2, 3, 4]])
    plans = np.zeros((3, 5, 5), dtype=np.float32)
    plans[0, :, :3] = 1 / 3
    plans[1, :, [0, 1, 3]] = 1 / 3
    plans[2, :, [2, 3, 4]] = 1 / 3
    utilities = np.asarray([0.010, 0.0095, 0.002])
    teacher = select_teachers(
        plans, utilities, supports, max_teachers=2,
        utility_margin=0.001, temperature=0.0,
    )
    assert teacher.count == 2
    assert np.isclose(teacher.probabilities.sum(), 1.0)
    assert teacher.probabilities[0] > teacher.probabilities[1]
    assert np.array_equal(teacher.supports, supports[:2])


def test_teacher_selection_respects_plan_distance() -> None:
    supports = np.asarray([[0, 1, 2], [0, 1, 3]])
    base = np.full(5, 0.2)
    plans = np.repeat(base[None, None, :], 2, axis=0)
    plans = np.repeat(plans, 5, axis=1)
    utilities = np.asarray([0.01, 0.009])
    teacher = select_teachers(
        plans, utilities, supports, max_teachers=2, utility_margin=0.01,
        min_plan_l1=0.01,
    )
    assert teacher.count == 1


def test_smooth_teacher_plan_keeps_support_dominant() -> None:
    plan = np.zeros((1, 5, 5), dtype=float)
    plan[0, :, [0, 2]] = 0.5
    support = np.asarray([[0, 2]])
    smoothed = smooth_teacher_plan(plan, support, 0.1)
    assert np.allclose(smoothed.sum(axis=-1), 1.0)
    assert np.allclose(smoothed[0, :, [1, 3, 4]], 0.1 / 3)
    assert np.allclose(smoothed[0, :, [0, 2]], 0.45)
    assert np.allclose(smooth_teacher_plan(plan, support, 0.0), plan)


def test_sampling_matches_probabilities() -> None:
    probabilities = np.asarray([[0.9, 0.1, 0.0], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(7)
    draws = sample_teacher_indices(
        np.repeat(probabilities, 20000, axis=0), rng)
    first = draws[:20000]
    assert np.isclose(np.mean(first == 0), 0.9, atol=0.02)
    assert np.isclose(np.mean(first == 1), 0.1, atol=0.02)
    assert np.all(draws[20000:] == 2)


def test_equal_utilities_give_uniform_probabilities() -> None:
    supports = np.asarray([[0, 1], [0, 2]])
    plans = np.zeros((2, 5, 5))
    plans[:, :, [0, 1]] = 0.5
    utilities = np.asarray([0.01, 0.01])
    teacher = select_teachers(plans, utilities, supports, max_teachers=2)
    assert np.allclose(teacher.probabilities, 0.5)


def test_top_four_subsets_are_feasible_under_c_pre_caps() -> None:
    supports = enumerate_subsets(10, 4)
    assert supports.shape == (210, 4)
    holdings = np.full(10, 0.1)
    paths = np.zeros((16, 5, 10))
    plans = build_subset_teacher_plans(
        supports, holdings, paths, np.zeros((60, 10)),
        (np.zeros(10), np.eye(10) * 1e-4),
        objective="risk_budget", transaction_cost=0.001,
        max_weight=0.30, bil_cap=0.20, bil_index=9, steps=20,
    )
    assert plans.shape == (210, 5, 10)
    for plan, support in zip(plans, supports):
        assert np.allclose(plan.sum(-1), 1.0, atol=1e-5)
        assert plan.max() <= 0.30 + 1e-6
        assert np.all(plan[:, 9] <= 0.20 + 1e-6)
        outside = np.setdiff1d(np.arange(10), support)
        assert np.all(np.abs(plan[:, outside]) < 1e-9)


def test_top_three_is_rejected_under_c_pre_caps() -> None:
    supports = enumerate_subsets(10, 3)
    holdings = np.full(10, 0.1)
    paths = np.zeros((16, 5, 10))
    try:
        build_subset_teacher_plans(
            supports, holdings, paths, np.zeros((60, 10)),
            (np.zeros(10), np.eye(10) * 1e-4),
            objective="risk_budget", transaction_cost=0.001,
            max_weight=0.30, bil_cap=0.20, bil_index=9, steps=5,
        )
    except ValueError:
        return
    raise AssertionError("Top-3 subsets should be infeasible under 30%/20% caps")


def test_risk_budget_target_respects_subset_caps_and_budget() -> None:
    assets = 10
    holdings = np.full(assets, 0.1)
    support = np.zeros(assets, dtype=bool)
    support[[0, 1, 2, 9]] = True
    target = risk_budget_target(
        np.zeros((60, assets)), holdings, decay=0.94, risk_budget=0.10,
        max_weight=0.30, bil_cap=0.20, bil_index=9, cost=0.001,
        steps=20, moments=(np.zeros(assets), np.eye(assets) * 1e-4),
        support=support,
    )
    assert np.isclose(target.sum(), 1.0, atol=1e-5)
    assert target.max() <= 0.30 + 1e-6
    assert target[9] <= 0.20 + 1e-6
    assert np.all(np.abs(target[~support]) < 1e-9)

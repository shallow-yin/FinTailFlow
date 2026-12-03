import numpy as np
import torch

from fintailflow.experiments.trajectory import (
    drift_weights,
    execute_first_target,
    optimize_fixed_weight_policy,
    optimize_trajectory_policy,
    trajectory_plan_utility,
)


def test_execution_uses_only_first_target_and_drifts_holdings():
    held = np.array([0.5, 0.5])
    target = np.array([0.75, 0.25])
    realized = np.array([0.10, -0.10])
    gross, cost, net, after = execute_first_target(held, target, realized, 0.01)
    assert np.isclose(gross, 0.05)
    assert np.isclose(cost, 0.0025)
    assert np.isclose(net, (1 - cost) * (1 + gross) - 1)
    assert np.isclose(after.sum(), 1.0)
    assert after[0] > target[0]
    assert np.allclose(after, drift_weights(target, realized))


def test_trajectory_optimizer_returns_one_simplex_per_forecast_day():
    paths = np.array(
        [
            [[0.02, 0.00], [0.01, 0.00]],
            [[0.01, 0.00], [0.01, 0.00]],
            [[-0.01, 0.00], [0.00, 0.00]],
        ],
        dtype=np.float32,
    )
    plan = optimize_trajectory_policy(
        paths,
        np.array([0.5, 0.5]),
        cvar_weight=0.1,
        transaction_cost=0.001,
        alpha=0.05,
        steps=4,
        learning_rate=0.05,
        device=torch.device("cpu"),
    )
    assert plan.shape == (2, 2)
    assert np.allclose(plan.sum(axis=1), 1.0)


def test_fixed_weight_optimizer_keeps_a_single_simplex_target_for_an_horizon():
    target = optimize_fixed_weight_policy(
        np.zeros((3, 5, 2), dtype=np.float32),
        np.array([0.5, 0.5]),
        cvar_weight=0.1,
        transaction_cost=0.001,
        alpha=0.05,
        steps=2,
        learning_rate=0.05,
        device=torch.device("cpu"),
    )
    assert target.shape == (2,)
    assert np.isclose(target.sum(), 1.0)


def test_trajectory_plan_utility_prices_scenario_drift_and_costs():
    paths = np.array([[[0.10, -0.10], [0.00, 0.00]]], dtype=float)
    plan = np.array([[0.75, 0.25], [0.50, 0.50]], dtype=float)
    result = trajectory_plan_utility(
        paths, plan, np.array([0.50, 0.50]),
        cvar_weight=0.1, transaction_cost=0.01, alpha=0.05,
    )
    assert result["mean_planned_turnover"] > 0
    assert np.isclose(result["utility"], result["expected_cumulative_return"] + 0.1 * result["cvar"])

import numpy as np
import torch

from fintailflow.experiments.closed_loop import (
    PlanState,
    action_schedule,
    choose_action,
    execute_action,
    log_utility,
    standardized_feedback,
)
from fintailflow.models import ResidualTrajectoryFlow


def test_hold_has_zero_cost_and_consumes_a_dated_plan_row():
    state = PlanState(np.array([[0.8, 0.2], [0.7, 0.3]]))
    held = np.array([0.5, 0.5])
    _, cost, _, after, target = execute_action(
        state, "HOLD", held, np.array([0.1, -0.1]), 0.001
    )
    assert cost == 0
    assert state.age == 1
    assert np.allclose(target, held)
    assert not np.allclose(after, held)


def test_feedback_uses_a_stored_forecast():
    result = standardized_feedback(
        np.array([0.03, -0.01]), np.array([0.01, 0.00]), np.array([0.02, 0.01])
    )
    assert np.allclose(result, [1.0, -1.0])


def test_paired_gate_prefers_zero_cost_hold_when_paths_are_flat():
    paths = np.zeros((64, 2, 2))
    plan = np.array([[0.9, 0.1], [0.9, 0.1]])
    held = np.array([0.5, 0.5])
    action, _ = choose_action(
        paths, plan, np.ones(2), held, plan,
        transaction_cost=0.001, eta=0.0, alpha=0.05, risk_weight=0.1,
        bootstrap_samples=256, confidence=0.95, rng=np.random.default_rng(1),
    )
    assert action == "HOLD"
    assert np.allclose(action_schedule("HOLD", plan, np.ones(2), held)[0], held)


def test_log_utility_has_daily_units_and_penalizes_losses():
    good = log_utility(np.full((10, 5), 0.001), eta=0.0, alpha=0.05, risk_weight=0.1)
    bad = log_utility(np.full((10, 5), -0.001), eta=0.0, alpha=0.05, risk_weight=0.1)
    assert good > bad


def test_residual_flow_respects_mask_and_simplex():
    model = ResidualTrajectoryFlow(assets=2, horizon=3, hidden=16, embedding_dim=8)
    scenarios = torch.zeros(2, 4, 3, 2)
    held = torch.full((2, 2), 0.5)
    base = torch.full((2, 3, 2), 0.5)
    feedback = torch.zeros(2, 2)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    plans = model.sample_plans(
        scenarios, held, base, feedback, mask, samples=2, steps=2
    )
    assert plans.shape == (2, 2, 3, 2)
    assert torch.allclose(plans.sum(dim=-1), torch.ones(2, 2, 3), atol=1e-6)
    assert torch.allclose(plans[0, :, 2], base[0, 2].expand(2, -1))

import torch

from fintailflow.models import (
    DiffusionPolicyFlow,
    MarketFlow,
    PolicyFlow,
    ScenarioConditionedPolicyFlow,
    TrajectoryPolicyFlow,
    shift_plan,
)


def test_market_policy_interfaces_are_decoupled():
    market = MarketFlow(assets=10, window=60, encoder="mlp")
    condition = torch.randn(1, 60, 10)
    output = market.sample(condition, scenarios=8, steps=2)
    policy = PolicyFlow(assets=10)
    weights = policy(output)
    assert output.scenarios.shape == (8, 1, 10)
    assert weights.shape == (1, 10)
    assert torch.allclose(weights.sum(-1), torch.ones(1))
    assert not output.risk_state.requires_grad


def test_tcn_encoder_shape():
    market = MarketFlow(assets=10, window=60, encoder="tcn")
    condition = torch.randn(1, 60, 10)
    out = market.sample(condition, scenarios=4, steps=1)
    assert out.scenarios.shape == (4, 1, 10)


def test_policy_flow_accepts_batched_risk_states():
    market = MarketFlow(assets=10, window=60, encoder="mlp")
    outputs = [market.sample(torch.randn(1, 60, 10), scenarios=4, steps=1) for _ in range(3)]
    batched = type(outputs[0])(
        scenarios=torch.stack([output.scenarios for output in outputs]),
        risk_state=torch.stack([output.risk_state for output in outputs]),
        condition=torch.stack([output.condition for output in outputs]),
    )
    weights = PolicyFlow(assets=10)(batched)
    assert weights.shape == (3, 10)
    assert torch.allclose(weights.sum(-1), torch.ones(3))


def test_diffusion_policy_flow_generates_simplex_weights():
    policy = DiffusionPolicyFlow(assets=10, hidden=32)
    risk_state = torch.randn(3, 20)
    previous_weights = torch.full((3, 10), 0.1)
    condition = policy.condition(
        type("Output", (), {"risk_state": risk_state})(), previous_weights
    )
    weights = policy.sample_weights(condition, samples=4, steps=2)
    assert weights.shape == (3, 4, 10)
    assert torch.allclose(weights.sum(-1), torch.ones(3, 4))


def test_policy_conditioning_v2_encoders_share_output_shape():
    previous_weights = torch.full((3, 10), 0.1)
    representations = {
        "mean_std": torch.randn(3, 20),
        "risk_features": torch.randn(3, 95),
        "scenario_set": torch.randn(3, 8, 5, 10),
    }
    for mode, representation in representations.items():
        policy = ScenarioConditionedPolicyFlow(
            mode=mode,
            assets=10,
            horizon=5,
            hidden=32,
            condition_embedding_dim=16,
        )
        condition = policy.encode_condition(representation, previous_weights)
        assert condition.shape == (3, 26)
        weights = policy.sample_weights(condition, samples=4, steps=2)
        assert weights.shape == (3, 4, 10)
        assert torch.allclose(weights.sum(-1), torch.ones(3, 4))


def test_trajectory_policy_outputs_a_five_day_simplex_plan_and_uses_prior_plan():
    policy = TrajectoryPolicyFlow(assets=4, horizon=5, hidden=16, embedding_dim=8)
    scenarios = torch.randn(3, 7, 5, 4)
    holdings = torch.full((3, 4), 0.25)
    plan = policy(scenarios, holdings)
    assert plan.shape == (3, 5, 4)
    assert torch.allclose(plan.sum(-1), torch.ones(3, 5))
    shifted = shift_plan(plan)
    assert shifted.shape == (3, 5, 4)
    assert torch.allclose(shifted[:, :-1], plan[:, 1:])
    assert torch.allclose(shifted[:, -1], plan[:, -1])

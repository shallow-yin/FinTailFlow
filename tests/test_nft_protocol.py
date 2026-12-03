from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fintailflow.experiments.closed_loop import choose_action, PlanState, execute_action
from fintailflow.experiments.closed_loop_residual_nft import (
    bc_relative_probability, feedback_sequence, candidate_diagnostics,
    continuous_validation, quality_diversity_floor, train_nft,
)
from fintailflow.models import ResidualTrajectoryFlow, TrajectoryPolicyFlow


def args():
    return SimpleNamespace(
        seed=5, proposal_scenarios=4, scoring_scenarios=4, residual_flow_steps=2,
        transaction_cost_bps=10., cvar_alpha=.05, risk_weight=.1,
        gate_bootstrap_samples=256, gate_confidence=.95, gate_mode="expected",
        branch_days=5, nft_lr=1e-4, nft_beta=.1, nft_candidates=2,
        nft_rollout_dates=2, nft_episode_days=8, nft_iterations=1,
        exploration_start=.3, exploration_end=.05, validation_frequency=1,
        advantage_clip=5., reference_velocity_weight=1e-4, old_policy_decay=.1,
        quality_diversity_weight=.1, out=None,
    )


def test_feedback_cannot_use_todays_or_future_return():
    rng = np.random.default_rng(2)
    paths = rng.normal(0, .01, (10, 8, 5, 2)).astype(np.float32)
    realized = rng.normal(0, .01, (10, 2)).astype(np.float32)
    first = feedback_sequence(paths, realized)
    realized[4:] += .5
    second = feedback_sequence(paths, realized)
    assert np.array_equal(first[:5], second[:5])
    assert not np.array_equal(first[5:], second[5:])


def test_strict_gate_rejects_insufficient_bootstrap_precision():
    with pytest.raises(ValueError, match="256"):
        choose_action(np.zeros((8, 5, 2)), np.full((5, 2), .5), np.ones(5),
            np.full(2, .5), np.full((5, 2), .5), transaction_cost=.001, eta=0,
            alpha=.05, risk_weight=.1, bootstrap_samples=16, confidence=.95,
            rng=np.random.default_rng(1), mode="strict")


def test_no_gate_executes_candidate_despite_negative_scenario_advantage():
    paths = np.zeros((8, 5, 2))
    held = np.full(2, .5)
    base = np.full((5, 2), .5)
    candidate = np.tile([.9, .1], (5, 1))
    common = dict(transaction_cost=.001, eta=0., alpha=.05, risk_weight=.1,
                  bootstrap_samples=256, confidence=.95)
    gated, _ = choose_action(paths, base, np.ones(5), held, candidate,
                             rng=np.random.default_rng(1), mode="expected", **common)
    action, diagnostic = choose_action(paths, base, np.ones(5), held, candidate,
                             rng=np.random.default_rng(1), mode="none", **common)
    assert gated == "HOLD"
    assert action == "REVISE" and diagnostic["gate_bypassed"] == 1
    state = PlanState(base)
    _, cost, _, drifted, target = execute_action(state, action, held, np.array([.1, -.1]), .001, candidate)
    assert cost == pytest.approx(.0004)
    assert np.allclose(target, candidate[0])
    assert not np.allclose(drifted, target)
    assert state.age == 1
    for _ in range(4):
        execute_action(state, action, drifted, np.zeros(2), .001, candidate)
    assert state.expired


def test_no_gate_does_not_require_scoring_or_bootstrap():
    action, _ = choose_action(np.empty((0, 5, 2)), np.full((5, 2), .5), np.ones(5),
        np.full(2, .5), np.full((5, 2), .5), transaction_cost=.001, eta=0.,
        alpha=.05, risk_weight=.1, bootstrap_samples=0, confidence=.95,
        rng=np.random.default_rng(1), mode="none")
    assert action == "REVISE"


def test_diversity_diagnostics_distinguish_spread_from_useful_spread():
    plans = np.array([[[[.9, .1]], [[.1, .9]]]])
    result = candidate_diagnostics(plans, np.ones((1, 1)), np.array([[-.1, -.2]]))
    assert result["candidate_first_weight_pair_l1"] == pytest.approx(1.6)
    assert result["positive_candidate_pair_count"] == 0
    assert result["candidate_beats_hold_keep_fraction"] == 0


def test_quality_diversity_floor_does_not_reward_bad_or_unbounded_spread():
    sampled = torch.tensor([[[[.9, .1]], [[.1, .9]]]])
    collapsed = torch.tensor([[[[.55, .45]], [[.45, .55]]]], requires_grad=True)
    mask = torch.ones(1, 1)
    good = torch.ones(1, 2, dtype=torch.bool)
    loss = quality_diversity_floor(collapsed, sampled, mask, good)
    assert loss.item() > 0
    loss.backward()
    assert collapsed.grad.abs().sum() > 0
    assert quality_diversity_floor(sampled, sampled, mask, good) == 0
    assert quality_diversity_floor(collapsed, sampled, mask, ~good) == 0
    # A single useful candidate cannot justify preserving a poor second mode.
    assert quality_diversity_floor(collapsed, sampled, mask, torch.tensor([[True, False]])) == 0


@pytest.mark.parametrize("latent_mode", ["daily", "plan"])
def test_training_uses_full_validation_and_purged_executed_states(monkeypatch, latent_mode):
    import fintailflow.experiments.closed_loop_residual_nft as module
    torch.manual_seed(3)
    cfg = args()
    cfg.latent_mode = latent_mode
    residual = ResidualTrajectoryFlow(assets=2, horizon=5, hidden=16, embedding_dim=8)
    policy = TrajectoryPolicyFlow(assets=2, horizon=5, hidden=16, embedding_dim=8)
    rng = np.random.default_rng(1)
    paths = rng.normal(0, .01, (20, 8, 5, 2)).astype(np.float32)
    realized = rng.normal(0, .005, (20, 2)).astype(np.float32)
    feedback = feedback_sequence(paths, realized)
    # Deliberately nonsensical teacher holdings must not become reset states.
    holdings = np.tile([.99, .01], (20, 1)).astype(np.float32)
    base = np.full((20, 5, 2), .5, np.float32)
    masks = np.ones((20, 5), np.float32)
    original = module.collect_on_policy_states
    def collect(*pos, **kw):
        assert np.allclose(pos[5], [.5, .5])
        return original(*pos, **kw)
    monkeypatch.setattr(module, "collect_on_policy_states", collect)
    original_rewards = module.candidate_rewards
    def rewards(candidates, indices, *pos, **kw):
        assert np.max(indices) + cfg.branch_days <= 12
        if latent_mode == "plan":
            assert kw["candidate_noises"].shape == candidates.shape
        return original_rewards(candidates, indices, *pos, **kw)
    monkeypatch.setattr(module, "candidate_rewards", rewards)
    baseline = continuous_validation(residual, policy, paths, realized, feedback, 12, .02, cfg, torch.device("cpu"))
    _, history, selected = train_nft(residual, policy, paths, holdings, base, masks, feedback,
                                   realized, 12, .02, cfg, torch.device("cpu"))
    assert history[0]["validation_utility"] == pytest.approx(baseline["validation_utility"])
    assert history[0]["validation_days"] == history[-1]["validation_days"] == 8
    assert selected in (0, 1)
    assert "positive_candidate_rejected_fraction" in history[-1]


def test_bc_relative_probability_keeps_sign_and_saturates():
    relative = np.array([[-2e-3, -5e-4, 0.0, 5e-4, 2e-3]])
    probability = bc_relative_probability(relative, 1e-3)
    assert probability[0, 0] == pytest.approx(0.0)
    assert probability[0, 2] == pytest.approx(0.5)
    assert probability[0, 4] == pytest.approx(1.0)
    assert probability[0, 1] < 0.5 < probability[0, 3]
    with pytest.raises(ValueError, match="positive"):
        bc_relative_probability(relative, 0.0)


def test_bc_anchored_training_records_relative_advantage():
    torch.manual_seed(4)
    cfg = args()
    cfg.latent_mode = "plan"
    cfg.nft_advantage_mode = "bc"
    cfg.nft_bc_scale = 1e-3
    residual = ResidualTrajectoryFlow(assets=2, horizon=5, hidden=16, embedding_dim=8)
    policy = TrajectoryPolicyFlow(assets=2, horizon=5, hidden=16, embedding_dim=8)
    rng = np.random.default_rng(1)
    paths = rng.normal(0, .01, (20, 8, 5, 2)).astype(np.float32)
    realized = rng.normal(0, .005, (20, 2)).astype(np.float32)
    feedback = feedback_sequence(paths, realized)
    holdings = np.tile([.5, .5], (20, 1)).astype(np.float32)
    base = np.full((20, 5, 2), .5, np.float32)
    masks = np.ones((20, 5), np.float32)
    _, history, selected = train_nft(residual, policy, paths, holdings, base, masks,
                                     feedback, realized, 12, .02, cfg, torch.device("cpu"))
    row = history[-1]
    assert row["advantage_mode"] == "bc"
    assert np.isfinite(row["bc_anchor_reward_mean"])
    assert np.isfinite(row["bc_relative_mean_daily"])
    assert row["bc_relative_cum_mean"] == pytest.approx(
        row["bc_relative_mean_daily"] * cfg.branch_days)
    assert row["bc_relative_cum_std"] == pytest.approx(
        row["bc_relative_std_daily"] * cfg.branch_days)
    assert 0.0 <= row["bc_relative_positive_fraction"] <= 1.0
    assert selected in (0, 1)

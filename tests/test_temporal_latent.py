from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fintailflow.experiments.closed_loop import PlanState
from fintailflow.experiments.closed_loop_residual_nft import model_candidate, rollout_branch
from fintailflow.models import ResidualTrajectoryFlow


def test_plan_latent_is_not_resampled_by_revise_or_consume():
    state = PlanState(np.full((5, 2), .5))
    noise = state.persistent_noise(12)
    state.revise(np.tile([.6, .4], (5, 1)))
    state.consume()
    assert np.array_equal(state.persistent_noise(999), noise)
    copy = state.persistent_noise(22)
    copy[:] = 0
    assert np.array_equal(state.persistent_noise(22), noise)
    for _ in range(4):
        state.consume()
    with pytest.raises(ValueError, match="expired"):
        state.persistent_noise(12)
    new = PlanState(np.full((5, 2), .5))
    assert not np.array_equal(new.persistent_noise(17), noise)


def test_explicit_sampler_noise_is_reproducible_and_does_not_mutate_input():
    model = ResidualTrajectoryFlow(assets=2, horizon=5, hidden=16, embedding_dim=8)
    x = torch.randn(2, 1, 5, 2)
    original = x.clone()
    mask = torch.tensor([[1., 1., 1., 0., 0.], [1., 1., 1., 1., 1.]])
    condition = model.condition(torch.zeros(2, 4, 5, 2), torch.full((2, 2), .5),
        torch.full((2, 5, 2), .5), torch.zeros(2, 2), mask)
    a = model.sample_residuals(condition, mask, samples=1, steps=2, initial_noise=x)
    torch.manual_seed(1234)
    b = model.sample_residuals(condition, mask, samples=1, steps=2, initial_noise=x)
    assert torch.equal(a, b) and torch.equal(x, original)
    assert torch.count_nonzero(a[0, :, 3:]) == 0


def test_plan_and_daily_pair_at_birth_but_only_plan_ignores_new_seed():
    model = ResidualTrajectoryFlow(assets=2, horizon=5, hidden=16, embedding_dim=8)
    paths = np.zeros((4, 5, 2), np.float32)
    held = np.full(2, .5, np.float32)
    feedback = np.zeros(2, np.float32)
    state = PlanState(np.full((5, 2), .5))
    cfg = SimpleNamespace(latent_mode="plan", residual_flow_steps=2)
    a = model_candidate(model, paths, held, state, feedback, 5, cfg, torch.device("cpu"))
    b = model_candidate(model, paths, held, state, feedback, 6, cfg, torch.device("cpu"))
    assert np.array_equal(a, b)
    cfg.latent_mode = "daily"
    daily = PlanState(np.full((5, 2), .5))
    c = model_candidate(model, paths, held, daily, feedback, 5, cfg, torch.device("cpu"))
    d = model_candidate(model, paths, held, daily, feedback, 6, cfg, torch.device("cpu"))
    assert np.allclose(a, c)
    assert not np.allclose(c, d)


def test_branch_carries_candidate_noise_then_renews_at_expiry(monkeypatch):
    import fintailflow.experiments.closed_loop_residual_nft as module
    seen = []
    source_noise = np.arange(10, dtype=np.float32).reshape(5, 2)
    def candidate(model, paths, held, state, feedback, seed, args, device):
        noise = state.persistent_noise(seed)
        seen.append((state.age, noise.copy()))
        return np.full((5, 2), .5)
    monkeypatch.setattr(module, "model_candidate", candidate)
    monkeypatch.setattr(module, "policy_plan", lambda *args: np.full((5, 2), .5))
    cfg = SimpleNamespace(branch_days=7, proposal_scenarios=2, scoring_scenarios=2,
        transaction_cost_bps=10, cvar_alpha=.05, risk_weight=.1,
        gate_bootstrap_samples=256, gate_confidence=.95, gate_mode="none", latent_mode="plan")
    rollout_branch("REVISE", np.full((5, 2), .5), 0, np.full(2, .5),
        np.full((5, 2), .5), np.ones(5), None, None,
        np.zeros((7, 4, 5, 2)), np.zeros((7, 2)), np.zeros((7, 2)),
        .02, cfg, torch.device("cpu"), 9, first_noise=source_noise)
    assert [age for age, _ in seen] == [1, 2, 3, 4, 0, 1]
    assert all(np.array_equal(noise, source_noise) for _, noise in seen[:4])
    assert not np.array_equal(seen[4][1], source_noise)
    assert np.array_equal(seen[4][1], seen[5][1])

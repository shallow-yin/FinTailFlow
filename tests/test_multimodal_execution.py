from __future__ import annotations

import numpy as np

from fintailflow.experiments.multimodal_execution import select_candidate


def _setup():
    paths = np.zeros((16, 5, 4), dtype=np.float64)
    paths[:, :, 0] = 0.004
    paths[:, :, 1] = -0.004
    holdings = np.full(4, 0.25)
    mask = np.ones(5, dtype=np.float32)
    candidates = np.zeros((3, 5, 4), dtype=np.float64)
    candidates[0, :, :] = 0.25
    candidates[1, :, 0] = 0.7
    candidates[1, :, 1:] = 0.1
    candidates[2, :, 1] = 0.7
    candidates[2, :, [0, 2, 3]] = 0.1
    return candidates, paths, holdings, mask


def test_mean_execution_averages_candidates() -> None:
    candidates, paths, holdings, mask = _setup()
    choice = select_candidate(
        candidates, "mean", paths, holdings, mask,
        transaction_cost=0.001, eta=0.0,
    )
    assert np.allclose(choice.plan, candidates.mean(0))
    assert choice.index == -1
    assert choice.diagnostics["selected_index"] == -1.0


def test_random_execution_returns_a_real_candidate() -> None:
    candidates, paths, holdings, mask = _setup()
    rng = np.random.default_rng(11)
    choice = select_candidate(
        candidates, "random", paths, holdings, mask,
        transaction_cost=0.001, eta=0.0, rng=rng,
    )
    assert choice.index in {0, 1, 2}
    assert np.array_equal(choice.plan, candidates[choice.index])


def test_best_execution_prefers_the_profitable_asset() -> None:
    candidates, paths, holdings, mask = _setup()
    choice = select_candidate(
        candidates, "best", paths, holdings, mask,
        transaction_cost=0.001, eta=0.0,
    )
    assert choice.index == 1
    assert choice.diagnostics["best_utility"] > 0
    assert choice.diagnostics["selected_rank"] == 1.0


def test_best_execution_only_uses_valid_rows() -> None:
    candidates, paths, holdings, _ = _setup()
    mask = np.asarray([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    choice = select_candidate(
        candidates, "best", paths, holdings, mask,
        transaction_cost=0.001, eta=0.0,
    )
    assert choice.diagnostics["valid_rows"] == 2.0
    assert choice.index == 1

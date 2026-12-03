import json

import numpy as np
import pandas as pd
import pytest

from fintailflow.experiments.scenario_alignment import load_panel, load_training_bundle, check_range


def fixture_cache(tmp_path):
    frame = pd.DataFrame({"date": pd.bdate_range("2000-01-01", periods=50)})
    market = {"val_end": 20, "cols": ["a", "b"], "horizon": 5}
    panel = np.arange(10 * 4 * 5 * 2, dtype=np.float32).reshape(10, 4, 5, 2)
    path = tmp_path / "run_scenario_cache.npz"
    np.savez(path, test_paths=panel, all_paths=panel)
    (tmp_path / "run_config.json").write_text(json.dumps({
        "training_days": [8], "validation_days": 2, "test_offset": 4, "test_days": 10}))
    return frame, market, path, panel


def test_legacy_panel_slices_by_absolute_date_not_position(tmp_path):
    frame, market, path, panel = fixture_cache(tmp_path)
    assert np.array_equal(load_panel(path, "test_paths", frame, market, 27, 2), panel[3:5])


def test_changing_test_offset_cannot_relabel_legacy_paths(tmp_path):
    frame, market, path, _ = fixture_cache(tmp_path)
    with pytest.raises(ValueError, match="not covered"):
        load_panel(path, "test_paths", frame, market, 20, 10)
    with pytest.raises(ValueError, match="not covered"):
        load_panel(path, "test_paths", frame, market, 30, 10)


def test_exact_cache_dates_reject_reordered_dataset(tmp_path):
    frame, market, path, panel = fixture_cache(tmp_path)
    indices = np.arange(24, 34)
    np.savez(path, test_paths=panel, test_indices=indices,
             test_dates=frame.date.iloc[indices].dt.strftime("%Y-%m-%d").to_numpy(dtype=str))
    bad = frame.copy()
    bad.loc[24, "date"] = pd.Timestamp("1999-01-01")
    with pytest.raises(ValueError, match="dates"):
        load_panel(path, "test_paths", bad, market, 24, 10)


def test_teacher_and_realized_share_absolute_training_slice(tmp_path):
    frame, market, path, panel = fixture_cache(tmp_path)
    teacher = tmp_path / "run_teacher_cache.npz"
    held = np.repeat(np.arange(10)[:, None], 2, axis=1)
    np.savez(teacher, all_holdings=held, all_priors=panel[:, 0], all_targets=panel[:, 1])
    paths, holdings, priors, targets = load_training_bundle(path, teacher, frame, market, 14, 3)
    assert np.array_equal(paths, panel[4:7])
    assert np.array_equal(holdings, held[4:7])
    assert np.array_equal(priors, panel[4:7, 0])
    assert np.array_equal(targets, panel[4:7, 1])


def test_unprovenanced_or_truncated_cache_fails(tmp_path):
    frame, market, path, panel = fixture_cache(tmp_path)
    np.savez(path, test_paths=panel[:4])
    with pytest.raises(ValueError, match="length"):
        load_panel(path, "test_paths", frame, market, 24, 2)
    (tmp_path / "run_config.json").unlink()
    with pytest.raises(ValueError, match="metadata"):
        load_panel(path, "test_paths", frame, market, 24, 2)


@pytest.mark.parametrize("start,count", [(-1, 5), (48, 5), (0, 0)])
def test_bounds_never_wrap_to_1926(start, count):
    with pytest.raises(ValueError, match="outside"):
        check_range(start, count, 50)

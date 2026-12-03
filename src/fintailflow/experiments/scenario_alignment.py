"""Date-checked access to scenario panels and their matching teacher histories.

Legacy caches are accepted only with their original experiment config. Never
reinterpret a cached panel by changing the dates of the realized returns.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def check_range(start: int, count: int, length: int) -> None:
    if start < 0 or count <= 0 or start + count > length:
        raise ValueError(f"date range [{start}, {start + count}) outside [0, {length})")


def source_config(cache_path: str | Path) -> dict:
    path = Path(cache_path)
    for suffix in ("_scenario_cache.npz", "_teacher_cache.npz"):
        if path.name.endswith(suffix):
            config = path.with_name(path.name[:-len(suffix)] + "_config.json")
            if config.exists():
                return json.loads(config.read_text(encoding="utf-8"))
    raise ValueError(f"cache lacks dated metadata and original source config: {path}")


def panel_indices(cache, key: str, cache_path: str | Path, frame: pd.DataFrame,
                  market: dict) -> np.ndarray:
    count = len(cache[key])
    index_key = "all_indices" if key == "all_paths" else "test_indices"
    date_key = "all_dates" if key == "all_paths" else "test_dates"
    if index_key in cache:
        indices = np.asarray(cache[index_key], dtype=np.int64)
        if date_key not in cache:
            raise ValueError("indexed caches must also store their exact dates")
    else:
        config = source_config(cache_path)
        if key == "all_paths":
            lengths = config["training_days"]
            if isinstance(lengths, str):
                lengths = [int(x) for x in lengths.split(",")]
            elif isinstance(lengths, int):
                lengths = [lengths]
            expected = max(lengths) + int(config["validation_days"])
            start = int(market["val_end"]) - expected
        elif key == "test_paths":
            expected = int(config["test_days"])
            start = int(market["val_end"]) + int(config["test_offset"])
        else:
            raise ValueError(f"unknown panel {key}")
        if count != expected:
            raise ValueError(f"{key}: length {count} differs from source config {expected}")
        indices = np.arange(start, start + count)
    if len(indices) != count or count == 0 or not np.all(np.diff(indices) == 1):
        raise ValueError("cache indices must be nonempty, contiguous, and match panel length")
    check_range(int(indices[0]), count, len(frame))
    if date_key in cache:
        expected_dates = frame.date.iloc[indices].dt.strftime("%Y-%m-%d").to_numpy()
        if not np.array_equal(np.asarray(cache[date_key]).astype(str), expected_dates):
            raise ValueError("cache dates do not match the current return dataset")
    if "asset_columns" in cache and list(cache["asset_columns"].astype(str)) != list(market["cols"]):
        raise ValueError("cache asset order differs from the market checkpoint")
    if cache[key].shape[-2:] != (int(market.get("horizon", 1)), len(market["cols"])):
        raise ValueError("scenario horizon/assets differ from the market checkpoint")
    return indices


def load_panel(cache_path: str | Path, key: str, frame: pd.DataFrame, market: dict,
               start: int, count: int, scenarios: int | None = None) -> np.ndarray:
    check_range(start, count, len(frame))
    with np.load(cache_path, allow_pickle=False) as cache:
        indices = panel_indices(cache, key, cache_path, frame, market)
        offset = start - int(indices[0])
        if offset < 0 or offset + count > len(indices):
            raise ValueError(
                f"requested [{start}, {start + count}) not covered by {key} "
                f"[{indices[0]}, {indices[-1] + 1}); generate a dated panel for this interval"
            )
        panel = cache[key]
        if scenarios is not None and panel.shape[1] < scenarios:
            raise ValueError("cache has too few independent proposal/scoring scenarios")
        return panel[offset:offset + count, :scenarios].astype(np.float32)


def load_training_bundle(scenario_cache: str | Path, teacher_cache: str | Path,
                         frame: pd.DataFrame, market: dict, start: int, count: int,
                         scenarios: int | None = None) -> tuple[np.ndarray, ...]:
    paths = load_panel(scenario_cache, "all_paths", frame, market, start, count, scenarios)
    with np.load(scenario_cache, allow_pickle=False) as cache:
        indices = panel_indices(cache, "all_paths", scenario_cache, frame, market)
    with np.load(teacher_cache, allow_pickle=False) as teacher:
        if "all_indices" in teacher:
            if not np.array_equal(teacher["all_indices"], indices):
                raise ValueError("teacher and scenario dates differ")
            dates = frame.date.iloc[indices].dt.strftime("%Y-%m-%d").to_numpy()
            if "all_dates" not in teacher or not np.array_equal(teacher["all_dates"].astype(str), dates):
                raise ValueError("teacher lacks matching exact dates")
        else:
            # Legacy teacher and scenarios must be the products of ONE source run.
            left, right = Path(scenario_cache), Path(teacher_cache)
            if (left.parent != right.parent or
                    left.name.removesuffix("_scenario_cache.npz") !=
                    right.name.removesuffix("_teacher_cache.npz") or
                    source_config(left) != source_config(right)):
                raise ValueError("legacy teacher/scenario provenance mismatch")
        offset = start - int(indices[0])
        rows = []
        for key in ("all_holdings", "all_priors", "all_targets"):
            if len(teacher[key]) != len(indices):
                raise ValueError(f"teacher {key} has a different date count")
            rows.append(teacher[key][offset:offset + count].astype(np.float32))
    return (paths, *rows)

"""Compare generated asset-combination modes between BC and SFT.

For a fixed set of validation states and one shared noise bank, classify each
generated plan by its top-k asset combination, then compare:

* per-state mode proportions for BC and SFT;
* total-variation distance between BC and SFT at each state;
* between-state TV distance within each model.  A larger SFT value means the
  mode proportions are more state-dependent, i.e. the condition guides mode
  selection more strongly.

No training and no realised returns are used.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_conditional_rolling_strict as legacy
import run_cpre_continue as cpre
import run_cpre_multimodal as runner
from fintailflow.experiments.ewma_teacher import risk_budget_moments
from fintailflow.experiments.multimodal_diagnostics import sample_flow_plans

HORIZON, ASSETS = legacy.HORIZON, legacy.ASSETS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", default="artifacts/multimodal_teacher_v2")
    parser.add_argument("--out", default=None)
    parser.add_argument("--states", type=int, default=8)
    parser.add_argument("--noises", type=int, default=128)
    parser.add_argument("--mode-size", type=int, default=4)
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="label=path. Defaults to BC, SFT selected, SFT r1.")
    parser.add_argument("--seed", type=int, default=None)
    return parser


def _checkpoints(options, ctx) -> list[tuple[str, Path]]:
    if options.checkpoint:
        result = []
        for item in options.checkpoint:
            label, path = item.split("=", 1) if "=" in item else (Path(item).stem, item)
            result.append((label, Path(path)))
        return result
    candidates = [
        ("BC", ctx["out"] / "selected.pt"),
        ("SFT-selected", ctx["out"] / "sft" / "selected.pt"),
        ("SFT-r1", ctx["out"] / "sft" / "r1.pt"),
    ]
    return [(label, path) for label, path in candidates if path.exists()]


def _validation_states(ctx, count: int) -> list[dict]:
    settings = ctx["settings"]
    moments = risk_budget_moments(ctx["raw"], 0.94)
    records = legacy.collect_student(
        ctx["B"], *ctx["gate"], *ctx["val"], ctx["raw"], moments,
        len(ctx["val"][0]), settings.seed, settings, ctx["device"],
        start_index=settings.val_start,
    )[0]
    birth = [row for row in records
             if int(row["mask"].sum()) == HORIZON and row["action"] == "REVISE"]
    if not birth:
        raise ValueError("no plan-birth validation states")
    number = min(count, len(birth))
    indices = (np.linspace(0, len(birth) - 1, number).astype(int)
               if number > 1 else np.asarray([0]))
    return [birth[int(index)] for index in indices]


def _modes(plans, mode_size: int) -> list[tuple[int, ...]]:
    return [tuple(sorted(np.argsort(-plan[0])[:mode_size].tolist()))
            for plan in plans]


def _distribution(modes, mode_size: int) -> dict[tuple[int, ...], float]:
    counts = Counter(modes)
    total = sum(counts.values())
    return {key: value / total for key, value in counts.items()}


def _tv(left: dict, right: dict) -> float:
    keys = set(left) | set(right)
    return 0.5 * sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)


def main() -> None:
    options = build_parser().parse_args()
    ctx = runner.load_setup(SimpleNamespace(
        fold=options.fold, device=options.device, out_root=options.run_root, seed=None))
    settings, device = ctx["settings"], ctx["device"]
    output = (Path(options.out) if options.out
              else ctx["out"] / "mode_probabilities")
    output.mkdir(parents=True, exist_ok=True)
    seed = int(options.seed if options.seed is not None else settings.seed)
    states = _validation_states(ctx, options.states)
    generator = torch.Generator(device=device).manual_seed(seed + 910_000)
    noise = torch.randn(
        1, options.noises, HORIZON, ASSETS, generator=generator,
        device=device, dtype=torch.float32).cpu().numpy()

    distributions = {}
    rows = []
    for label, path in _checkpoints(options, ctx):
        flow = cpre.load_flow(ctx["B"], path, device)[0]
        per_state = []
        for row, state in enumerate(states):
            plans, _ = sample_flow_plans(
                flow, state, state["panel"], settings,
                samples=options.noises, seed=seed + row, device=device,
                initial_noise=noise,
            )
            modes = _modes(plans, options.mode_size)
            distribution = _distribution(modes, options.mode_size)
            per_state.append(distribution)
            for mode, probability in sorted(distribution.items(),
                                            key=lambda item: -item[1]):
                rows.append(dict(
                    checkpoint=label, state=row,
                    date=str(legacy.raw_date(int(state["index"]))),
                    mode=",".join(legacy.ETF10[index] for index in mode),
                    probability=probability, count=int(round(
                        probability * options.noises)),
                ))
        distributions[label] = per_state

    labels = list(distributions)
    comparison = []
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1:]:
            per_state_tv = [
                _tv(left_dist, right_dist)
                for left_dist, right_dist in zip(
                    distributions[left], distributions[right], strict=True)
            ]
            comparison.append(dict(
                left=left, right=right,
                tv_mean=float(np.mean(per_state_tv)),
                tv_min=float(np.min(per_state_tv)),
                tv_max=float(np.max(per_state_tv)),
            ))

    between = {}
    for label, per_state in distributions.items():
        values = [
            _tv(per_state[left], per_state[right])
            for left in range(len(per_state))
            for right in range(left + 1, len(per_state))
        ]
        between[label] = dict(
            between_state_tv_mean=float(np.mean(values)) if values else 0.0,
            between_state_tv_max=float(np.max(values)) if values else 0.0,
        )

    summary = []
    for label, per_state in distributions.items():
        # Pooled mode distribution across states.
        pooled = Counter()
        for distribution in per_state:
            for mode, probability in distribution.items():
                pooled[mode] += probability / len(per_state)
        pooled_total = sum(pooled.values())
        pooled = {mode: value / pooled_total for mode, value in pooled.items()}
        summary.append(dict(
            checkpoint=label,
            distinct_modes=len(pooled),
            mode_entropy=float(-sum(value * np.log(max(value, 1e-12))
                                    for value in pooled.values())),
            top_mode=",".join(legacy.ETF10[index]
                              for index in max(pooled, key=pooled.get)),
            top_mode_probability=float(max(pooled.values())),
            **between[label],
        ))

    pd.DataFrame(rows).to_csv(output / "mode_probabilities.csv", index=False)
    pd.DataFrame(comparison).to_csv(output / "bc_sft_tv.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "mode_summary.csv", index=False)
    (output / "config.json").write_text(json.dumps(vars(options), indent=2) + "\n")

    print("MODE SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print("\nBC vs SFT TOTAL-VARIATION")
    print(pd.DataFrame(comparison).to_string(index=False), flush=True)
    if len(labels) >= 2 and "BC" in distributions and labels[-1] in distributions:
        print("\nPER-STATE TOP MODES")
        for row, state in enumerate(states):
            print(f"{row} {legacy.raw_date(int(state['index']))}")
            for label in labels:
                distribution = distributions[label][row]
                top = sorted(distribution.items(), key=lambda item: -item[1])[:3]
                text = " | ".join(
                    f"{','.join(legacy.ETF10[index] for index in mode)} "
                    f"{probability:.3f}" for mode, probability in top)
                print(f"  {label}: {text}")


if __name__ == "__main__":
    main()

"""Does the generated policy actually use its conditioning information?

No training.  For a fixed set of validation states and one shared noise bank:

* within-state noise dispersion: same condition, different initial noise;
* between-state dispersion: same noise, different market/condition;
* condition-shuffle effect: same noise, condition taken from another state;
* component shocks: scenario drift, feedback sign flip, holdings shift.

If the flow ignores its condition, between-state and shuffle effects collapse
to the within-state noise level.  If it uses the condition, the same noise
produces a different plan when the state changes, and the shuffled plan moves
toward the destination state's plan.
"""
from __future__ import annotations

import argparse
import json
import sys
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
from fintailflow.experiments.multimodal_diagnostics import (
    pca_projection,
    sample_flow_plans,
)

HORIZON, ASSETS = legacy.HORIZON, legacy.ASSETS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", default="artifacts/multimodal_teacher_v2")
    parser.add_argument("--out", default=None)
    parser.add_argument("--states", type=int, default=24)
    parser.add_argument("--noises", type=int, default=64)
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="label=path. Defaults to B0, multimodal-BC, NFT r2.")
    parser.add_argument("--seed", type=int, default=None)
    return parser


def _checkpoints(options, ctx) -> list[tuple[str, Path]]:
    if options.checkpoint:
        result = []
        for item in options.checkpoint:
            label, path = item.split("=", 1) if "=" in item else (Path(item).stem, item)
            result.append((label, Path(path)))
        return result
    tag = options.fold.replace("fold", "")
    source = f"artifacts/etf10_wf_{tag}_conditional_rolling_tempmid"
    candidates = [("B0:single-teacher-FM", Path(source + "_fm_only.pt")),
                  ("multimodal-BC", ctx["out"] / "selected.pt"),
                  ("multimodal-NFT-r2", ctx["out"] / "nft" / "r2.pt")]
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


def _sample(flow, record, settings, device, noise, seed):
    plans, _ = sample_flow_plans(
        flow, record, record["panel"], settings, samples=len(noise[0]),
        seed=seed, device=device, initial_noise=noise,
    )
    return plans


def _with(record, **changes) -> dict:
    result = dict(record)
    result.update(changes)
    return result


def _first_day_l1(left, right) -> np.ndarray:
    return np.abs(left - right).sum(-1)


def _metrics(plans, shuffled, scenario_shock, feedback_flip, holdings_shift):
    # plans: [N, K, H, A]
    first = plans[:, :, 0]
    count, noises = first.shape[:2]
    within = []
    for state in range(count):
        for left in range(noises):
            for right in range(left + 1, noises):
                within.append(_first_day_l1(first[state, left], first[state, right]))
    between = []
    for left in range(count):
        for right in range(left + 1, count):
            for noise in range(noises):
                between.append(_first_day_l1(first[left, noise], first[right, noise]))
    grand = first.reshape(-1, ASSETS).mean(axis=0)
    state_means = first.mean(axis=1)
    between_ss = noises * np.square(state_means - grand).sum()
    within_ss = np.square(first - state_means[:, None]).sum()
    eta_squared = float(between_ss / max(between_ss + within_ss, 1e-12))

    shuffle_values = []
    destination_matches = 0
    total = 0
    for state in range(count):
        destination = (state + 1) % count
        for noise in range(noises):
            shuffled_plan = shuffled[state, noise, 0]
            correct_plan = first[state, noise]
            destination_plan = first[destination, noise]
            shuffle_values.append(float(np.abs(shuffled_plan - correct_plan).sum()))
            total += 1
            if (np.abs(shuffled_plan - destination_plan).sum()
                    < np.abs(shuffled_plan - correct_plan).sum()):
                destination_matches += 1

    within_value = float(np.mean(within)) if within else 0.0
    between_value = float(np.mean(between)) if between else 0.0
    shuffle_value = float(np.mean(shuffle_values)) if shuffle_values else 0.0
    shock_value = float(np.mean([
        np.abs(scenario_shock[state, noise, 0] - first[state, noise]).sum()
        for state in range(count) for noise in range(noises)]))
    feedback_value = float(np.mean([
        np.abs(feedback_flip[state, noise, 0] - first[state, noise]).sum()
        for state in range(count) for noise in range(noises)]))
    holdings_value = float(np.mean([
        np.abs(holdings_shift[state, noise, 0] - first[state, noise]).sum()
        for state in range(count) for noise in range(noises)]))
    return {
        "states": count, "noises": noises,
        "within_state_l1": within_value,
        "between_state_l1": between_value,
        "between_to_within": between_value / max(within_value, 1e-12),
        "eta_squared_first_day": eta_squared,
        "state_mean_pair_l1": float(np.mean([
            np.abs(state_means[left] - state_means[right]).sum()
            for left in range(count) for right in range(left + 1, count)
        ])) if count > 1 else 0.0,
        "condition_shuffle_l1": shuffle_value,
        "shuffle_to_within": shuffle_value / max(within_value, 1e-12),
        "shuffle_to_between": shuffle_value / max(between_value, 1e-12),
        "shuffle_matches_destination_fraction": destination_matches / max(total, 1),
        "scenario_shock_l1": shock_value,
        "feedback_flip_l1": feedback_value,
        "holdings_shift_l1": holdings_value,
        "scenario_shock_to_within": shock_value / max(within_value, 1e-12),
        "feedback_flip_to_within": feedback_value / max(within_value, 1e-12),
        "holdings_shift_to_within": holdings_value / max(within_value, 1e-12),
    }


def main() -> None:
    options = build_parser().parse_args()
    ctx = runner.load_setup(SimpleNamespace(
        fold=options.fold, device=options.device, out_root=options.run_root, seed=None))
    settings, device = ctx["settings"], ctx["device"]
    output = (Path(options.out) if options.out
              else ctx["out"] / "conditioning_audit")
    output.mkdir(parents=True, exist_ok=True)
    seed = int(options.seed if options.seed is not None else settings.seed)
    records = _validation_states(ctx, options.states)
    noise_generator = torch.Generator(device=device).manual_seed(seed + 710_000)
    noise = torch.randn(
        1, options.noises, HORIZON, ASSETS, generator=noise_generator,
        device=device, dtype=torch.float32).cpu().numpy()
    np.savez_compressed(output / "states.npz",
                        indices=np.asarray([r["index"] for r in records]),
                        holdings=np.stack([r["holdings"] for r in records]),
                        panel=np.stack([r["panel"] for r in records]),
                        feedback=np.stack([r["feedback"] for r in records]))
    np.savez_compressed(output / "noise.npz", noise=noise)

    summary = []
    for label, path in _checkpoints(options, ctx):
        flow = cpre.load_flow(ctx["B"], path, device)[0]
        correct = np.stack([
            _sample(flow, record, settings, device, noise, seed + row)
            for row, record in enumerate(records)
        ])
        shuffled = np.stack([
            _sample(flow, _with(record, panel=records[(row + 1) % len(records)]["panel"],
                                feedback=records[(row + 1) % len(records)]["feedback"],
                                holdings=records[(row + 1) % len(records)]["holdings"],
                                base=records[(row + 1) % len(records)]["base"],
                                mask=records[(row + 1) % len(records)]["mask"]),
                   settings, device, noise, seed + row)
            for row, record in enumerate(records)
        ])
        scenario_shock = []
        feedback_flip = []
        holdings_shift = []
        for row, record in enumerate(records):
            panel = np.asarray(record["panel"]).copy()
            panel[:, :, 0] += 0.01
            scenario_shock.append(_sample(
                flow, _with(record, panel=panel), settings, device, noise, seed + row))
            feedback_flip.append(_sample(
                flow, _with(record, feedback=-np.asarray(record["feedback"])),
                settings, device, noise, seed + row))
            holdings = np.asarray(record["holdings"]).copy()
            shift = min(0.10, float(holdings[0]))
            holdings[0] -= shift
            holdings[1] += shift
            holdings_shift.append(_sample(
                flow, _with(record, holdings=holdings), settings, device, noise, seed + row))
        metrics = _metrics(
            correct, shuffled, np.stack(scenario_shock),
            np.stack(feedback_flip), np.stack(holdings_shift))
        metrics.update(label=label, checkpoint=str(path))
        summary.append(metrics)

        means = correct[:, :, 0].mean(axis=1)
        projection, explained = pca_projection(means.reshape(len(records), -1), 2)
        pd.DataFrame({
            "state": np.arange(len(records)),
            "index": [int(record["index"]) for record in records],
            "date": [str(legacy.raw_date(int(record["index"]))) for record in records],
            "pc1": projection[:, 0], "pc2": projection[:, 1],
            "pc1_explained": explained[0], "pc2_explained": explained[1],
        }).to_csv(output / f"state_pca_{label.replace(':', '_')}.csv", index=False)
        np.savez_compressed(output / f"plans_{label.replace(':', '_')}.npz",
                            correct=correct, shuffled=shuffled)
        print({"label": label, **metrics}, flush=True)

    frame = pd.DataFrame(summary)
    frame.to_csv(output / "conditioning_summary.csv", index=False)
    (output / "config.json").write_text(json.dumps(vars(options), indent=2) + "\n")
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

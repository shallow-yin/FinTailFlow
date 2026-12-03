"""Experiment A: does the 20-day reward ordering guide mode selection?

No training.  Fixed states and fixed candidate modes are used throughout:

1. Generate K modes from the pre-SFT multi-modal BC at each state.
2. Score every mode with the same 20-day closed-loop reward and a fixed BC
   continuation.  The reward is a property of the state/mode, not of the
   model being tested.
3. Estimate each model's mode probabilities by sampling M plans and assigning
   each sample to the nearest fixed mode.
4. Training alignment: Corr(Delta p_k(s), R_k(s)).
5. Validation alignment: does the same mode preference predict the actual
   non-overlapping 20-day net reward in an independent validation window?

Validation future returns are used only to score the fixed modes after the
model's preference has been formed from the state.  They are never used to
construct a decision or select a checkpoint.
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
import run_multimodal_sft as sft
from fintailflow.experiments.closed_loop_residual_nft import candidate_rewards
from fintailflow.experiments.ewma_teacher import risk_budget_moments
from fintailflow.experiments.multimodal_diagnostics import sample_flow_plans

HORIZON, ASSETS = legacy.HORIZON, legacy.ASSETS
BRANCH_DAYS = 20


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", default="artifacts/multimodal_teacher_v2")
    parser.add_argument("--out", default=None)
    parser.add_argument("--states", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sft-checkpoint", action="append", default=[],
                        help="label=path. Defaults to SFT selected and r3.")
    return parser


def _checkpoints(ctx, options) -> list[tuple[str, Path]]:
    if options.sft_checkpoint:
        result = []
        for item in options.sft_checkpoint:
            label, path = item.split("=", 1) if "=" in item else (Path(item).stem, item)
            result.append((label, Path(path)))
        return result
    candidates = [("SFT-selected", ctx["out"] / "sft" / "selected.pt"),
                  ("SFT-r3", ctx["out"] / "sft" / "r3.pt")]
    return [(label, path) for label, path in candidates if path.exists()]


def _collect_validation_states(flow, ctx) -> list[dict]:
    settings = ctx["settings"]
    moments = risk_budget_moments(ctx["raw"], 0.94)
    return legacy.collect_student(
        flow, *ctx["gate"], *ctx["val"], ctx["raw"], moments,
        len(ctx["val"][0]), settings.seed, settings, ctx["device"],
        start_index=settings.val_start,
    )[0]


def _select_nonoverlap(states: list[dict], start: int, days: int, count: int,
                       branch: int = BRANCH_DAYS) -> list[dict]:
    eligible = [row for row in states
                if int(row["mask"].sum()) == HORIZON and row["action"] == "REVISE"
                and int(row["index"]) - start + branch <= days]
    if not eligible:
        raise ValueError("no eligible plan-birth states")
    positions = np.linspace(0, len(eligible) - 1, min(count, len(eligible))).astype(int)
    chosen, last = [], -10**9
    for position in positions:
        for row in eligible[position:]:
            local = int(row["index"]) - start
            if local - last >= branch:
                chosen.append(row)
                last = local
                break
    if not chosen:
        raise ValueError("no non-overlapping states selected")
    return chosen


def _mode_set(flow, states, settings, count, noise, device) -> np.ndarray:
    plans = []
    for row, state in enumerate(states):
        plans.append(sample_flow_plans(
            flow, state, state["panel"], settings, samples=count,
            seed=settings.seed + 1000 + row, device=device,
            initial_noise=noise,
        )[0])
    return np.stack(plans)


def _rewards(continuation, split, start, states, plans, noises, settings, device):
    paths, feedback, realized = split
    local = np.asarray([int(row["index"]) - start for row in states])
    holdings = np.zeros((len(paths), ASSETS), np.float32)
    base = np.zeros((len(paths), HORIZON, ASSETS), np.float32)
    masks = np.zeros((len(paths), HORIZON), np.float32)
    holdings[local] = np.stack([row["holdings"] for row in states])
    base[local] = np.stack([row["base"] for row in states])
    masks[local] = np.stack([row["mask"] for row in states])
    reward_args = legacy.reward_args(settings, device)
    reward_args.branch_days = BRANCH_DAYS
    return candidate_rewards(
        plans, local, continuation, None, paths, holdings, base, masks,
        feedback, realized, 0.0, reward_args, device,
        candidate_noises=noises,
    )


def _mode_probabilities(model, states, fixed_plans, settings, count, noise,
                        device) -> np.ndarray:
    probabilities = np.zeros((len(states), len(fixed_plans[0])), np.float64)
    for row, state in enumerate(states):
        plans, _ = sample_flow_plans(
            model, state, state["panel"], settings, samples=count,
            seed=settings.seed + 2000 + row, device=device, initial_noise=noise)
        distance = np.abs(
            plans[:, 0, None, :] - fixed_plans[row, None, :, 0, :]).sum(-1)
        assignment = distance.argmin(axis=1)
        counts = np.bincount(assignment, minlength=len(fixed_plans[0]))
        probabilities[row] = counts / count
    return probabilities


def _spearman(left, right) -> float:
    left_rank = pd.Series(left).rank(method="average").to_numpy()
    right_rank = pd.Series(right).rank(method="average").to_numpy()
    if left_rank.std() <= 1e-12 or right_rank.std() <= 1e-12:
        return float("nan")
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _correlations(p_left, p_right, rewards, states_count) -> dict:
    left = np.asarray(p_left).reshape(-1)
    right = np.asarray(p_right).reshape(-1)
    reward = np.asarray(rewards).reshape(-1)
    result = {}
    for name, values in (("dp", left), ("p_sft", right)):
        if values.std() > 1e-12 and reward.std() > 1e-12:
            result[f"pearson_{name}_reward"] = float(np.corrcoef(values, reward)[0, 1])
            result[f"spearman_{name}_reward"] = _spearman(values, reward)
        else:
            result[f"pearson_{name}_reward"] = float("nan")
            result[f"spearman_{name}_reward"] = float("nan")
    per_state = []
    for row in range(states_count):
        per_state.append(_spearman(right[row] - left[row], reward[row]))
    result["per_state_spearman_dp_reward_mean"] = float(np.nanmean(per_state))
    return result


def _mass_metrics(p_bc, p_sft, rewards) -> dict:
    expected_bc, expected_sft, expected_uniform = [], [], []
    high_low, top_percentile_sft, top_percentile_bc = [], [], []
    for row in range(len(rewards)):
        order = np.argsort(rewards[row])
        quartile = max(1, len(order) // 4)
        low, high = order[:quartile], order[-quartile:]
        high_low.append(p_sft[row, high].sum() - p_sft[row, low].sum())
        expected_bc.append(float(p_bc[row] @ rewards[row]))
        expected_sft.append(float(p_sft[row] @ rewards[row]))
        expected_uniform.append(float(rewards[row].mean()))
        rank = np.empty(len(order))
        rank[order] = np.arange(len(order)) / max(len(order) - 1, 1)
        top_percentile_sft.append(float(rank[p_sft[row].argmax()]))
        top_percentile_bc.append(float(rank[p_bc[row].argmax()]))
    return dict(
        expected_reward_bc=float(np.mean(expected_bc)),
        expected_reward_sft=float(np.mean(expected_sft)),
        expected_reward_uniform=float(np.mean(expected_uniform)),
        expected_gap_sft_minus_uniform=float(
            np.mean(expected_sft) - np.mean(expected_uniform)),
        expected_gap_sft_minus_bc=float(
            np.mean(expected_sft) - np.mean(expected_bc)),
        high_minus_low_mass_mean=float(np.mean(high_low)),
        top_mode_reward_percentile_sft=float(np.mean(top_percentile_sft)),
        top_mode_reward_percentile_bc=float(np.mean(top_percentile_bc)),
    )


def main() -> None:
    options = build_parser().parse_args()
    ctx = runner.load_setup(SimpleNamespace(
        fold=options.fold, device=options.device, out_root=options.run_root, seed=None))
    settings, device = ctx["settings"], ctx["device"]
    settings.seed = int(options.seed if options.seed is not None else settings.seed)
    settings.branch_days = BRANCH_DAYS
    output = (Path(options.out) if options.out
              else ctx["out"] / "reward_alignment")
    output.mkdir(parents=True, exist_ok=True)
    bc = runner._load_flow_from(ctx["B"], ctx["out"] / "selected.pt", device)

    train_records = runner.collect_policy_states(bc, ctx)
    train_states = _select_nonoverlap(
        train_records, settings.train_start, len(ctx["train"][0]), options.states)
    val_records = _collect_validation_states(bc, ctx)
    val_states = _select_nonoverlap(
        val_records, settings.val_start, len(ctx["val"][0]), options.states)
    print("STATES", json.dumps(dict(
        train=[str(legacy.raw_date(int(row["index"]))) for row in train_states],
        validation=[str(legacy.raw_date(int(row["index"]))) for row in val_states],
    )), flush=True)

    candidate_generator = torch.Generator(device=device).manual_seed(
        settings.seed + 940_000)
    candidate_noise = torch.randn(
        1, options.candidates, HORIZON, ASSETS, generator=candidate_generator,
        device=device, dtype=torch.float32).cpu().numpy()
    sample_generator = torch.Generator(device=device).manual_seed(
        settings.seed + 950_000)
    sample_noise = torch.randn(
        1, options.samples, HORIZON, ASSETS, generator=sample_generator,
        device=device, dtype=torch.float32).cpu().numpy()

    outputs = {}
    per_state_rows = []
    for split_name, states, split, start, days in (
            ("train", train_states, ctx["train"], settings.train_start,
             len(ctx["train"][0])),
            ("validation", val_states, ctx["val"], settings.val_start,
             len(ctx["val"][0]))):
        noise = np.repeat(candidate_noise, len(states), axis=0)
        fixed = _mode_set(bc, states, settings, options.candidates,
                          candidate_noise, device)
        rewards = _rewards(bc, split, start, states, fixed, noise,
                           settings, device)
        p_bc = _mode_probabilities(
            bc, states, fixed, settings, options.samples, sample_noise, device)
        outputs[split_name] = {
            "fixed_plans": fixed, "rewards": rewards, "p_bc": p_bc,
            "noise": noise,
        }
        for label, path in _checkpoints(ctx, options):
            model = runner._load_flow_from(ctx["B"], path, device)
            p_sft = _mode_probabilities(
                model, states, fixed, settings, options.samples, sample_noise, device)
            corr = _correlations(p_bc, p_sft, rewards, len(states))
            mass = _mass_metrics(p_bc, p_sft, rewards)
            outputs[split_name][label] = {
                "p_sft": p_sft, "corr": corr, "mass": mass,
            }
            for row, state in enumerate(states):
                order = np.argsort(rewards[row])
                rank = np.empty(len(order))
                rank[order] = np.arange(len(order)) / max(len(order) - 1, 1)
                per_state_rows.append(dict(
                    split=split_name, checkpoint=label, state=row,
                    date=str(legacy.raw_date(int(state["index"]))),
                    reward_mean=float(rewards[row].mean()),
                    reward_std=float(rewards[row].std()),
                    p_bc_entropy=float(-(p_bc[row] * np.log(
                        np.maximum(p_bc[row], 1e-12))).sum()),
                    p_sft_entropy=float(-(p_sft[row] * np.log(
                        np.maximum(p_sft[row], 1e-12))).sum()),
                    dp_l1=float(np.abs(p_sft[row] - p_bc[row]).sum()),
                    top_rank_sft=float(rank[p_sft[row].argmax()]),
                    top_rank_bc=float(rank[p_bc[row].argmax()]),
                ))
            print(json.dumps({
                "split": split_name, "checkpoint": label,
                **corr, **mass,
            }), flush=True)

    summary = []
    for split_name in ("train", "validation"):
        for label, path in _checkpoints(ctx, options):
            entry = {"split": split_name, "checkpoint": label,
                     **outputs[split_name][label]["corr"],
                     **outputs[split_name][label]["mass"]}
            summary.append(entry)
    frame = pd.DataFrame(summary)
    frame.to_csv(output / "reward_alignment_summary.csv", index=False)
    pd.DataFrame(per_state_rows).to_csv(output / "reward_alignment_per_state.csv",
                                        index=False)
    checkpoint_labels = [label for label, _path in _checkpoints(ctx, options)]
    for split_name, data in outputs.items():
        np.savez_compressed(
            output / f"{split_name}_modes.npz",
            fixed_plans=data["fixed_plans"], rewards=data["rewards"],
            p_bc=data["p_bc"], noise=data["noise"],
            **{f"p_{label.replace(':', '_')}": data[label]["p_sft"]
               for label in checkpoint_labels},
        )
    (output / "config.json").write_text(json.dumps(vars(options), indent=2) + "\n")
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

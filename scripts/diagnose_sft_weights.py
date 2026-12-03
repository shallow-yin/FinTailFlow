"""Print SFT endpoint-weight diagnostics for BC and SFT checkpoints.

For each checkpoint, replicate the SFT round exactly:

    generate 32 candidates for each training state,
    roll each candidate through the same 20-day training environment,
    A_k = R_k - mean_j R_j,
    q_k = softmax(A_k / T),

then report per-state max weight, min weight, max/min, ESS = 1/sum(q^2),
normalised ESS, entropy, and top-weight mass.  This checks whether the SFT
target distribution is actually non-uniform.

No training and no test data are used.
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

import run_cpre_continue as cpre
import run_cpre_multimodal as runner
import run_multimodal_sft as sft
from fintailflow.experiments.closed_loop_residual_nft import candidate_rewards


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="fold00")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", default="artifacts/multimodal_teacher_v2")
    parser.add_argument("--out", default=None)
    parser.add_argument("--states", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="label=path. Defaults to BC and SFT selected.")
    parser.add_argument("--seed", type=int, default=None)
    return parser


def _checkpoints(options, ctx) -> list[tuple[str, Path]]:
    if options.checkpoint:
        result = []
        for item in options.checkpoint:
            label, path = item.split("=", 1) if "=" in item else (Path(item).stem, item)
            result.append((label, Path(path)))
        return result
    candidates = [("BC", ctx["out"] / "selected.pt"),
                  ("SFT-selected", ctx["out"] / "sft" / "selected.pt")]
    return [(label, path) for label, path in candidates if path.exists()]


def main() -> None:
    options = build_parser().parse_args()
    ctx = runner.load_setup(SimpleNamespace(
        fold=options.fold, device=options.device, out_root=options.run_root, seed=None))
    settings, device = ctx["settings"], ctx["device"]
    settings.seed = int(options.seed if options.seed is not None else settings.seed)
    settings.branch_days = sft.BRANCH_DAYS
    output = (Path(options.out) if options.out
              else ctx["out"] / "sft_weight_audit")
    output.mkdir(parents=True, exist_ok=True)
    reward_args = sft.legacy.reward_args(settings, device)
    reward_args.branch_days = sft.BRANCH_DAYS
    generator = torch.Generator(device=device).manual_seed(settings.seed + 930_000)

    per_state_rows = []
    summary_rows = []
    for label, path in _checkpoints(options, ctx):
        flow = runner._load_flow_from(ctx["B"], path, device)
        records = runner.collect_policy_states(flow, ctx)
        selected = sft._select_states(records, settings, options.states)
        tensors, _ = sft._tensors(selected, device)
        local, reward_holdings, reward_base, reward_mask = sft._reward_arrays(
            selected, settings, ctx["train"][0])
        condition, noise, plans = sft._candidates(
            flow, tensors, settings, options.candidates, device, generator)
        rewards = candidate_rewards(
            plans.detach().cpu().numpy(), local, flow, None, ctx["train"][0],
            reward_holdings, reward_base, reward_mask, ctx["train"][1],
            ctx["train"][2], 0.0, reward_args, device,
            candidate_noises=noise.cpu().numpy())
        advantages, weights = sft._weights(rewards, options.temperature)
        ess = 1.0 / np.square(weights).sum(axis=1)
        entropy = -(weights * np.log(np.maximum(weights, 1e-12))).sum(axis=1)
        top_mass = np.sort(weights, axis=1)[:, -5:].sum(axis=1)
        for row, state in enumerate(selected):
            per_state_rows.append(dict(
                checkpoint=label, state=row,
                date=str(sft.legacy.raw_date(int(state["index"]))),
                index=int(state["index"]),
                weight_max=float(weights[row].max()),
                weight_min=float(weights[row].min()),
                max_min_ratio=float(weights[row].max()
                                    / max(weights[row].min(), 1e-12)),
                ess=float(ess[row]),
                ess_fraction=float(ess[row] / options.candidates),
                entropy=float(entropy[row]),
                uniform_entropy=float(np.log(options.candidates)),
                top5_mass=float(top_mass[row]),
                uniform_weight=float(1.0 / options.candidates),
                weight_over_uniform=float(weights[row].max()
                                          * options.candidates),
                reward_mean=float(rewards[row].mean()),
                reward_std=float(rewards[row].std()),
            ))
        summary_rows.append(dict(
            checkpoint=label,
            weight_max_mean=float(weights.max(axis=1).mean()),
            weight_max_median=float(np.median(weights.max(axis=1))),
            weight_min_mean=float(weights.min(axis=1).mean()),
            weight_min_median=float(np.median(weights.min(axis=1))),
            max_min_ratio_mean=float(np.mean(
                weights.max(axis=1) / np.maximum(weights.min(axis=1), 1e-12))),
            ess_mean=float(ess.mean()),
            ess_fraction_mean=float((ess / options.candidates).mean()),
            entropy_mean=float(entropy.mean()),
            uniform_entropy=float(np.log(options.candidates)),
            top5_mass_mean=float(top_mass.mean()),
            uniform_weight=float(1.0 / options.candidates),
        ))
        print({"checkpoint": label,
               "weight_max_mean": float(weights.max(axis=1).mean()),
               "weight_min_mean": float(weights.min(axis=1).mean()),
               "ess_mean": float(ess.mean()),
               "ess_fraction_mean": float((ess / options.candidates).mean()),
               "entropy_mean": float(entropy.mean())}, flush=True)

    pd.DataFrame(per_state_rows).to_csv(output / "per_state_weights.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(output / "weight_summary.csv", index=False)
    (output / "config.json").write_text(json.dumps(vars(options), indent=2) + "\n")
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

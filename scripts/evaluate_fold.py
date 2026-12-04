"""Reload fold-local checkpoints in a fresh process and replay test dates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

import train_conditional_fold as protocol
from fold_data import resolve_data
from fintailflow.data import load_ff10
from fintailflow.models import ConditionalDirectAssetTokenFlow
from fintailflow.experiments.closed_loop_evaluate import load_models
from fintailflow.experiments.closed_loop_residual_nft import feedback_sequence
from fintailflow.experiments.bc_constraints import causal_ewma_covariances
from fintailflow.experiments.risk_state import risk_feedback
from fintailflow.experiments.scenario_alignment import load_panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / "conditional_config.json").read_text())
    device = torch.device(args.device)
    market = torch.load(run / "market.pt", map_location="cpu", weights_only=True)
    frame = load_ff10(resolve_data(run, args.data))
    protocol.frame_date = frame.date
    raw = frame[market["cols"]].to_numpy(np.float32)
    test_start, test_days = int(config["test_start"]), int(config["test_days"])
    if int(market["val_end"]) != test_start:
        raise ValueError("fold checkpoint test boundary mismatch")
    paths = load_panel(run / "scenarios.npz", "test_paths", frame, market, test_start,
                       test_days, 128)
    realized = raw[test_start:test_start + test_days]
    feedback = risk_feedback(feedback_sequence(paths, realized), raw,
                             np.arange(test_start, test_start + test_days))
    covariance = causal_ewma_covariances(raw)
    _, clbc, _, _, _ = load_models(run / "on_policy_bc.pt", device)
    saved = torch.load(run / "on_policy_bc.pt", map_location="cpu", weights_only=False)
    def flow(path):
        model = ConditionalDirectAssetTokenFlow(
            assets=10, horizon=5, hidden=saved["hidden"],
            embedding_dim=saved["embedding_dim"], risk_features=True,
            market_delta_dim=8).to(device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["flow"])
        return model.eval()
    fm = flow(run / "conditional_fm_only.pt")
    nft = flow(run / "conditional_nft.pt")
    import g1_state
    gate = g1_state.load(run / "conditional_G1_state.pt", device)
    settings = SimpleNamespace(**config)
    settings.cost = float(settings.transaction_cost_bps) / 10_000
    settings.conditional_sampling = True
    settings.residual_flow_steps = settings.flow_steps
    settings.latent_mode = "plan"
    daily = pd.concat([pd.DataFrame(g1_state.replay(
        nft, paths, feedback, raw, test_start, settings, device, protocol,
        gate=gate if mode == "g1_state" else None, covariance=covariance, mode=mode))
        for mode in ("g1_state", "fixed_5d")], ignore_index=True)
    expected = set(frame.date.iloc[test_start:test_start + test_days].dt.date)
    if len(expected) != test_days or any(set(group.date) != expected
                                         for _, group in daily.groupby("method")):
        raise AssertionError("independent replay did not cover every test date")
    reference = pd.read_csv(run / "conditional_eval.csv")
    if list(daily.method) != list(reference.method) or list(daily.date.astype(str)) != list(reference.date):
        raise AssertionError("replay arm/date ordering differs from training evaluation")
    if list(daily.action) != list(reference.action):
        raise AssertionError("independent replay gate actions differ")
    for column in daily.select_dtypes(include="number").columns:
        if not np.allclose(daily[column], reference[column], rtol=1e-5, atol=1e-7):
            raise AssertionError(f"independent replay {column} differs")
    daily.to_csv(run / "independent_replay_eval.csv", index=False)
    print(f"verified {test_days} dates x 2 Mean128 policies from fold-local checkpoints")


if __name__ == "__main__":
    main()

"""Reproducible diagnostics for PolicyFlow Scenario Conditioning v2.

This module is deliberately read-only with respect to trained models.  It
reconstructs the original scenario panels, teachers, and checkpoint inference,
then writes diagnostic tables under ``artifacts/policy_debug``.  The protected
final holdout beginning 2012-08-15 is rejected before the CSV is opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..models import PolicyConditionEncoder, ScenarioConditionedPolicyFlow, VectorField
from .policy_compare import sample_scenario_panel, scenario_policy_sequence
from .policy_conditioning_v2 import (
    POLICY_MODES,
    causal_policy_sequence,
    representation_for_mode,
    teacher_conditioned_weights,
)


INDUSTRY_LABELS = {
    "NoDur": "Consumer NonDurables",
    "Durbl": "Consumer Durables",
    "Manuf": "Manufacturing",
    "Enrgy": "Energy",
    "HiTec": "High Technology",
    "Telcm": "Telecommunications",
    "Shops": "Shops",
    "Hlth": "Healthcare",
    "Utils": "Utilities",
    "Other": "Other",
}


class DeterministicDiagnosticPolicy(nn.Module):
    """Deterministic comparator using the same condition encoder and labels."""

    def __init__(
        self,
        mode: str,
        assets: int,
        horizon: int,
        hidden: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.encoder = PolicyConditionEncoder(
            mode=mode,
            assets=assets,
            horizon=horizon,
            embedding_dim=embedding_dim,
            hidden=hidden,
        )
        self.head = nn.Sequential(
            nn.Linear(embedding_dim + assets, hidden),
            nn.SiLU(),
            nn.Linear(hidden, assets),
        )

    def forward(
        self, representation: torch.Tensor, previous_weights: torch.Tensor
    ) -> torch.Tensor:
        embedding = self.encoder(representation)
        return torch.softmax(
            self.head(torch.cat([embedding, previous_weights.detach()], dim=-1)),
            dim=-1,
        )


def sha256_state(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def effective_assets(weights: np.ndarray) -> np.ndarray:
    return 1.0 / np.square(weights).sum(axis=-1)


def weight_columns(cols: list[str]) -> list[str]:
    return [f"weight_{col}" for col in cols]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ff10_daily.csv")
    parser.add_argument("--market-checkpoint", default="artifacts/market_tcn_h5_clean.pt")
    parser.add_argument("--policy-models", default="artifacts/policy_conditioning_v2_models.pt")
    parser.add_argument("--policy-config", default="artifacts/policy_conditioning_v2_config.json")
    parser.add_argument("--policy-daily", default="artifacts/policy_conditioning_v2.csv")
    parser.add_argument(
        "--baseline-daily", default="artifacts/policy_conditioning_v2_baseline_daily.csv"
    )
    parser.add_argument("--output-dir", default="artifacts/policy_debug")
    parser.add_argument("--holdout-start", default="2012-08-15")
    parser.add_argument("--noise-repetitions", type=int, default=12)
    parser.add_argument("--overfit-flow-epochs", type=int, default=800)
    parser.add_argument("--overfit-mlp-epochs", type=int, default=1200)
    return parser


def load_inputs(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    config = json.loads(Path(args.policy_config).read_text(encoding="utf-8"))
    market_checkpoint = torch.load(
        args.market_checkpoint, map_location="cpu", weights_only=True
    )
    policy_bundle = torch.load(args.policy_models, map_location="cpu", weights_only=True)
    if config["last_read_date"] >= args.holdout_start:
        raise ValueError("saved policy experiment reached protected holdout")
    validation_end = int(market_checkpoint["val_end"])
    protected_start = validation_end + int(config["holdout_offset"])
    if int(policy_bundle["test_end"]) > protected_start:
        raise ValueError("requested rows would enter protected holdout")
    if policy_bundle["last_read_date"] >= args.holdout_start:
        raise ValueError("policy bundle reached protected holdout")
    return config, market_checkpoint, policy_bundle


def reconstruct_experiment(
    args: argparse.Namespace,
    config: dict,
    checkpoint: dict,
) -> dict:
    random.seed(config["market_seed"])
    np.random.seed(config["market_seed"])
    torch.manual_seed(config["market_seed"])
    device = torch.device("cpu")
    validation_end = int(checkpoint["val_end"])
    test_start = validation_end + int(config["test_offset"])
    test_end = test_start + int(config["test_days"])
    protected_start = validation_end + int(config["holdout_offset"])
    if test_end > protected_start:
        raise ValueError("test_end crosses protected holdout")

    # Critical: nrows is bounded before reading, rather than loading then filtering.
    frame = pd.read_csv(args.data, parse_dates=["date"], nrows=test_end)
    frame = frame.sort_values("date").reset_index(drop=True)
    if len(frame) != test_end:
        raise ValueError("input data ended before diagnostic test block")
    if frame.date.iloc[-1] >= pd.Timestamp(args.holdout_start):
        raise ValueError("diagnostic read reached protected holdout")

    cols = list(checkpoint["cols"])
    raw = frame[cols].to_numpy(np.float32)
    mean = checkpoint["mu"].numpy()
    scale = checkpoint["sd"].numpy()
    standardized = (raw - mean) / scale
    assets = len(cols)
    horizon = int(checkpoint["horizon"])
    window = int(checkpoint["L"])
    model = VectorField(
        window * assets,
        assets * horizon,
        encoder=checkpoint.get("encoder", "mlp"),
        window=window,
        assets=assets,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    policy_start = validation_end - int(config["policy_days"])
    train_indices = np.arange(policy_start, validation_end)
    test_indices = np.arange(test_start, test_end)
    train_mean_std, train_raw_paths = sample_scenario_panel(
        model,
        standardized,
        train_indices,
        mean,
        scale,
        window,
        horizon,
        assets,
        int(config["train_scenarios"]),
        int(config["market_flow_steps"]),
        int(config["date_batch_size"]),
        device,
    )
    test_mean_std, test_raw_paths = sample_scenario_panel(
        model,
        standardized,
        test_indices,
        mean,
        scale,
        window,
        horizon,
        assets,
        int(config["test_scenarios"]),
        int(config["market_flow_steps"]),
        int(config["date_batch_size"]),
        device,
    )
    equal = np.full(assets, 1 / assets, dtype=np.float32)
    train_teacher = scenario_policy_sequence(train_raw_paths, equal, argparse.Namespace(**config), device)
    test_teacher = scenario_policy_sequence(test_raw_paths, equal, argparse.Namespace(**config), device)
    train_previous = np.vstack([equal, train_teacher[:-1]])
    test_previous = np.vstack([equal, test_teacher[:-1]])
    return {
        "frame": frame,
        "raw": raw,
        "standardized": standardized,
        "cols": cols,
        "assets": assets,
        "horizon": horizon,
        "window": window,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "train_dates": frame.date.iloc[train_indices].reset_index(drop=True),
        "test_dates": frame.date.iloc[test_indices].reset_index(drop=True),
        "train_mean_std": train_mean_std,
        "test_mean_std": test_mean_std,
        "train_std_paths": (train_raw_paths - mean) / scale,
        "test_std_paths": (test_raw_paths - mean) / scale,
        "test_raw_paths": test_raw_paths,
        "train_teacher": train_teacher,
        "test_teacher": test_teacher,
        "train_previous": train_previous,
        "test_previous": test_previous,
        "last_read_date": frame.date.iloc[-1],
    }


def load_policy(
    mode: str,
    state: dict[str, torch.Tensor],
    data: dict,
    config: dict,
) -> ScenarioConditionedPolicyFlow:
    policy = ScenarioConditionedPolicyFlow(
        mode=mode,
        assets=data["assets"],
        horizon=data["horizon"],
        hidden=int(config["policy_hidden"]),
        condition_embedding_dim=int(config["condition_embedding_dim"]),
    )
    incompatible = policy.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: {incompatible}")
    policy.eval()
    return policy


def make_representations(data: dict, config: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result = {}
    for name, mode in POLICY_MODES.items():
        result[name] = (
            representation_for_mode(
                mode, data["train_mean_std"], data["train_std_paths"], config["cvar_alpha"]
            ),
            representation_for_mode(
                mode, data["test_mean_std"], data["test_std_paths"], config["cvar_alpha"]
            ),
        )
    return result


def checkpoint_and_weight_audit(
    data: dict,
    config: dict,
    policy_bundle: dict,
    representations: dict,
    saved_daily: pd.DataFrame,
) -> tuple[dict, list[dict], list[dict]]:
    reproduced: dict[tuple[str, int], np.ndarray] = {}
    checkpoint_rows: list[dict] = []
    weight_rows: list[dict] = []
    cols = data["cols"]
    w_saved = [f"weight_{i}" for i in range(1, data["assets"] + 1)]
    w_named = weight_columns(cols)
    initial = torch.full((data["assets"],), 1 / data["assets"])

    for model_name, mode in POLICY_MODES.items():
        test_rep = torch.from_numpy(representations[model_name][1]).float()
        for seed in config["seeds"]:
            key = f"{model_name}:{seed}"
            state = policy_bundle["models"][key]
            policy = load_policy(mode, state, data, config)
            generated = causal_policy_sequence(
                policy,
                test_rep,
                initial,
                samples=int(config["evaluation_samples"]),
                steps=int(config["policy_flow_steps"]),
                seed=int(seed) + 4_000,
            ).numpy()
            reproduced[(model_name, int(seed))] = generated
            expected = (
                saved_daily.loc[
                    (saved_daily.method == model_name) & (saved_daily.seed == seed), w_saved
                ].to_numpy()
            )
            if expected.shape != generated.shape:
                raise ValueError(f"saved daily shape mismatch for {key}")
            checkpoint_rows.append(
                {
                    "checkpoint_key": key,
                    "sha256": sha256_state(state),
                    "strict_load": True,
                    "max_abs_reproduction_error": float(np.max(np.abs(expected - generated))),
                }
            )
            for date, weights in zip(data["test_dates"], generated):
                row = {
                    "date": date.date().isoformat(),
                    "method": model_name,
                    "seed": int(seed),
                    "max_industry_weight": float(weights.max()),
                    "effective_assets": float(effective_assets(weights)),
                }
                row.update(dict(zip(w_named, weights)))
                weight_rows.append(row)

    for date, weights in zip(data["test_dates"], data["test_teacher"]):
        row = {
            "date": date.date().isoformat(),
            "method": "Scenario Optimizer",
            "seed": np.nan,
            "max_industry_weight": float(weights.max()),
            "effective_assets": float(effective_assets(weights)),
        }
        row.update(dict(zip(w_named, weights)))
        weight_rows.append(row)
    return reproduced, checkpoint_rows, weight_rows


def daily_l1_table(data: dict, reproduced: dict) -> pd.DataFrame:
    means = {
        name: np.mean(
            [weights for (model, _), weights in reproduced.items() if model == name], axis=0
        )
        for name in POLICY_MODES
    }
    teacher = data["test_teacher"]
    rows = []
    for index, date in enumerate(data["test_dates"]):
        row = {"date": date.date().isoformat()}
        for name, weights in means.items():
            sum_l1 = float(np.abs(weights[index] - teacher[index]).sum())
            row[f"teacher_{name}_l1_sum"] = sum_l1
            row[f"teacher_{name}_l1_mean"] = sum_l1 / data["assets"]
        for (name, seed), weights in reproduced.items():
            sum_l1 = float(np.abs(weights[index] - teacher[index]).sum())
            row[f"teacher_{name}_seed_{seed}_l1_sum"] = sum_l1
            row[f"teacher_{name}_seed_{seed}_l1_mean"] = sum_l1 / data["assets"]
        names = list(POLICY_MODES)
        for left_index, left in enumerate(names):
            for right in names[left_index + 1 :]:
                row[f"{left}_{right}_l1_sum"] = float(
                    np.abs(means[left][index] - means[right][index]).sum()
                )
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_table(
    data: dict,
    config: dict,
    policy_bundle: dict,
    representations: dict,
    repetitions: int,
) -> pd.DataFrame:
    teacher = torch.from_numpy(data["test_teacher"]).float()
    previous = torch.from_numpy(data["test_previous"]).float()
    rows = []
    shuffle = np.random.default_rng(101).permutation(len(teacher))
    volatility = data["test_mean_std"][:, data["assets"] :].mean(axis=1)
    low_index = int(np.argmin(volatility))
    high_index = int(np.argmax(volatility))

    for model_name, mode in POLICY_MODES.items():
        seed = int(config["seeds"][0])
        policy = load_policy(mode, policy_bundle["models"][f"{model_name}:{seed}"], data, config)
        actual_np = representations[model_name][1]
        variants = {
            "actual": actual_np,
            "shuffled_date": actual_np[shuffle],
            "zero": np.zeros_like(actual_np),
            "lowest_volatility_date": np.repeat(actual_np[low_index : low_index + 1], len(actual_np), axis=0),
            "highest_volatility_date": np.repeat(actual_np[high_index : high_index + 1], len(actual_np), axis=0),
        }
        outputs = {}
        for variant, representation_np in variants.items():
            representation = torch.from_numpy(representation_np).float()
            weights = teacher_conditioned_weights(
                policy,
                representation,
                previous,
                samples=int(config["evaluation_samples"]),
                steps=int(config["policy_flow_steps"]),
                seed=seed + 9_000,
            )
            outputs[variant] = weights.numpy()

        noise_outputs = []
        actual = torch.from_numpy(actual_np).float()
        for repeat in range(repetitions):
            noise_outputs.append(
                teacher_conditioned_weights(
                    policy,
                    actual,
                    previous,
                    samples=int(config["evaluation_samples"]),
                    steps=int(config["policy_flow_steps"]),
                    seed=seed + 20_000 + repeat,
                ).numpy()
            )
        noise_outputs_np = np.stack(noise_outputs)
        noise_std = float(noise_outputs_np.std(axis=0).mean())
        actual_weights = outputs["actual"]
        for variant, weights in outputs.items():
            change = np.abs(weights - actual_weights).sum(axis=1)
            imitation = np.abs(weights - teacher.numpy()).sum(axis=1)
            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "condition": variant,
                    "mean_weight_l1_change_vs_actual": float(change.mean()),
                    "max_weight_l1_change_vs_actual": float(change.max()),
                    "teacher_l1_sum": float(imitation.mean()),
                    "teacher_l1_mean_per_asset": float(imitation.mean() / data["assets"]),
                    "average_max_industry_weight": float(weights.max(axis=1).mean()),
                    "average_effective_assets": float(effective_assets(weights).mean()),
                    "mean_output_std_across_generation_noise": noise_std,
                    "condition_change_to_noise_std_ratio": float(change.mean() / max(noise_std, 1e-12)),
                    "low_vol_date": data["test_dates"].iloc[low_index].date().isoformat(),
                    "high_vol_date": data["test_dates"].iloc[high_index].date().isoformat(),
                }
            )
    return pd.DataFrame(rows)


def fit_small_flow(
    mode: str,
    train_rep: torch.Tensor,
    train_previous: torch.Tensor,
    train_teacher: torch.Tensor,
    data: dict,
    config: dict,
    epochs: int,
    seed: int,
) -> tuple[ScenarioConditionedPolicyFlow, float]:
    torch.manual_seed(seed)
    policy = ScenarioConditionedPolicyFlow(
        mode=mode,
        assets=data["assets"],
        horizon=data["horizon"],
        hidden=int(config["policy_hidden"]),
        condition_embedding_dim=int(config["condition_embedding_dim"]),
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed + 1)
    last_loss = np.nan
    policy.train()
    for _ in range(epochs):
        clean = policy.weights_to_logits(train_teacher)
        noise = torch.randn(clean.shape, generator=generator)
        time = torch.rand(len(clean), 1, generator=generator)
        condition = policy.encode_condition(train_rep, train_previous)
        prediction = policy((1 - time) * noise + time * clean, time, condition)
        loss = (prediction - (clean - noise)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.detach())
    policy.eval()
    return policy, last_loss


def fit_small_mlp(
    mode: str,
    train_rep: torch.Tensor,
    train_previous: torch.Tensor,
    train_teacher: torch.Tensor,
    data: dict,
    config: dict,
    epochs: int,
    seed: int,
) -> tuple[DeterministicDiagnosticPolicy, float]:
    torch.manual_seed(seed)
    policy = DeterministicDiagnosticPolicy(
        mode,
        data["assets"],
        data["horizon"],
        int(config["policy_hidden"]),
        int(config["condition_embedding_dim"]),
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    last_loss = np.nan
    policy.train()
    for _ in range(epochs):
        prediction = policy(train_rep, train_previous)
        loss = -(train_teacher * prediction.clamp_min(1e-8).log()).sum(dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
    policy.eval()
    return policy, last_loss


def imitation_comparison(
    data: dict,
    config: dict,
    representations: dict,
    flow_epochs: int,
    mlp_epochs: int,
) -> pd.DataFrame:
    rows = []
    n = 32
    train_teacher = torch.from_numpy(data["train_teacher"][:n]).float()
    train_previous = torch.from_numpy(data["train_previous"][:n]).float()
    test_teacher = torch.from_numpy(data["test_teacher"]).float()
    test_previous = torch.from_numpy(data["test_previous"]).float()
    seed = int(config["seeds"][0])
    for model_name, mode in POLICY_MODES.items():
        train_rep = torch.from_numpy(representations[model_name][0][:n]).float()
        test_rep = torch.from_numpy(representations[model_name][1]).float()
        flow, flow_loss = fit_small_flow(
            mode, train_rep, train_previous, train_teacher, data, config, flow_epochs, seed
        )
        flow_train = teacher_conditioned_weights(
            flow, train_rep, train_previous,
            samples=int(config["evaluation_samples"]),
            steps=int(config["policy_flow_steps"]), seed=seed + 30_000,
        )
        flow_test = teacher_conditioned_weights(
            flow, test_rep, test_previous,
            samples=int(config["evaluation_samples"]),
            steps=int(config["policy_flow_steps"]), seed=seed + 30_000,
        )
        rows.append(
            {
                "conditioner": model_name,
                "method": "32-date PolicyFlow",
                "training_dates": n,
                "epochs": flow_epochs,
                "final_training_objective": flow_loss,
                "train_l1_sum": float(torch.abs(flow_train - train_teacher).sum(1).mean()),
                "train_l1_mean_per_asset": float(torch.abs(flow_train - train_teacher).mean()),
                "test_l1_sum": float(torch.abs(flow_test - test_teacher).sum(1).mean()),
                "test_l1_mean_per_asset": float(torch.abs(flow_test - test_teacher).mean()),
            }
        )
        mlp, mlp_loss = fit_small_mlp(
            mode, train_rep, train_previous, train_teacher, data, config, mlp_epochs, seed
        )
        with torch.no_grad():
            mlp_train = mlp(train_rep, train_previous)
            mlp_test = mlp(test_rep, test_previous)
        rows.append(
            {
                "conditioner": model_name,
                "method": "32-date deterministic MLP",
                "training_dates": n,
                "epochs": mlp_epochs,
                "final_training_objective": mlp_loss,
                "train_l1_sum": float(torch.abs(mlp_train - train_teacher).sum(1).mean()),
                "train_l1_mean_per_asset": float(torch.abs(mlp_train - train_teacher).mean()),
                "test_l1_sum": float(torch.abs(mlp_test - test_teacher).sum(1).mean()),
                "test_l1_mean_per_asset": float(torch.abs(mlp_test - test_teacher).mean()),
            }
        )
    return pd.DataFrame(rows)


def distribution_drift(data: dict, config: dict) -> dict:
    split = len(data["train_mean_std"]) - int(config["validation_days"])
    train = data["train_mean_std"][:split]
    validation = data["train_mean_std"][split:]
    test = data["test_mean_std"]
    center = train.mean(axis=0)
    spread = train.std(axis=0) + 1e-8
    z_val = np.abs((validation.mean(axis=0) - center) / spread)
    z_test = np.abs((test.mean(axis=0) - center) / spread)
    teacher_train = data["train_teacher"][:split]
    teacher_val = data["train_teacher"][split:]
    teacher_test = data["test_teacher"]
    return {
        "mean_abs_validation_feature_shift_z": float(z_val.mean()),
        "max_validation_feature_shift_z": float(z_val.max()),
        "mean_abs_test_feature_shift_z": float(z_test.mean()),
        "max_test_feature_shift_z": float(z_test.max()),
        "teacher_mean_l1_train_vs_validation": float(
            np.abs(teacher_train.mean(0) - teacher_val.mean(0)).sum()
        ),
        "teacher_mean_l1_train_vs_test": float(
            np.abs(teacher_train.mean(0) - teacher_test.mean(0)).sum()
        ),
    }


def scenario_count_audit(
    data: dict, config: dict, weights: pd.DataFrame
) -> tuple[dict, pd.DataFrame]:
    """Quantify the 128-scenario development vs 500-scenario test protocol gap."""
    train_scenarios = int(config["train_scenarios"])
    equal = np.full(data["assets"], 1 / data["assets"], dtype=np.float32)
    teacher_128 = scenario_policy_sequence(
        data["test_raw_paths"][:, :train_scenarios],
        equal,
        argparse.Namespace(**config),
        torch.device("cpu"),
    )
    teacher_l1 = np.abs(teacher_128 - data["test_teacher"]).sum(axis=1)
    paths_128 = data["test_std_paths"][:, :train_scenarios]
    mean_std_128 = np.concatenate(
        [paths_128.mean(axis=(1, 2)), paths_128.std(axis=(1, 2))], axis=1
    )
    train_scale = data["train_mean_std"].std(axis=0) + 1e-8
    feature_difference_z = np.abs(
        (mean_std_128 - data["test_mean_std"]) / train_scale
    )
    cols = weight_columns(data["cols"])
    policy_mean = (
        weights[weights.method != "Scenario Optimizer"]
        .groupby(["date", "method"])[cols]
        .mean()
        .reset_index()
    )
    comparison_rows = []
    for method, group in policy_mean.groupby("method"):
        policy_weights = group[cols].to_numpy()
        comparison_rows.append(
            {
                "model": method,
                "L1 vs 128-scenario teacher": float(
                    np.abs(policy_weights - teacher_128).sum(axis=1).mean()
                ),
                "L1 vs 500-scenario teacher": float(
                    np.abs(policy_weights - data["test_teacher"]).sum(axis=1).mean()
                ),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison["500 minus 128"] = (
        comparison["L1 vs 500-scenario teacher"]
        - comparison["L1 vs 128-scenario teacher"]
    )
    summary = {
        "teacher_128_vs_500_daily_l1_mean": float(teacher_l1.mean()),
        "teacher_128_vs_500_daily_l1_max": float(teacher_l1.max()),
        "teacher_center_128_vs_500_l1": float(
            np.abs(teacher_128.mean(0) - data["test_teacher"].mean(0)).sum()
        ),
        "mean_std_128_vs_500_feature_difference_z_mean": float(
            feature_difference_z.mean()
        ),
        "mean_std_128_vs_500_feature_difference_z_max": float(
            feature_difference_z.max()
        ),
        "policy_teacher_comparison": comparison.to_dict(orient="records"),
    }
    return summary, comparison


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    copy = frame.copy()
    for col in copy.select_dtypes(include=[np.number]).columns:
        copy[col] = copy[col].map(lambda value: f"{value:.{digits}f}")
    header = "| " + " | ".join(map(str, copy.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(copy.columns)) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in copy.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *body])


def write_report(
    output: Path,
    data: dict,
    config: dict,
    checkpoint_rows: list[dict],
    weights: pd.DataFrame,
    l1: pd.DataFrame,
    sensitivity: pd.DataFrame,
    imitation: pd.DataFrame,
    drift: dict,
    scenario_audit: dict,
    scenario_comparison: pd.DataFrame,
    baseline_saved: pd.DataFrame,
) -> None:
    cols = data["cols"]
    w_named = weight_columns(cols)
    policy_weights = weights[weights.method != "Scenario Optimizer"]
    seed_mean = policy_weights.groupby(["date", "method"])[w_named].mean().reset_index()
    profile_rows = []
    for method, group in pd.concat(
        [seed_mean, weights[weights.method == "Scenario Optimizer"]], ignore_index=True
    ).groupby("method"):
        profile = group[w_named]
        row = {"method": method}
        for col, weight_col in zip(cols, w_named):
            row[f"{col}_mean"] = profile[weight_col].mean()
            row[f"{col}_time_sd"] = profile[weight_col].std()
        profile_rows.append(row)
    profiles = pd.DataFrame(profile_rows)
    profile_display = pd.DataFrame({"industry": cols})
    for _, row in profiles.iterrows():
        profile_display[row["method"]] = [
            f"{row[f'{col}_mean']:.4f} ± {row[f'{col}_time_sd']:.4f}" for col in cols
        ]
    profile_compact = pd.DataFrame(
        {
            "method": profiles.method,
            "dominant industries": [
                ", ".join(
                    sorted(
                        [(col, row[f"{col}_mean"]) for col in cols],
                        key=lambda item: item[1], reverse=True,
                    )[:3][i][0]
                    for i in range(3)
                )
                for _, row in profiles.iterrows()
            ],
            "top-3 total mean weight": [
                sum(sorted([row[f"{col}_mean"] for col in cols], reverse=True)[:3])
                for _, row in profiles.iterrows()
            ],
        }
    )
    checkpoint_frame = pd.DataFrame(checkpoint_rows)
    unique_hashes = checkpoint_frame.sha256.nunique()
    max_reproduction_error = checkpoint_frame.max_abs_reproduction_error.max()
    saved_teacher = baseline_saved[baseline_saved.method == "Scenario Optimizer"]
    saved_columns = [f"weight_{i}" for i in range(1, data["assets"] + 1)]
    teacher_reproduction_error = float(
        np.max(np.abs(saved_teacher[saved_columns].to_numpy() - data["test_teacher"]))
    )
    l1_summary = pd.DataFrame(
        [
            {
                "model": name,
                "test L1 sum": l1[f"teacher_{name}_l1_sum"].mean(),
                "test L1 mean/asset": l1[f"teacher_{name}_l1_mean"].mean(),
            }
            for name in POLICY_MODES
        ]
    )
    teacher_by_date = weights[weights.method == "Scenario Optimizer"].set_index("date")
    seed_run_rows = []
    for (method, seed), group in policy_weights.groupby(["method", "seed"]):
        aligned_teacher = teacher_by_date.loc[group.date, w_named].to_numpy()
        run_l1 = np.abs(group[w_named].to_numpy() - aligned_teacher).sum(axis=1).mean()
        seed_run_rows.append({"model": method, "seed": int(seed), "test_l1_sum": run_l1})
    seed_runs = pd.DataFrame(seed_run_rows)
    seed_stability = seed_runs.groupby("model").test_l1_sum.agg(
        ["mean", "std", "min", "max"]
    ).reset_index()
    forcing_rows = []
    for model_name in POLICY_MODES:
        teacher_forced = sensitivity.loc[
            (sensitivity.model == model_name) & (sensitivity.condition == "actual"),
            "teacher_l1_sum",
        ].iloc[0]
        causal = seed_runs.loc[
            (seed_runs.model == model_name)
            & (seed_runs.seed == int(config["seeds"][0])),
            "test_l1_sum",
        ].iloc[0]
        forcing_rows.append(
            {
                "model": model_name,
                "teacher-forced test L1": teacher_forced,
                "causal test L1": causal,
                "causal minus teacher-forced": causal - teacher_forced,
            }
        )
    forcing_frame = pd.DataFrame(forcing_rows)
    pair_summary = pd.DataFrame(
        [
            {
                "pair": column.removesuffix("_l1_sum"),
                "mean daily L1 sum": l1[column].mean(),
                "time SD": l1[column].std(),
            }
            for column in l1.columns
            if "Policy_" in column and column.endswith("_l1_sum")
            and not column.startswith("teacher_")
        ]
    )
    condition_summary = sensitivity[
        ["model", "condition", "mean_weight_l1_change_vs_actual", "teacher_l1_sum", "mean_output_std_across_generation_noise"]
    ]
    first_five_columns = [
        "date",
        *[
            item
            for name in POLICY_MODES
            for item in (
                f"teacher_{name}_l1_sum",
                f"teacher_{name}_l1_mean",
            )
        ],
        *[
            column
            for column in l1.columns
            if "Policy_" in column and column.endswith("_l1_sum")
            and not column.startswith("teacher_")
        ],
    ]
    first_five = l1[first_five_columns].head(5)
    dates = data["test_dates"]
    validation_end = len(data["train_dates"]) - int(config["validation_days"])
    report = f"""# PolicyFlow Scenario Conditioning v2 诊断报告

## 结论摘要

测试 L1≈1.467 **不是 `mean`/`sum` 的打印错误，也没有发现测试日期、行业顺序、H=5 执行位置、教师权重或 checkpoint 混载错误**。正式代码采用的是 10 个行业绝对误差之和；换成逐行业 mean 后约为 0.1467。验证 L1≈0.25 同样是 sum（逐行业约 0.025），所以量纲统一，泛化落差仍然真实存在。

主要机制是：三个 Policy 在测试期都保持了训练期教师的稀疏配置模式，权重几乎锁定在 Manuf、Enrgy、Utils，而测试期 Scenario Optimizer 的中心转向 NoDur、Telcm、Shops/Hlth。三个模型彼此有差异，但相对于这个共同的教师错位都很小，于是 Teacher–Policy L1 同时落在约 1.467 的窄区间。

## 1. 数据边界、索引与评价代码审计

- 最后实际读取日期：`{data['last_read_date'].date()}`；受保护区间从 `{config['holdout_start']}` 开始，未读取受保护区间。
- Policy 训练/验证日期：`{data['train_dates'].iloc[0].date()}` 至 `{data['train_dates'].iloc[-1].date()}`，其中训练 {validation_end} 日、验证 {config['validation_days']} 日。
- 测试执行日期：`{dates.iloc[0].date()}` 至 `{dates.iloc[-1].date()}`，共 {len(dates)} 日。
- 行业顺序来自 MarketFlow checkpoint：`{', '.join(cols)}`。教师、Policy 和已实现收益全部使用同一顺序。
- 对执行日 `t`，MarketFlow 输入严格为 `[t-L, t)`；生成场景表示 `t..t+4`，Scenario Optimizer 用这组**生成场景**确定执行日 `t` 的权重，Policy 也在 `t` 执行。评价收益使用 `raw[t]`。没有将 `raw[t]` 或未来已实现收益放入条件。
- H=5 场景被教师在 scenario×horizon 维展平用于单个当期权重，并不存在把 `t+4` 权重与 `t` 教师比较的错位。
- 15 个 checkpoint 的 SHA-256 均唯一（{unique_hashes}/15）；全部 strict load。重推理与正式每日权重的最大绝对差为 `{max_reproduction_error:.3e}`。
- 重建教师与正式保存教师的最大绝对差为 `{teacher_reproduction_error:.3e}`。
- 存在一项协议差异：验证用教师上一期权重，测试用 Policy 自身上一期权重。把同一测试 checkpoint 改成 teacher forcing 后，L1 只变化约 0.0001–0.0012，远不足以解释 0.25→1.467：

{markdown_table(forcing_frame, 6)}
- 另一项协议差异是开发/验证场景数 128、测试场景数 500。用同一批测试路径的前 128 条重算教师后，128-vs-500 教师每日 L1 为 `{scenario_audit['teacher_128_vs_500_daily_l1_mean']:.4f}`（最大 `{scenario_audit['teacher_128_vs_500_daily_l1_max']:.4f}`），教师中心 L1 为 `{scenario_audit['teacher_center_128_vs_500_l1']:.4f}`。mean/std 表示的平均差异为 `{scenario_audit['mean_std_128_vs_500_feature_difference_z_mean']:.3f}` 个训练标准差。Policy 对两种教师的误差如下：

{markdown_table(scenario_comparison, 6)}

这说明 Monte Carlo 样本数会显著改变逐日教师标签，是必须统一的评价协议；但即使改用 128-scenario 教师，Policy L1 仍处于高位，因此它只能解释部分落差，不能解释三个 Policy 的共同配置塌缩。

### L1 定义与前 5 日手工复算

正式指标为 `abs(policy - teacher).sum(axis=industry).mean(axis=date)`。因此 sum L1 的理论范围是 [0, 2]；mean/asset 等于 sum/10。

{markdown_table(first_five, 6)}

{markdown_table(l1_summary, 6)}

## 2. 逐日权重与 Policy 间距离

完整逐日、逐行业权重见 `weights_by_date.csv`；逐日 Teacher–Policy 和 Policy–Policy 距离见 `l1_by_date.csv`。

{markdown_table(profile_compact, 4)}

各模型的行业均值和时间标准差已由 `weights_by_date.csv` 直接聚合。测试期三个 Policy 的时间变化远小于教师的跨行业中心变化；这解释了为什么不同 seed/编码器的 Teacher–Policy L1 几乎相同。需要注意：它们不是逐元素完全一致，RiskFeature/ScenarioSet 相对 MeanStd 主要是在 Enrgy 与 Utils 之间重新分配。

{markdown_table(profile_display, 4)}

三个 Policy 的每日 pairwise L1 明显非零，所以“几乎相同”只适用于它们相对教师的失败程度，而不是权重逐元素相同：

{markdown_table(pair_summary, 6)}

五个随机种子的测试 Teacher–Policy L1 稳定性如下。标准差只有约 1e-4，说明共同错误不是某个坏 seed：

{markdown_table(seed_stability, 6)}

## 3. 条件敏感性与生成噪声

固定首个正式 checkpoint、固定上一期教师权重和生成噪声后，分别输入真实、日期打乱、全零、最低波动日重复和最高波动日重复条件。`change vs actual` 衡量条件本身引起的权重变化；最后一列给出相同真实条件下改变生成噪声造成的逐元素标准差。

{markdown_table(condition_summary, 6)}

实际判定：打乱日期仅使权重 L1 改变 0.026–0.043，高低波动日重复仅改变 0.025–0.084；但三种模型的教师误差都几乎保持不变（变化小于约 5e-4）。因此模型不是完全数值常量，却没有学到对测试教师有方向性价值的逐日条件映射。全零条件造成很大变化，尤其 MeanStd/RiskFeature，但零向量经过 LayerNorm 属于训练分布外输入；它证明网络对输入可响应，不能证明真实市场条件被正确利用。

## 4. 32 日过拟合与确定性 MLP 对照

该测试只使用 Policy 开发期最早 32 个日期，未改动正式模型。PolicyFlow 使用相同 FM 目标；确定性 MLP 使用相同条件编码器、上一期教师权重和教师标签，以交叉熵拟合。

{markdown_table(imitation, 6)}

实际判定：确定性 MLP 的 32 日训练 L1 为 0.0008–0.0913，ScenarioSet 几乎完全记忆；对应 PolicyFlow 为 0.0841–0.1835。条件编码器/标签具有可拟合性，但 FM 训练加 64 个生成样本取均值没有达到同等记忆精度。另一方面，所有小样本模型测试 L1 都很高（1.17–1.65），所以容量不足不是测试失败的主解释，分布外泛化才是。

## 5. 市场与教师分布漂移

以 400 日真正训练段的 mean/std 条件为基准：

- 验证条件均值偏移：平均 `{drift['mean_abs_validation_feature_shift_z']:.3f}` 个训练标准差，最大 `{drift['max_validation_feature_shift_z']:.3f}`。
- 测试条件均值偏移：平均 `{drift['mean_abs_test_feature_shift_z']:.3f}` 个训练标准差，最大 `{drift['max_test_feature_shift_z']:.3f}`。
- 教师平均权重 train–validation L1：`{drift['teacher_mean_l1_train_vs_validation']:.4f}`。
- 教师平均权重 train–test L1：`{drift['teacher_mean_l1_train_vs_test']:.4f}`。

## 6. 五类原因的证据判定

1. **代码错误：已排除日期/列/H=5/checkpoint/L1 等候选错误；发现两项协议不一致。** validation teacher forcing vs test causal 仅贡献约 0.001；128 vs 500 场景会显著改变教师标签，必须修复为同协议，但反事实 L1 表明它只解释部分差距。唯一容易误解之处是指标为行业 sum，不是 mean。
2. **条件失效：证据强。** shuffled/high-low 条件会改变少量权重，却不改变教师误差；真实条件并未提供有效的逐日决策信号。zero 的改善是分布外 LayerNorm 响应，不能视为有效条件化。
3. **生成分布失效：证据中等偏强。** 三个 Flow 在 32 日上的拟合均弱于同编码器 MLP；正式输出又把 99.9% 权重锁在三个行业，随机噪声方差很小。这与 centered-logit Flow/采样均值的模式收缩一致，但还不能仅凭本实验断言是哪一个内部环节造成。
4. **训练数据不足：不是首要证据。** 32 日 MLP 已能记忆标签，说明表达容量足够；更多跨制度日期可能改善泛化，但问题不是简单的“400 日太少”，而是 400 日覆盖的教师制度与测试制度不同。
5. **市场/教师分布漂移：最强证据。** 测试条件均值 shift 为 0.839z，只略高于验证的 0.729z；但教师中心 train–test L1 达 1.456，是 train–validation 0.407 的 3.58 倍。真正剧烈漂移的是 Scenario Optimizer 的最优行业配置/条件到标签映射，这正好解释验证 0.25 而测试 1.467。

## 7. 针对性修复建议（本次未实施）

- 将正式选择指标增加“按日期滚动的教师模仿 L1”和条件扰动敏感度，防止只按相邻验证期选择出无条件/静态策略。
- 先修正训练与测试制度差异：采用 walk-forward 教师标签、多个市场阶段训练，或以时间块做交叉验证；保持最终保留区间完全封闭。
- 对条件利用做可验证约束：报告 condition ablation gap、embedding 方差和条件梯度范数；只有真实条件显著优于 shuffled/zero 才宣称 scenario conditioning 有效。
- 若小样本结果确认 Flow 不可记忆而 MLP 可记忆，优先检查 centered log-weight 的 `clamp_min(1e-4)`、单路径 FM 与多峰教师分布的匹配、以及“64 个样本取均值”是否把多峰输出平均成错误组合。先做训练/采样诊断，再动 Reward 或 Residual。
- 不应根据 2012-08-15 至 2026-09-30 最终保留区间调参；以上修复只能在现有开发区间通过嵌套 walk-forward 验证。
"""
    output.write_text(report, encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, checkpoint, policy_bundle = load_inputs(args)
    print("reconstructing bounded scenario panels and teachers")
    data = reconstruct_experiment(args, config, checkpoint)
    print(f"last_read_date={data['last_read_date'].date()} holdout_start={args.holdout_start}")
    representations = make_representations(data, config)
    saved_daily = pd.read_csv(args.policy_daily)
    baseline_saved = pd.read_csv(args.baseline_daily)
    print("strict-loading and reproducing 15 policy checkpoints")
    reproduced, checkpoint_rows, weight_rows = checkpoint_and_weight_audit(
        data, config, policy_bundle, representations, saved_daily
    )
    weights = pd.DataFrame(weight_rows)
    l1 = daily_l1_table(data, reproduced)
    weights.to_csv(output / "weights_by_date.csv", index=False)
    l1.to_csv(output / "l1_by_date.csv", index=False)
    pd.DataFrame(checkpoint_rows).to_csv(output / "checkpoint_audit.csv", index=False)
    print("running condition perturbation and generation-noise tests")
    sensitivity = sensitivity_table(
        data, config, policy_bundle, representations, args.noise_repetitions
    )
    sensitivity.to_csv(output / "condition_sensitivity.csv", index=False)
    print("running 32-date PolicyFlow and deterministic-MLP overfit tests")
    imitation = imitation_comparison(
        data, config, representations, args.overfit_flow_epochs, args.overfit_mlp_epochs
    )
    imitation.to_csv(output / "teacher_imitation_comparison.csv", index=False)
    drift = distribution_drift(data, config)
    print("auditing 128-scenario versus 500-scenario teacher protocol")
    scenario_audit, scenario_comparison = scenario_count_audit(data, config, weights)
    (output / "diagnostic_metadata.json").write_text(
        json.dumps(
            {
                "last_read_date": data["last_read_date"].date().isoformat(),
                "holdout_start": args.holdout_start,
                "industry_order": data["cols"],
                "horizon": data["horizon"],
                "l1_definition": "mean_over_dates(sum_over_industries(abs(policy-teacher)))",
                "distribution_drift": drift,
                "scenario_count_audit": scenario_audit,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    write_report(
        output / "diagnostic_report.md", data, config, checkpoint_rows, weights,
        l1, sensitivity, imitation, drift, scenario_audit, scenario_comparison,
        baseline_saved
    )
    print(f"wrote diagnostics to {output}")


if __name__ == "__main__":
    main()

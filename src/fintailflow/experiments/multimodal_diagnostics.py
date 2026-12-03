"""Diagnostics for whether a policy flow learned distinguishable modes.

The protocol asks four questions before any RL is attempted:

1. Do plans from different initial noises form separable clusters in a PCA
   projection?
2. Do they generate different top-three asset combinations?
3. Are the plans concentrated (HHI), rather than collapsing to equal weight?
4. Is generated utility close to the teacher utility?

Nothing here trains a critic or changes execution.  It only measures the
distribution produced by a fixed checkpoint on one frozen market state.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from .asset_subset_teacher import plan_utility
from .closed_loop import PlanState

__all__ = [
    "diagnose_plans",
    "pca_projection",
    "sample_flow_plans",
    "top_asset_combinations",
    "write_diagnostics",
]


def _pca(features: np.ndarray, components: int) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or not len(features):
        raise ValueError("PCA needs a two-dimensional array with at least one row")
    components = min(components, features.shape[1])
    centered = features - features.mean(axis=0)
    if len(features) < 2:
        return (np.zeros((len(features), max(2, components))),
                np.zeros(max(2, components)), centered,
                np.zeros((max(2, components), features.shape[1])))
    # Full SVD on N x D is fine: N <= 512 and D <= 50 in this protocol.
    _u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    components = min(components, len(singular))
    basis = vt[:components]
    projection = centered @ basis.T
    variance = np.square(singular)
    ratio = variance / max(variance.sum(), 1e-12)
    # Keep two columns so the caller can always address PC1/PC2.
    if projection.shape[1] < 2:
        projection = np.pad(projection, ((0, 0), (0, 2 - projection.shape[1])))
        ratio = np.pad(ratio, (0, 2 - len(ratio)))
        basis = np.pad(basis, ((0, 2 - basis.shape[0]), (0, 0)))
    return projection, ratio, centered, basis


def pca_projection(features: np.ndarray, components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Project rows onto their leading principal components.

    Returns ``(projection, explained_variance_ratio)``.  The implementation is
    a small SVD so the diagnostics do not add a scikit-learn dependency.
    """
    projection, ratio, _centered, _basis = _pca(features, components)
    return projection, ratio


def top_asset_combinations(plans: np.ndarray, names: list[str], top: int = 3,
                           day: int = 0) -> Counter:
    """Count the top-``top`` asset combination on each plan's given day."""
    plans = np.asarray(plans, dtype=float)
    if plans.ndim != 3 or plans.shape[2] != len(names):
        raise ValueError("plans must be [N,H,A] and names must match A")
    combinations = []
    for plan in plans:
        chosen = np.argsort(-plan[day])[:top]
        combinations.append(tuple(sorted(names[int(index)] for index in chosen)))
    return Counter(combinations)


def _entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    probabilities = counts / max(counts.sum(), 1.0)
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * np.log(probabilities)).sum())


def sample_flow_plans(
    flow,
    record: dict,
    paths: np.ndarray,
    settings,
    *,
    samples: int,
    seed: int,
    device: torch.device,
    initial_noise: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw plans for one frozen state; optionally reuse a paired noise bank."""
    state = PlanState(np.asarray(record["base"], dtype=float))
    aligned, mask = state.aligned()
    panel = np.asarray(record["panel"], dtype=np.float32)
    feedback = np.asarray(record["feedback"], dtype=np.float32)
    delta = np.asarray([
        feedback.mean(), feedback.std(), panel.mean(), panel.std(),
        panel[..., 0].mean(), panel[..., 0].std(), 0.0, float(mask.sum()),
    ], dtype=np.float32)
    if initial_noise is None:
        generator = torch.Generator(device=device).manual_seed(int(seed))
        initial_noise = torch.randn(
            1, samples, len(mask), panel.shape[-1], generator=generator,
            device=device, dtype=torch.float32).cpu().numpy()
    else:
        initial_noise = np.asarray(initial_noise)
        if initial_noise.shape != (1, samples, len(mask), panel.shape[-1]):
            raise ValueError("initial_noise must have shape [1,samples,H,A]")
    tensor = torch.tensor
    with torch.no_grad():
        plans = flow.sample_plans_conditional(
            tensor(panel[None]).float().to(device),
            tensor(np.asarray(record["holdings"])[None]).float().to(device),
            tensor(aligned[None]).float().to(device),
            tensor(feedback[None]).float().to(device),
            tensor(mask[None]).float().to(device),
            tensor(aligned[None]).float().to(device),
            tensor(mask[None]).float().to(device),
            tensor(np.asarray([mask.sum()])).long().to(device),
            tensor(delta[None]).float().to(device), 0, samples=samples,
            steps=settings.residual_flow_steps, generator=None,
            initial_noise=tensor(initial_noise, dtype=torch.float32, device=device),
        )
    return plans[0].cpu().numpy(), initial_noise


def diagnose_plans(
    plans: np.ndarray,
    *,
    asset_names: list[str],
    holdings: np.ndarray,
    score_paths: np.ndarray,
    teacher_plans: np.ndarray | None = None,
    teacher_utilities: np.ndarray | None = None,
    transaction_cost: float,
    alpha: float = 0.05,
    risk_weight: float = 0.10,
    eta: float = 0.0,
    top: int = 3,
) -> dict:
    """Compute the four pre-registered multi-modality diagnostics."""
    plans = np.asarray(plans, dtype=float)
    if plans.ndim != 3:
        raise ValueError("plans must be [N,H,A]")
    count, horizon, assets = plans.shape
    if assets != len(asset_names):
        raise ValueError("asset names do not match the plan")
    utilities = np.asarray([
        plan_utility(score_paths, plan, holdings, transaction_cost=transaction_cost,
                     alpha=alpha, risk_weight=risk_weight, eta=eta)
        for plan in plans
    ])
    features = plans.reshape(count, -1)
    projection, explained, _centered, basis = _pca(features, 2)
    combinations = top_asset_combinations(plans, asset_names, top=top)
    counts = np.asarray(list(combinations.values()), dtype=float)
    first_day_hhi = np.square(plans[:, 0]).sum(-1)
    plan_hhi = np.square(plans).sum(-1).mean(-1)
    pair_l1 = []
    for left in range(count):
        for right in range(left + 1, count):
            pair_l1.append(float(np.abs(plans[left, 0] - plans[right, 0]).sum()))

    result = {
        "plans": plans,
        "utilities": utilities,
        "pca": projection,
        "explained_variance_ratio": explained,
        "combinations": combinations,
        "distinct_combinations": len(combinations),
        "combination_entropy": _entropy(counts),
        "top_combination_share": float(counts.max() / counts.sum()) if len(counts) else 0.0,
        "hhi_first_day": first_day_hhi,
        "hhi_plan": plan_hhi,
        "pair_first_day_l1": float(np.mean(pair_l1)) if pair_l1 else 0.0,
        "utility_mean": float(utilities.mean()),
        "utility_std": float(utilities.std(ddof=1)) if count > 1 else 0.0,
        "utility_best": float(utilities.max()),
        "utility_p10": float(np.quantile(utilities, 0.1)),
        "utility_p90": float(np.quantile(utilities, 0.9)),
    }
    if teacher_utilities is not None:
        teacher = np.asarray(teacher_utilities, dtype=float)
        if len(teacher):
            best = float(teacher.max())
            mean = float(teacher.mean())
            result.update(
                teacher_utility_mean=mean,
                teacher_utility_best=best,
                teacher_utility_gap_mean=float((utilities - best).mean()),
                teacher_utility_gap_best=float((utilities.max() - best)),
                teacher_utility_gap_to_mean=float((utilities - mean).mean()),
                within_teacher_tolerance=float((utilities >= best - 1e-3).mean()),
            )
    if teacher_plans is not None and len(teacher_plans):
        teacher_projection = (
            (np.asarray(teacher_plans, dtype=float).reshape(len(teacher_plans), -1)
             - features.mean(axis=0)) @ basis.T)
        result["teacher_pca"] = teacher_projection
    return result


def write_diagnostics(output, label: str, diagnostics: dict,
                      asset_names: list[str]) -> None:
    """Write CSV, JSON and an optional PCA figure for one checkpoint."""
    import json

    import pandas as pd

    output.mkdir(parents=True, exist_ok=True)
    plans = diagnostics["plans"]
    combinations = diagnostics["combinations"]
    first_day = plans[:, 0]
    top_asset = np.asarray([asset_names[int(index)] for index in first_day.argmax(1)])
    pca = diagnostics["pca"]
    teacher_pca = diagnostics.get("teacher_pca")
    rows = []
    for index in range(len(plans)):
        chosen = tuple(sorted(asset_names[int(i)] for i in np.argsort(-first_day[index])[:3]))
        row = dict(label=label, index=index, kind="generated",
                   pc1=float(pca[index, 0]), pc2=float(pca[index, 1]),
                   utility=float(diagnostics["utilities"][index]),
                   hhi_first_day=float(diagnostics["hhi_first_day"][index]),
                   hhi_plan=float(diagnostics["hhi_plan"][index]),
                   top_asset=top_asset[index], top3=",".join(chosen))
        rows.append(row)
    if teacher_pca is not None:
        for index, point in enumerate(teacher_pca):
            rows.append(dict(label=label, index=index, kind="teacher",
                             pc1=float(point[0]), pc2=float(point[1]),
                             utility=float("nan"), hhi_first_day=float("nan"),
                             hhi_plan=float("nan"), top_asset="", top3=""))
    pd.DataFrame(rows).to_csv(output / "pca.csv", index=False)
    pd.DataFrame(
        [dict(combination=",".join(key), count=int(value),
              frequency=float(value / len(plans)))
         for key, value in combinations.most_common()]
    ).to_csv(output / "top3_frequency.csv", index=False)
    summary = {key: value for key, value in diagnostics.items()
               if key not in {"plans", "pca", "teacher_pca", "combinations",
                              "hhi_first_day", "hhi_plan", "utilities",
                              "explained_variance_ratio"}}
    summary["explained_variance_ratio"] = [
        float(value) for value in diagnostics["explained_variance_ratio"]]
    summary["hhi_first_day_mean"] = float(diagnostics["hhi_first_day"].mean())
    summary["hhi_first_day_p10"] = float(np.quantile(diagnostics["hhi_first_day"], 0.1))
    summary["hhi_first_day_p90"] = float(np.quantile(diagnostics["hhi_first_day"], 0.9))
    summary["hhi_plan_mean"] = float(diagnostics["hhi_plan"].mean())
    summary["top3_frequency_top10"] = [
        {"combination": ",".join(key), "count": int(value)}
        for key, value in combinations.most_common(10)
    ]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axis = plt.subplots(figsize=(7, 5.5))
    groups = {}
    for row in rows:
        if row["kind"] != "generated":
            continue
        groups.setdefault(row["top3"], []).append((row["pc1"], row["pc2"]))
    for color_index, (combination, points) in enumerate(
            sorted(groups.items(), key=lambda item: -len(item[1]))):
        points = np.asarray(points)
        axis.scatter(points[:, 0], points[:, 1], s=12, alpha=0.65,
                     label=f"{combination} ({len(points)})")
    if teacher_pca is not None:
        axis.scatter(teacher_pca[:, 0], teacher_pca[:, 1], marker="x", s=90,
                     color="black", linewidths=2, label="teachers")
    axis.set_xlabel(f"PC1 ({diagnostics['explained_variance_ratio'][0]:.1%})")
    axis.set_ylabel(f"PC2 ({diagnostics['explained_variance_ratio'][1]:.1%})")
    axis.set_title(f"{label}: {len(plans)}-noise plan distribution")
    axis.legend(fontsize=7, loc="best")
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "pca.png", dpi=160)
    plt.close(fig)

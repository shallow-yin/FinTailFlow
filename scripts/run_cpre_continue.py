"""Continue NFT from the archived C-pre policy, with the original reward.

Phase protocol
--------------
r0 is the archived C-pre flow (per fold). Before any training:
  * assert the archived checkpoint SHA256 matches the recorded provenance;
  * replay the dev-test window with the historical single-sample
    ``sample_plans_conditional`` path and assert it is bit-for-bit equal to the
    saved historical daily CSV.

Training (both arms) restores the original Stage-4 machinery:
  * reward ``candidate_rewards`` = REVISE - max(KEEP, HOLD), 20-day branch,
    gate-free continuation through ``model_candidate``;
  * reference plan generator frozen at r0, reference continuation = old-policy
    EMA; pre reward continuation = current flow;
  * AdamW lr 1e-5, wd 1e-4, clip 1.0, EMA 0.1, beta 0.1, bc_scale 0.01, 2 steps;
  * anti-leakage: every 20-day branch stays inside the training split.

Arms:
  * C-pre+MC  : Gaussian IID candidate noise.
  * C-pre+QMC : ordinary scrambled Sobol -> Gaussian candidate noise.

Evaluation for the new arms uses Mean execution (mean of K=8 conditional
candidates) through ``sample_plans_conditional``. The frozen Market Model,
Rolling-FM architecture, Gate B, and Mean execution are held constant.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.quasirandom import SobolEngine

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_counterfactual_nft as cf
import run_conditional_rolling_strict as legacy
from fintailflow.experiments.bc_constraints import (
    annualized_ex_ante_volatility, causal_ewma_covariances,
)
from fintailflow.experiments.closed_loop import PlanState
from fintailflow.experiments.closed_loop_residual_nft import (
    bc_relative_probability, candidate_rewards, nft_loss,
)
from fintailflow.experiments.ewma_teacher import risk_budget_moments
from fintailflow.experiments.trajectory import execute_first_target

ASSETS, HORIZON = 10, 5
BRANCH_DAYS = 20
K_EVAL = 8


# --------------------------------------------------------------------------- #
# checkpoint / provenance
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_flow(base_model, path, device):
    model = copy.deepcopy(base_model).to(device)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["flow"])
    model.eval()
    return model, saved


# --------------------------------------------------------------------------- #
# evaluation paths
# --------------------------------------------------------------------------- #
def single_candidate(model, panel, held, state, feedback, seed, args, device):
    """Historical single-sample conditional path (bit-exact provenance)."""
    base, mask = state.aligned()
    generator = torch.Generator(device=device).manual_seed(seed)
    if state.latent_noise is None:
        state.latent_noise = torch.randn(HORIZON, ASSETS, device=device,
                                         generator=generator).cpu().numpy()
    initial_noise = torch.from_numpy(state.persistent_noise(seed)[None, None]).to(device)
    delta = legacy.flow_delta(panel, feedback, state.age, mask)
    t = torch.tensor
    with torch.no_grad():
        return model.sample_plans_conditional(
            t(panel[None]).float().to(device), t(held[None]).float().to(device),
            t(base[None]).float().to(device), t(feedback[None]).float().to(device),
            t(mask[None]).float().to(device), t(base[None]).float().to(device),
            t(mask[None]).float().to(device),
            t(np.array([mask.sum()])).long().to(device),
            t(delta[None]).float().to(device), int(state.age > 0), samples=1,
            steps=args.residual_flow_steps, generator=generator,
            initial_noise=initial_noise).squeeze(0).squeeze(0).cpu().numpy()


def mean_candidates(model, panel, held, state, feedback, seed, args, device, k):
    """Mean-execution candidate set: K conditional samples from one generator."""
    base, mask = state.aligned()
    generator = torch.Generator(device=device).manual_seed(seed)
    delta = legacy.flow_delta(panel, feedback, state.age, mask)
    t = torch.tensor
    with torch.no_grad():
        plans = model.sample_plans_conditional(
            t(panel[None]).float().to(device), t(held[None]).float().to(device),
            t(base[None]).float().to(device), t(feedback[None]).float().to(device),
            t(mask[None]).float().to(device), t(base[None]).float().to(device),
            t(mask[None]).float().to(device),
            t(np.array([mask.sum()])).long().to(device),
            t(delta[None]).float().to(device), int(state.age > 0), samples=k,
            steps=args.residual_flow_steps, generator=generator,
            initial_noise=None)
    return plans[0].cpu().numpy()  # [K,H,A]


def _rows_for(policy, gate, paths, feedback, raw, cov, args, device, start, days, k):
    held = np.full(ASSETS, 1. / ASSETS, dtype=np.float32)
    state = None
    rows = []
    caps = np.full(ASSETS, .3); caps[legacy.ETF10.index("BIL")] = .2
    for day in range(days):
        index = int(start) + day
        if state is None or state.expired:
            state = PlanState(np.repeat(held[None], HORIZON, axis=0))
        aligned, mask = state.aligned()
        if k == 1:
            candidate = single_candidate(policy, paths[day, :args.proposal_scenarios], held,
                                         state, feedback[day], args.seed + index, args, device)
        else:
            candidate = mean_candidates(policy, paths[day, :args.proposal_scenarios], held,
                                        state, feedback[day], args.seed + index, args, device, k)
        if state.age == 0:
            action_index = 2
        else:
            action_index, _ = legacy.gate_decision(
                gate[0], gate[1], gate[2], gate[3], gate[4], held, aligned, mask,
                feedback[day], paths[day], 1, device)
        action = legacy.ACTION_NAMES[action_index]
        if action == "REVISE":
            plan = candidate if k == 1 else candidate.mean(0)
            target = plan[0]
            state.revise(plan)
        elif action == "KEEP":
            target = aligned[0]
        else:
            target = held
        gross, cost, net, held = execute_first_target(held, target, raw[index], args.cost)
        state.consume()
        vol = annualized_ex_ante_volatility(target, cov[index])
        rows.append(dict(date=legacy.raw_date(index), action=action, gross_return=gross,
                         transaction_cost=cost, net_return=net, turnover=cost / args.cost,
                         ex_ante_volatility=vol, risk_budget_violation=int(vol > .1 + 1e-8),
                         weight_cap_violation=int(np.any(target > caps + 1e-6) or
                                                  np.any(target < -1e-8)),
                         max_weight=float(target.max()),
                         bil=float(target[legacy.ETF10.index("BIL")]),
                         hhi=float(np.square(target).sum())))
    return rows


def evaluate(policy, gate, split, raw, cov, args, device, start, days, k):
    return _rows_for(policy, gate, split[0], split[1], raw, cov, args, device,
                     start, days, k)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def select_states(records, args, paths_len):
    birth = [r for r in records
             if int(r["mask"].sum()) == HORIZON and r["action"] == "REVISE"
             and r["index"] - args.train_start + BRANCH_DAYS <= paths_len]
    if len(birth) < args.nft_rollout_dates:
        raise ValueError("not enough plan-birth REVISE states")
    choose = np.linspace(0, len(birth) - 1, args.nft_rollout_dates).astype(int)
    return [birth[i] for i in choose]


def qmc_noise(n, k, device, seed):
    """Ordinary scrambled Sobol in the full 50-dim latent space."""
    dim = HORIZON * ASSETS
    m = int(round(math.log2(k)))
    if 2 ** m != k:
        raise ValueError("QMC candidate count must be a power of two")
    draws = []
    for i in range(n):
        engine = SobolEngine(dimension=dim, scramble=True, seed=int(seed) + 1009 * i)
        u = engine.draw_base2(m).to(device=device, dtype=torch.float32)
        u = u.clamp(1e-7, 1. - 1e-7)
        draws.append((math.sqrt(2.) * torch.erfinv(2. * u - 1.)).reshape(k, HORIZON, ASSETS))
    return torch.stack(draws, dim=0)


def train_arm(r0, records, train, args, device, out, noise_mode):
    out.mkdir(parents=True, exist_ok=True)
    paths, feedback, realized = train
    settings = copy.copy(args)
    settings.branch_days = BRANCH_DAYS
    reward_ns = legacy.reward_args(settings, device)
    reward_ns.branch_days = BRANCH_DAYS

    selected = select_states(records, settings, len(paths))
    n = len(selected)
    indices = np.asarray([r["index"] - settings.train_start for r in selected], dtype=np.int64)
    panel = torch.tensor(np.stack([r["panel"] for r in selected]), dtype=torch.float32, device=device)
    hold = torch.tensor(np.stack([r["holdings"] for r in selected]), dtype=torch.float32, device=device)
    base = torch.tensor(np.stack([r["base"] for r in selected]), dtype=torch.float32, device=device)
    feed = torch.tensor(np.stack([r["feedback"] for r in selected]), dtype=torch.float32, device=device)
    mask = torch.tensor(np.stack([r["mask"] for r in selected]), dtype=torch.float32, device=device)
    delta = torch.tensor(np.stack([r["delta"] for r in selected]), dtype=torch.float32, device=device)
    mode = torch.zeros(n, device=device, dtype=torch.long)

    mask_full = np.zeros((len(paths), HORIZON), np.float32)
    reward_holdings = np.zeros((len(paths), ASSETS), np.float32)
    reward_base = np.zeros((len(paths), HORIZON, ASSETS), np.float32)
    reward_holdings[indices] = np.stack([r["holdings"] for r in selected])
    reward_base[indices] = np.stack([r["base"] for r in selected])
    mask_full[indices] = np.stack([r["mask"] for r in selected])

    reference = copy.deepcopy(r0).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    flow = copy.deepcopy(r0)
    for parameter in flow.parameters():
        parameter.requires_grad_(True)
    flow.scenario_encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in flow.parameters() if p.requires_grad],
                                  lr=settings.nft_lr, weight_decay=1e-4)
    old = copy.deepcopy(r0).eval()
    for parameter in old.parameters():
        parameter.requires_grad_(False)
    nft_ns = SimpleNamespace(nft_beta=settings.nft_beta, advantage_clip=5.,
                             reference_velocity_weight=1e-4,
                             quality_diversity_weight=0., nft_candidates=settings.nft_candidates)
    cand_gen = torch.Generator(device=device).manual_seed(settings.seed + 800_000)
    ref_gen = torch.Generator(device=device).manual_seed(settings.seed + 900_000)

    history = []
    torch.save(dict(flow=flow.state_dict(), round=0, noise_mode=noise_mode,
                    branch_days=BRANCH_DAYS, selected_dates=[str(legacy.raw_date(r["index"]))
                                                             for r in selected]),
               out / "r0.pt")
    for iteration in range(1, settings.nft_iterations + 1):
        if noise_mode == "MC":
            noise = torch.randn(n, settings.nft_candidates, HORIZON, ASSETS,
                                generator=cand_gen, device=device)
        elif noise_mode == "QMC":
            noise = qmc_noise(n, settings.nft_candidates, device,
                              settings.seed + 700_000 + iteration * 100_000)
        else:
            raise ValueError(noise_mode)
        condition = flow.condition_with_rolling(
            panel, hold, base, feed, mask, base, mask,
            mask.sum(-1, keepdim=True), delta, mode)
        expanded_base = base[:, None].expand(-1, settings.nft_candidates, -1, -1).reshape(
            -1, HORIZON, ASSETS)
        expanded_mask = mask[:, None].expand(-1, settings.nft_candidates, -1).reshape(
            -1, HORIZON)
        with torch.no_grad():
            clean = flow.sample_residuals(condition, mask, samples=settings.nft_candidates,
                                          steps=settings.flow_steps, generator=None,
                                          initial_noise=noise)
            candidates = flow.apply(expanded_base, clean.reshape(-1, HORIZON, ASSETS),
                                    expanded_mask).reshape(n, settings.nft_candidates,
                                                           HORIZON, ASSETS)
        # Original Stage-4 reward: REVISE - max(KEEP, HOLD), 20-day branch.
        rewards = candidate_rewards(
            candidates.detach().cpu().numpy(), indices, flow, None, paths,
            reward_holdings, reward_base, mask_full, feedback, realized, 0.,
            reward_ns, device, candidate_noises=noise.cpu().numpy())

        ref_noise = torch.randn(n, 1, HORIZON, ASSETS, generator=ref_gen, device=device)
        with torch.no_grad():
            ref_clean = reference.sample_residuals(condition, mask, samples=1,
                                                   steps=settings.flow_steps,
                                                   generator=None, initial_noise=ref_noise)
            ref_candidates = reference.apply(
                base[:, None].expand(-1, 1, -1, -1).reshape(-1, HORIZON, ASSETS),
                ref_clean.reshape(-1, HORIZON, ASSETS),
                mask[:, None].expand(-1, 1, -1).reshape(-1, HORIZON)).reshape(
                    n, 1, HORIZON, ASSETS)
        reference_rewards = candidate_rewards(
            ref_candidates.detach().cpu().numpy(), indices, old, None, paths,
            reward_holdings, reward_base, mask_full, feedback, realized, 0.,
            reward_ns, device, candidate_noises=ref_noise.cpu().numpy())

        relative = rewards - reference_rewards[:, :1]
        probability = bc_relative_probability(relative, settings.nft_bc_scale)
        flat_condition = condition.repeat_interleave(settings.nft_candidates, 0)
        flat_mask = mask.repeat_interleave(settings.nft_candidates, 0)
        loss, policy_loss, reference_loss, _ = nft_loss(
            flow, old, reference, clean.reshape(-1, HORIZON, ASSETS),
            flat_condition, flat_mask,
            torch.tensor(probability.reshape(-1), dtype=torch.float32, device=device),
            nft_ns, base_plan=expanded_base)
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in flow.parameters() if p.requires_grad], 1.)
        optimizer.step()
        with torch.no_grad():
            for old_parameter, parameter in zip(old.parameters(), flow.parameters(), strict=True):
                old_parameter.mul_(.1).add_(parameter, alpha=.9)
        history.append(dict(iteration=iteration, noise_mode=noise_mode,
                            nft_loss=float(loss), policy_loss=float(policy_loss),
                            reference_loss=float(reference_loss),
                            reward_mean=float(rewards.mean()), reward_std=float(rewards.std()),
                            reward_positive_fraction=float((rewards > 0).mean()),
                            reference_reward_mean=float(reference_rewards.mean()),
                            relative_mean=float(relative.mean())))
        torch.save(dict(flow=flow.state_dict(), round=iteration, noise_mode=noise_mode,
                        branch_days=BRANCH_DAYS, history=history[-1],
                        selected_dates=[str(legacy.raw_date(r["index"])) for r in selected]),
                   out / f"r{iteration}.pt")
    pd.DataFrame(history).to_csv(out / "gradient_audit.csv", index=False)
    return flow


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-root", default="artifacts/cpre_continue")
    parser.add_argument("--k-eval", type=int, default=K_EVAL)
    parser.add_argument("--arms", default="MC,QMC")
    options = parser.parse_args()

    fold = options.fold
    tag = fold.replace("fold", "")
    source = f"artifacts/etf10_wf_{tag}_conditional_rolling_tempmid"
    nft_path = Path(source + "_nft.pt")
    sys.argv = ["cpre", "--source", source, "--out", "/tmp/cpre_setup",
                "--device", options.device, "--c-pre-horizons", "--development-test"]
    args, device, B, clbc, gate, raw, train, val, test = cf.setup()
    args.nft_iterations = 2
    covariances = causal_ewma_covariances(raw)
    moments = risk_budget_moments(raw, .94)

    r0, saved = load_flow(B, nft_path, device)
    root = Path(options.out_root) / fold
    root.mkdir(parents=True, exist_ok=True)

    # ---- provenance: SHA256 + bit-exact single-sample dev-test replay ----
    provenance = dict(fold=fold, checkpoint=str(nft_path), sha256=sha256(nft_path))
    recorded = None
    for candidate in sorted((Path("artifacts/c_pre_horizons") / fold).glob("*/r0.pt")):
        payload = torch.load(candidate, map_location="cpu", weights_only=False)
        if payload.get("archived_c_pre_sha256"):
            recorded = payload["archived_c_pre_sha256"]
            break
    provenance["recorded_sha256"] = recorded
    provenance["sha256_match"] = (recorded == provenance["sha256"]) if recorded else None
    if recorded and recorded != provenance["sha256"]:
        raise AssertionError("archived C-pre SHA256 does not match recorded provenance")

    hist = pd.read_csv(f"{source}_eval.csv")
    hist = hist[hist.method == "C-pre: NFT + Gate B"].reset_index(drop=True)
    replay = evaluate(r0, gate, test, raw, covariances, args, device,
                      args.test_start, args.test_days, k=1)
    diffs = {}
    for column in ("gross_return", "transaction_cost", "net_return", "turnover"):
        d = np.abs(np.asarray([r[column] for r in replay]) - hist[column].to_numpy()[:len(replay)])
        diffs[column] = float(d.max())
    provenance["max_abs_daily_diff"] = diffs
    provenance["bit_exact"] = all(v < 1e-9 for v in diffs.values())
    provenance["dates_match"] = ([str(r["date"]) for r in replay] ==
                                 [str(x) for x in hist.date.tolist()[:len(replay)]])
    if not provenance["bit_exact"]:
        raise AssertionError(f"archived C-pre replay is not bit-exact: {diffs}")
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("PROVENANCE", json.dumps(provenance), flush=True)

    # ---- on-policy states from the archived C-pre policy ----
    records = legacy.collect_student(r0, *gate, *train, raw, moments, len(train[0]),
                                     args.seed, args, device)[0]

    summary = []
    # Common r0 baseline under Mean execution.
    for split_name, split, start, days in (
            ("validation", val, args.val_start, args.val_days),
            ("development_test", test, args.test_start, args.test_days)):
        rows = evaluate(r0, gate, split, raw, covariances, args, device, start, days,
                        k=options.k_eval)
        summary.append(dict(variant="C-pre-r0-Mean", split=split_name, fold=fold,
                            **cf.performance(rows, split, args)))

    arms = [a.strip() for a in options.arms.split(",") if a.strip()]
    for arm in arms:
        flow = train_arm(r0, records, train, args, device, root / arm, noise_mode=arm)
        model = r0
        for round_index in (1, 2):
            path = root / arm / f"r{round_index}.pt"
            model = load_flow(B, path, device)[0]
            for split_name, split, start, days in (
                    ("validation", val, args.val_start, args.val_days),
                    ("development_test", test, args.test_start, args.test_days)):
                rows = evaluate(model, gate, split, raw, covariances, args, device,
                                start, days, k=options.k_eval)
                summary.append(dict(variant=f"C-pre+{arm}-r{round_index}",
                                    split=split_name, fold=fold,
                                    **cf.performance(rows, split, args)))
    frame = pd.DataFrame(summary)
    frame.to_csv(root / "performance.csv", index=False)
    print(frame[["variant", "split", "annualized_net_return", "sharpe", "cvar_5",
                 "maximum_drawdown", "average_turnover",
                 "risk_budget_violation_rate"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Fold-local, state-only deployment gate trained on Mean128 trajectories."""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fintailflow.experiments.closed_loop import PlanState
from fintailflow.experiments.trajectory import execute_first_target
from fintailflow.experiments.bc_constraints import annualized_ex_ante_volatility


class StateGate(nn.Module):
    def __init__(self, continuous_dim: int, structural_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(continuous_dim + structural_dim, 48),
                                 nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 2))

    def forward(self, continuous, structural):
        return self.net(torch.cat((continuous, structural), dim=-1))


def features(held, aligned, mask, feedback, panel, age):
    panel = np.asarray(panel)
    continuous = np.concatenate((held, aligned.reshape(-1), np.asarray(feedback).reshape(-1),
                                 panel.mean((0, 1)), panel.std((0, 1)))).astype(np.float32)
    structural = np.concatenate((mask, [float(age > 0)])).astype(np.float32)
    return continuous, structural


def hold_utility(scoring, held, days):
    """Buy nothing: scenario weights drift with prices and incur no cost."""
    wealth = np.ones(len(scoring), dtype=np.float64)
    weights = np.repeat(np.asarray(held, dtype=np.float64)[None], len(scoring), axis=0)
    for day in range(days):
        gross = (weights * (1 + scoring[:, day])).sum(axis=-1)
        wealth *= gross
        weights *= (1 + scoring[:, day]) / gross[:, None]
    return float(np.log(np.maximum(wealth, 1e-8)).mean())


def replay(flow, paths, feedback, raw, start, args, device, protocol, *, gate=None,
           collect=False, covariance=None, mode="g1_state", seed_offset=0):
    from evaluate_seeds import mean_candidates
    held = np.full(10, .1, dtype=np.float32)
    state = None
    rows, samples = [], []
    for day, panel in enumerate(paths):
        index = start + day
        if state is None or state.expired:
            state = PlanState(np.repeat(held[None], 5, axis=0))
        aligned, mask = state.aligned()
        age = state.age
        cont, struct = features(held, aligned, mask, feedback[day], panel, age)
        if age == 0:
            action = "REVISE"
        elif mode == "fixed_5d" or gate is None:
            action = "HOLD"
        else:
            head, mean, std, scale = gate
            with torch.no_grad():
                c = torch.as_tensor(((cont - mean) / std)[None], device=device)
                s = torch.as_tensor(struct[None], device=device)
                advantage = head(c, s)[0].cpu().numpy() * scale
            action = ("HOLD", "KEEP", "REVISE")[int(np.argmax([0., *advantage]))]
        candidate = None
        if action == "REVISE" or (collect and age > 0):
            candidate = mean_candidates(flow, panel[:args.proposal_scenarios], held,
                                        state, feedback[day], args.seed + index + seed_offset,
                                        args, device, 128).mean(axis=0)
        if collect and age > 0:
            scoring = panel[args.proposal_scenarios:args.proposal_scenarios + args.scoring_scenarios]
            days = int(mask.sum())
            q_hold = hold_utility(scoring, held, days)
            q_keep = protocol.action_utility(scoring, aligned[:days], held, args.cost)
            q_revise = protocol.action_utility(scoring, candidate[:days], held, args.cost)
            samples.append((cont, struct, np.array([q_keep-q_hold, q_revise-q_hold], np.float32), age))
        target = candidate[0] if action == "REVISE" else aligned[0] if action == "KEEP" else held
        gross, cost, net, held = execute_first_target(held, target, raw[index], args.cost)
        if action == "REVISE":
            state.revise(candidate)
        state.consume()
        if not collect:
            vol = annualized_ex_ante_volatility(target, covariance[index])
            caps = np.full(10, .3); caps[9] = .2
            rows.append(dict(date=protocol.raw_date(index), method=mode, action=action,
                             age=age, gross_return=gross, transaction_cost=cost,
                             net_return=net, turnover=cost / args.cost,
                             ex_ante_volatility=vol, risk_budget_violation=int(vol > .1+1e-8),
                             weight_cap_violation=int(np.any(target > caps+1e-6) or np.any(target < -1e-8)),
                             max_weight=float(target.max()), bil_weight=float(target[9]),
                             hhi=float(np.square(target).sum())))
    return samples if collect else rows


def fit(train, validation, device, seed, epochs=80):
    if not train or not validation:
        raise ValueError("G1_state requires age>0 samples in train and validation")
    assert all(row[3] > 0 for row in [*train, *validation])
    print({"G1_state_age_train": np.unique([r[3] for r in train], return_counts=True),
           "G1_state_age_validation": np.unique([r[3] for r in validation], return_counts=True),
           "age_zero_fraction": 0.}, flush=True)
    tc, ts, ty = (np.stack([r[i] for r in train]) for i in range(3))
    vc, vs, vy = (np.stack([r[i] for r in validation]) for i in range(3))
    mean = tc.mean(0); std = np.maximum(tc.std(0), 1e-3)
    scale = max(float(np.quantile(np.abs(ty), .75)), 1e-5)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    x, s, y = tensor((tc-mean)/std), tensor(ts), tensor(ty/scale)
    vx, vs, vy = tensor((vc-mean)/std), tensor(vs), tensor(vy/scale)
    torch.manual_seed(seed)
    head = StateGate(tc.shape[1], ts.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-3)
    best, best_state, history = float("inf"), None, []
    for epoch in range(epochs):
        head.train()
        for batch in torch.randperm(len(x), device=device).split(128):
            loss = F.huber_loss(head(x[batch], s[batch]), y[batch])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        head.eval()
        with torch.no_grad():
            score = float(F.huber_loss(head(vx, vs), vy))
        history.append(dict(epoch=epoch+1, validation_huber=score))
        if score < best:
            best, best_state = score, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return (head.eval(), mean, std, scale), history


def payload(fitted):
    head, mean, std, scale = fitted
    return dict(head=head.state_dict(), continuous_mean=mean, continuous_std=std,
                target_scale=scale, continuous_dim=len(mean), structural_dim=6,
                protocol="G1_state_Mean128_age_positive_Huber")


def load(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    head = StateGate(saved["continuous_dim"], saved["structural_dim"]).to(device)
    head.load_state_dict(saved["head"])
    return head.eval(), saved["continuous_mean"], saved["continuous_std"], saved["target_scale"]

"""Policies that produce a finite-horizon portfolio plan.

The existing :class:`PolicyFlow` deliberately maps a market state to one
portfolio.  This module is separate because a finite-horizon plan has a
different contract: it consumes a *set of future market paths*, the currently
held portfolio, and the unexecuted part of the previous plan, and emits one
simplex portfolio for every forecast day.
"""
from __future__ import annotations

import torch
from torch import nn


class TrajectoryPolicyFlow(nn.Module):
    """Map generated H-day scenarios to an H-day long-only weight trajectory.

    The scenario encoder is permutation invariant in the Monte-Carlo scenario
    dimension and preserves temporal order inside every scenario.  ``prior``
    is the shifted plan from yesterday; including it makes policy continuity a
    learned decision rather than an evaluation-time heuristic.
    """

    def __init__(
        self,
        assets: int = 10,
        horizon: int = 5,
        hidden: int = 128,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.assets = assets
        self.horizon = horizon
        element_dim = assets * horizon
        self.scenario_encoder = nn.Sequential(
            nn.LayerNorm(element_dim),
            nn.Linear(element_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, embedding_dim),
        )
        condition_dim = embedding_dim + assets + horizon * assets
        self.head = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, horizon * assets),
        )

    def _batch_weights(self, weights: torch.Tensor, batch: int) -> torch.Tensor:
        if weights.ndim == 1:
            weights = weights.unsqueeze(0)
        if weights.ndim != 2 or weights.shape[-1] != self.assets:
            raise ValueError("holdings must have shape [batch, assets]")
        if len(weights) == 1 and batch > 1:
            weights = weights.expand(batch, -1)
        if len(weights) != batch:
            raise ValueError("holdings and scenarios must have equal batch sizes")
        return weights

    def _prior_plan(
        self,
        prior_plan: torch.Tensor | None,
        holdings: torch.Tensor,
    ) -> torch.Tensor:
        batch = len(holdings)
        if prior_plan is None:
            return holdings[:, None, :].expand(-1, self.horizon, -1)
        if prior_plan.ndim == 2:
            prior_plan = prior_plan.unsqueeze(0)
        if prior_plan.ndim != 3 or prior_plan.shape[1:] != (self.horizon, self.assets):
            raise ValueError("prior_plan must have shape [batch, horizon, assets]")
        if len(prior_plan) == 1 and batch > 1:
            prior_plan = prior_plan.expand(batch, -1, -1)
        if len(prior_plan) != batch:
            raise ValueError("prior_plan and scenarios must have equal batch sizes")
        return prior_plan

    def forward(
        self,
        scenarios: torch.Tensor,
        holdings: torch.Tensor,
        prior_plan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return target weights with shape ``[batch, horizon, assets]``."""
        if scenarios.ndim != 4 or scenarios.shape[2:] != (self.horizon, self.assets):
            raise ValueError("scenarios must have shape [batch, scenarios, horizon, assets]")
        batch = len(scenarios)
        holdings = self._batch_weights(holdings, batch)
        prior_plan = self._prior_plan(prior_plan, holdings)
        scenario_embedding = self.scenario_encoder(
            scenarios.reshape(batch, scenarios.shape[1], -1)
        ).mean(dim=1)
        condition = torch.cat(
            [scenario_embedding, holdings, prior_plan.reshape(batch, -1)], dim=-1
        )
        logits = self.head(condition).reshape(batch, self.horizon, self.assets)
        return torch.softmax(logits, dim=-1)


def shift_plan(plan: torch.Tensor) -> torch.Tensor:
    """Remove an executed first target and pad the end with its final target."""
    if plan.ndim == 2:
        plan = plan.unsqueeze(0)
        squeeze = True
    elif plan.ndim == 3:
        squeeze = False
    else:
        raise ValueError("plan must have shape [horizon, assets] or [batch, horizon, assets]")
    if plan.shape[1] < 1:
        raise ValueError("plan horizon must be positive")
    shifted = torch.cat([plan[:, 1:], plan[:, -1:]], dim=1)
    return shifted.squeeze(0) if squeeze else shifted

"""Conditional rolling policy components.

The modules in this file are deliberately additive: the residual adapter is
zero initialised, so loading a CL-BC flow and enabling the new inputs leaves
its vector field unchanged until the adapter is trained.
"""
from __future__ import annotations

import torch
from torch import nn
from .asset_token_residual_flow import DirectAssetTokenFlow


class _MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden),
                                 nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlanConditionEncoder(nn.Module):
    """Encode the dated remaining plan, mask and remaining horizon."""
    def __init__(self, assets: int = 10, horizon: int = 5, embedding_dim: int = 64,
                 hidden: int = 128):
        super().__init__()
        self.assets, self.horizon = assets, horizon
        self.net = _MLP(horizon * assets + horizon + 1, embedding_dim, hidden)

    def forward(self, plan: torch.Tensor, mask: torch.Tensor | None = None,
                remaining: torch.Tensor | None = None) -> torch.Tensor:
        if plan.ndim == 2:
            plan = plan.unsqueeze(0)
        if plan.ndim != 3 or plan.shape[1:] != (self.horizon, self.assets):
            raise ValueError("plan must have shape [batch, horizon, assets]")
        b = plan.shape[0]
        if mask is None:
            mask = torch.ones(b, self.horizon, device=plan.device, dtype=plan.dtype)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != (b, self.horizon):
            raise ValueError("plan mask must have shape [batch, horizon]")
        if remaining is None:
            remaining = mask.sum(-1, keepdim=True)
        if remaining.ndim == 1:
            remaining = remaining.unsqueeze(-1)
        return self.net(torch.cat([plan.flatten(1), mask.to(plan.dtype), remaining.to(plan.dtype)], -1))


class MarketDeltaEncoder(nn.Module):
    """Encode current-versus-plan market and risk-scenario differences."""
    def __init__(self, input_dim: int, embedding_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.net = _MLP(input_dim, embedding_dim, hidden)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        if delta.ndim != 2:
            raise ValueError("market delta must have shape [batch, features]")
        return self.net(delta)


class ResidualAdapter(nn.Module):
    """Zero initialised projection used to augment a frozen flow condition."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class ConditionalRollingCondition(nn.Module):
    """Fuse legacy condition with rolling-plan and market-delta features."""
    def __init__(self, base_dim: int, assets: int = 10, horizon: int = 5,
                 market_delta_dim: int = 4, embedding_dim: int = 64,
                 hidden: int = 128):
        super().__init__()
        self.plan_encoder = PlanConditionEncoder(assets, horizon, embedding_dim, hidden)
        self.market_encoder = MarketDeltaEncoder(market_delta_dim, embedding_dim, hidden)
        self.mode_embedding = nn.Embedding(2, embedding_dim)
        self.adapter = ResidualAdapter(2 * embedding_dim + embedding_dim, base_dim)

    def forward(self, base: torch.Tensor, plan: torch.Tensor, plan_mask: torch.Tensor,
                remaining: torch.Tensor, market_delta: torch.Tensor,
                mode: torch.Tensor | int = 0) -> torch.Tensor:
        if base.ndim != 2:
            raise ValueError("base condition must have shape [batch, features]")
        if isinstance(mode, int):
            mode = torch.full((len(base),), mode, device=base.device, dtype=torch.long)
        mode = mode.to(device=base.device, dtype=torch.long).reshape(-1)
        if len(mode) == 1 and len(base) > 1:
            mode = mode.expand(len(base))
        extra = torch.cat([self.plan_encoder(plan, plan_mask, remaining),
                           self.market_encoder(market_delta), self.mode_embedding(mode)], -1)
        return base + self.adapter(extra)


class ConditionalPolicyVectorField(nn.Module):
    """Adapter around an existing policy vector field.

    The wrapped CL-BC field is called with the legacy condition after the
    zero-initialised rolling adapter augments it, so construction is exactly
    function preserving.  The wrapper accepts the dated plan and market delta
    as explicit causal inputs for deployment and training.
    """
    def __init__(self, base_field: nn.Module, base_condition_dim: int,
                 assets: int = 10, horizon: int = 5, market_delta_dim: int = 4,
                 embedding_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.base_field = base_field
        self.condition = ConditionalRollingCondition(
            base_condition_dim, assets, horizon, market_delta_dim,
            embedding_dim, hidden)

    def forward(self, logits: torch.Tensor, time: torch.Tensor,
                base_condition: torch.Tensor, plan: torch.Tensor,
                plan_mask: torch.Tensor, remaining: torch.Tensor,
                market_delta: torch.Tensor, mode: torch.Tensor | int = 0) -> torch.Tensor:
        augmented = self.condition(base_condition, plan, plan_mask, remaining,
                                   market_delta, mode)
        return self.base_field(logits, time, augmented)


class ConditionalDirectAssetTokenFlow(DirectAssetTokenFlow):
    """CL-BC compatible flow with a zero initialized rolling-condition adapter."""
    def __init__(self, *, market_delta_dim: int = 8, condition_embedding_dim: int = 32,
                 **kwargs):
        super().__init__(**kwargs)
        self.plan_encoder = PlanConditionEncoder(self.assets, self.horizon,
                                                 condition_embedding_dim, 64)
        self.market_encoder = MarketDeltaEncoder(market_delta_dim,
                                                 condition_embedding_dim, 64)
        self.mode_embedding = nn.Embedding(2, condition_embedding_dim)
        hidden = self.input_projection.in_features - self.horizon - 1
        self.rolling_adapter = nn.Linear(3 * condition_embedding_dim, hidden)
        nn.init.zeros_(self.rolling_adapter.weight)
        nn.init.zeros_(self.rolling_adapter.bias)

    def condition_with_rolling(self, scenarios, holdings, base_plan, feedback,
                               mask, rolling_plan, rolling_mask, remaining,
                               market_delta, mode=0):
        base = super().condition(scenarios, holdings, base_plan, feedback, mask)
        if isinstance(mode, int):
            mode = torch.full((len(base),), mode, device=base.device, dtype=torch.long)
        extra = torch.cat([self.plan_encoder(rolling_plan, rolling_mask, remaining),
                           self.market_encoder(market_delta),
                           self.mode_embedding(mode.reshape(-1))], -1)
        return base + self.rolling_adapter(extra)[:, None, :]

    def sample_plans_conditional(self, scenarios, holdings, base_plan, feedback, mask,
                                 rolling_plan, rolling_mask, remaining, market_delta,
                                 mode=0, samples=1, steps=20, generator=None,
                                 initial_noise=None):
        condition = self.condition_with_rolling(
            scenarios, holdings, base_plan, feedback, mask, rolling_plan,
            rolling_mask, remaining, market_delta, mode)
        residuals = self.sample_residuals(condition, mask, samples=samples,
                                          steps=steps, generator=generator,
                                          initial_noise=initial_noise)
        expanded_base = base_plan[:, None].expand(-1, samples, -1, -1).reshape(-1, self.horizon, self.assets)
        expanded_mask = mask[:, None].expand(-1, samples, -1).reshape(-1, self.horizon)
        plans = self.apply(expanded_base, residuals.reshape(-1, self.horizon, self.assets), expanded_mask)
        return plans.reshape(len(base_plan), samples, self.horizon, self.assets)


class RollingGateHead(nn.Module):
    """Three-way HOLD/KEEP/REVISE gate with causal action masking."""
    ACTIONS = ("HOLD", "KEEP", "REVISE")
    def __init__(self, input_dim: int, hidden: int = 128):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden),
                                     nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 3))

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("features must have shape [batch, input_dim]")
        return self.network(features)

    def forward(self, features: torch.Tensor, action_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.logits(features)
        if action_mask is not None:
            if action_mask.shape != logits.shape:
                raise ValueError("action_mask must have shape [batch, 3]")
            logits = logits.masked_fill(~action_mask.to(torch.bool), torch.finfo(logits.dtype).min)
        return torch.softmax(logits, dim=-1)


def gate_expected_utility(probabilities: torch.Tensor, utilities: torch.Tensor,
                         action_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable expected utility objective for Gate RL."""
    if action_mask is not None:
        probabilities = probabilities * action_mask.to(probabilities.dtype)
        probabilities = probabilities / probabilities.sum(-1, keepdim=True).clamp_min(1e-8)
    return (probabilities * utilities.detach()).sum(-1).mean()

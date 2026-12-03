"""Asset-token alternatives to the flat residual trajectory velocity field."""
from __future__ import annotations

import torch
from torch import nn

from .residual_flow import ResidualTrajectoryFlow, centered_logits


class AdaLNBlock(nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.memory_norm = nn.LayerNorm(hidden)
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.ff = nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.SiLU(), nn.Linear(4 * hidden, hidden))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden))
        # Start near the identity while still allowing gradients into the gates.
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, query: torch.Tensor, memory: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(context).chunk(6, dim=-1)
        q = self.query_norm(query) * (1 + scale_a[:, None]) + shift_a[:, None]
        attended, _ = self.attention(q, self.memory_norm(memory), self.memory_norm(memory), need_weights=False)
        query = query + gate_a[:, None] * attended
        f = self.ff_norm(query) * (1 + scale_f[:, None]) + shift_f[:, None]
        return query + gate_f[:, None] * self.ff(f)


class AssetTokenResidualFlow(ResidualTrajectoryFlow):
    """V3: asset-token Transformer; V4: cross-attention and time-conditioned AdaLN.

    The scenario dimension is pooled only after each asset's H-day path is
    embedded. Asset identity is explicit, so identical paths do not force
    identical allocations. Public sampling/target methods match the baseline.
    """

    def __init__(self, assets: int = 10, horizon: int = 5, hidden: int = 128,
                 embedding_dim: int = 64, variant: str = "v3", heads: int = 4,
                 risk_features: bool = False) -> None:
        nn.Module.__init__(self)
        if variant not in {"v3", "v4"}:
            raise ValueError("variant must be v3 or v4")
        if hidden % heads:
            raise ValueError("hidden must be divisible by attention heads")
        self.assets, self.horizon, self.variant = assets, horizon, variant
        self.risk_features = risk_features
        self.asset_embedding = nn.Embedding(assets, embedding_dim)
        self.scenario_encoder = nn.Sequential(
            nn.LayerNorm(horizon), nn.Linear(horizon, hidden), nn.SiLU(),
            nn.Linear(hidden, embedding_dim),
        )
        self.condition_projection = nn.Sequential(
            nn.LayerNorm(2 * embedding_dim + 2 * horizon + 2 + (4 if risk_features else 0)),
            nn.Linear(2 * embedding_dim + 2 * horizon + 2 + (4 if risk_features else 0), hidden), nn.SiLU(),
        )
        self.input_projection = nn.Linear(horizon + hidden + 1, hidden)
        if variant == "v3":
            layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden,
                                               dropout=0.0, batch_first=True,
                                               activation="gelu", norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        else:
            self.context_projection = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.SiLU())
            self.cross_blocks = nn.ModuleList([AdaLNBlock(hidden, heads) for _ in range(2)])
        self.output_norm = nn.LayerNorm(hidden)
        self.output_projection = nn.Linear(hidden, horizon)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def condition(self, scenarios: torch.Tensor, holdings: torch.Tensor,
                  base_plan: torch.Tensor, feedback: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
        if scenarios.ndim != 4 or scenarios.shape[2:] != (self.horizon, self.assets):
            raise ValueError("scenarios must have shape [B,S,H,A]")
        batch = len(scenarios)
        paths = scenarios.permute(0, 1, 3, 2)
        embedded = self.scenario_encoder(paths).mean(dim=1)
        identity = self.asset_embedding.weight[None].expand(batch, -1, -1)
        if self.risk_features:
            if feedback.shape != (batch, self.assets, 2):
                raise ValueError("risk-feature model needs [B,A,2] feedback and causal log volatility")
            raw_mean = paths.mean(dim=(1, 3))
            raw_std = paths.std(dim=(1, 3), unbiased=False)
            downside = torch.relu(-paths).mean(dim=(1, 3))
            raw_stats = torch.stack([raw_mean, raw_std, downside], dim=-1) * 100
        else:
            if feedback.shape != (batch, self.assets):
                raise ValueError("standard model needs [B,A] feedback")
            raw_stats = None
        features = torch.cat([
            embedded, identity, holdings[:, :, None],
            centered_logits(base_plan).transpose(1, 2),
            feedback if self.risk_features else feedback[:, :, None],
            mask[:, None, :].expand(-1, self.assets, -1),
            *([raw_stats] if raw_stats is not None else []),
        ], dim=-1)
        return self.condition_projection(features)

    def forward(self, residual: torch.Tensor, time: torch.Tensor,
                condition: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if condition.shape != (len(residual), self.assets, self.input_projection.in_features - self.horizon - 1):
            raise ValueError("condition must have shape [B,A,hidden]")
        token = self.input_projection(torch.cat([
            residual.transpose(1, 2), condition,
            time[:, None, :].expand(-1, self.assets, -1),
        ], dim=-1))
        if self.variant == "v3":
            token = self.transformer(token)
        else:
            context = self.context_projection(torch.cat([condition.mean(dim=1), time], dim=-1))
            for block in self.cross_blocks:
                token = block(token, condition, context)
        result = self.output_projection(self.output_norm(token)).transpose(1, 2)
        result = result - result.mean(dim=-1, keepdim=True)
        return result * mask[:, :, None]


class DirectAssetTokenFlow(AssetTokenResidualFlow):
    """V3 flow from Gaussian noise to complete centered portfolio logits."""

    def __init__(self, **kwargs) -> None:
        super().__init__(variant="v3", **kwargs)

    def condition(self, scenarios: torch.Tensor, holdings: torch.Tensor,
                  base_plan: torch.Tensor, feedback: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
        # The compatibility argument base_plan carries no policy information.
        neutral = torch.full_like(base_plan, 1.0 / self.assets)
        return super().condition(scenarios, holdings, neutral, feedback, mask)

    def target_residual(self, base_plan: torch.Tensor, target_plan: torch.Tensor,
                        mask: torch.Tensor) -> torch.Tensor:
        return centered_logits(target_plan) * mask[:, :, None]

    def apply(self, base_plan: torch.Tensor, residual: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(residual, dim=-1)
        return torch.where(mask[:, :, None].bool(), weights, base_plan)

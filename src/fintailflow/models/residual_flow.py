"""Conditional flow over masked corrections to a finite-horizon base plan."""
from __future__ import annotations

import torch
from torch import nn


def centered_logits(weights: torch.Tensor) -> torch.Tensor:
    logits = torch.log(weights.clamp_min(1e-5))
    return logits - logits.mean(dim=-1, keepdim=True)


class ResidualTrajectoryFlow(nn.Module):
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
        path_dim = horizon * assets
        self.scenario_encoder = nn.Sequential(
            nn.LayerNorm(path_dim), nn.Linear(path_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, embedding_dim),
        )
        condition_dim = embedding_dim + assets + path_dim + assets + horizon
        self.vector_field = nn.Sequential(
            nn.LayerNorm(path_dim + 1 + condition_dim),
            nn.Linear(path_dim + 1 + condition_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, path_dim),
        )

    def condition(
        self,
        scenarios: torch.Tensor,
        holdings: torch.Tensor,
        base_plan: torch.Tensor,
        feedback: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if scenarios.ndim != 4:
            raise ValueError("scenarios must have shape [B,S,H,A]")
        batch = len(scenarios)
        embedding = self.scenario_encoder(
            scenarios.reshape(batch, scenarios.shape[1], -1)
        ).mean(dim=1)
        return torch.cat(
            [embedding, holdings, centered_logits(base_plan).reshape(batch, -1), feedback, mask],
            dim=-1,
        )

    def forward(
        self,
        residual: torch.Tensor,
        time: torch.Tensor,
        condition: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch = len(residual)
        result = self.vector_field(torch.cat([residual.reshape(batch, -1), time, condition], dim=-1))
        result = result.reshape(batch, self.horizon, self.assets)
        result = result - result.mean(dim=-1, keepdim=True)
        return result * mask[:, :, None]

    def target_residual(
        self, base_plan: torch.Tensor, target_plan: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        result = centered_logits(target_plan) - centered_logits(base_plan)
        result = result - result.mean(dim=-1, keepdim=True)
        return result * mask[:, :, None]

    def apply(self, base_plan: torch.Tensor, residual: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(centered_logits(base_plan) + residual, dim=-1)
        return torch.where(mask[:, :, None].bool(), weights, base_plan)

    def sample_residuals(
        self,
        condition: torch.Tensor,
        mask: torch.Tensor,
        *,
        samples: int,
        steps: int,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = len(condition)
        expanded_condition = condition.repeat_interleave(samples, dim=0)
        expanded_mask = mask.repeat_interleave(samples, dim=0)
        if initial_noise is None:
            residual = torch.randn(
                batch * samples, self.horizon, self.assets,
                device=condition.device, dtype=condition.dtype, generator=generator,
            )
        else:
            if initial_noise.shape != (batch, samples, self.horizon, self.assets):
                raise ValueError("initial_noise must have shape [B,K,H,A]")
            residual = initial_noise.to(device=condition.device, dtype=condition.dtype).reshape(
                batch * samples, self.horizon, self.assets).clone()
            if not torch.isfinite(residual).all():
                raise ValueError("initial_noise must be finite")
        residual = (residual - residual.mean(dim=-1, keepdim=True)) * expanded_mask[:, :, None]
        for step in range(steps):
            time = torch.full(
                (len(residual), 1), (step + 0.5) / steps,
                device=residual.device, dtype=residual.dtype,
            )
            residual = residual + self(residual, time, expanded_condition, expanded_mask) / steps
            residual = (residual - residual.mean(dim=-1, keepdim=True)) * expanded_mask[:, :, None]
        return residual.reshape(batch, samples, self.horizon, self.assets)

    def sample_plans(
        self,
        scenarios: torch.Tensor,
        holdings: torch.Tensor,
        base_plan: torch.Tensor,
        feedback: torch.Tensor,
        mask: torch.Tensor,
        *,
        samples: int,
        steps: int,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        condition = self.condition(scenarios, holdings, base_plan, feedback, mask)
        residuals = self.sample_residuals(
            condition, mask, samples=samples, steps=steps, generator=generator,
            initial_noise=initial_noise,
        )
        expanded_base = base_plan[:, None].expand(-1, samples, -1, -1).reshape(-1, self.horizon, self.assets)
        expanded_mask = mask[:, None].expand(-1, samples, -1).reshape(-1, self.horizon)
        plans = self.apply(expanded_base, residuals.reshape(-1, self.horizon, self.assets), expanded_mask)
        return plans.reshape(len(base_plan), samples, self.horizon, self.assets)

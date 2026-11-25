"""PolicyFlow interface for downstream portfolio-policy experiments."""
from __future__ import annotations

import torch
from torch import nn

from .conditional_flow import MarketOutput


class PolicyFlow(nn.Module):
    """Map detached MarketFlow risk states to simplex portfolio weights."""

    def __init__(self, assets: int = 10, hidden: int = 64):
        super().__init__()
        self.assets = assets
        self.head = nn.Sequential(
            nn.Linear(2 * assets, hidden),
            nn.SiLU(),
            nn.Linear(hidden, assets),
        )

    def logits(self, market: MarketOutput) -> torch.Tensor:
        risk_state = market.risk_state.detach()
        if risk_state.ndim == 1:
            risk_state = risk_state.unsqueeze(0)
        return self.head(risk_state)

    def forward(
        self,
        market: MarketOutput,
        reference_weights: torch.Tensor | None = None,
        gate: float = 1.0,
    ) -> torch.Tensor:
        proposal = self.logits(market)
        if reference_weights is None:
            return torch.softmax(proposal, dim=-1)
        reference_logits = torch.log(reference_weights.clamp_min(1e-8))
        return torch.softmax(reference_logits + gate * proposal, dim=-1)

    def residual_update(
        self,
        previous_logits: torch.Tensor,
        market: MarketOutput,
        gate: float = 0.25,
    ) -> torch.Tensor:
        return previous_logits.detach() + gate * self.logits(market)


class PolicyVectorField(nn.Module):
    """Conditional velocity field for portfolio logits."""

    def __init__(
        self,
        assets: int = 10,
        hidden: int = 128,
        condition_dim: int | None = None,
    ):
        super().__init__()
        condition_dim = 3 * assets if condition_dim is None else condition_dim
        self.net = nn.Sequential(
            nn.Linear(assets + condition_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, assets),
        )

    def forward(
        self,
        logits: torch.Tensor,
        time: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(torch.cat([logits, time, condition], dim=-1))


class DiffusionPolicyFlow(nn.Module):
    """Generate simplex portfolio weights with a conditional rectified flow.

    The flow acts in centered log-weight space. Its condition contains the
    detached MarketFlow mean/volatility state and the previous portfolio, so
    transaction costs are part of the policy state.
    """

    def __init__(self, assets: int = 10, hidden: int = 128):
        super().__init__()
        self.assets = assets
        self.vector_field = PolicyVectorField(assets=assets, hidden=hidden)

    def forward(
        self,
        logits: torch.Tensor,
        time: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        return self.vector_field(logits, time, condition)

    def condition(
        self,
        market: MarketOutput,
        previous_weights: torch.Tensor,
    ) -> torch.Tensor:
        risk_state = market.risk_state.detach()
        if risk_state.ndim == 1:
            risk_state = risk_state.unsqueeze(0)
        if previous_weights.ndim == 1:
            previous_weights = previous_weights.unsqueeze(0)
        if len(previous_weights) == 1 and len(risk_state) > 1:
            previous_weights = previous_weights.expand(len(risk_state), -1)
        if len(previous_weights) != len(risk_state):
            raise ValueError("previous_weights and risk_state batch sizes must match")
        return torch.cat([risk_state, previous_weights.detach()], dim=-1)

    @staticmethod
    def weights_to_logits(weights: torch.Tensor) -> torch.Tensor:
        logits = torch.log(weights.clamp_min(1e-4))
        return logits - logits.mean(dim=-1, keepdim=True)

    @staticmethod
    def logits_to_weights(logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=-1)

    def sample_logits(
        self,
        condition: torch.Tensor,
        samples: int = 64,
        steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if condition.ndim == 1:
            condition = condition.unsqueeze(0)
        batch = len(condition)
        expanded_condition = condition.repeat_interleave(samples, dim=0)
        logits = torch.randn(
            batch * samples,
            self.assets,
            device=condition.device,
            dtype=condition.dtype,
            generator=generator,
        )
        for step in range(steps):
            time = torch.full(
                (len(logits), 1),
                (step + 0.5) / steps,
                device=logits.device,
                dtype=logits.dtype,
            )
            logits = logits + self(logits, time, expanded_condition) / steps
        logits = logits.reshape(batch, samples, self.assets)
        return logits - logits.mean(dim=-1, keepdim=True)

    def sample_weights(
        self,
        condition: torch.Tensor,
        samples: int = 64,
        steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return self.logits_to_weights(
            self.sample_logits(condition, samples=samples, steps=steps, generator=generator)
        )


class PolicyConditionEncoder(nn.Module):
    """Encode mean/std, financial risk features, or complete scenario sets."""

    def __init__(
        self,
        mode: str,
        assets: int = 10,
        horizon: int = 5,
        embedding_dim: int = 64,
        hidden: int = 128,
    ):
        super().__init__()
        self.mode = mode
        self.assets = assets
        self.horizon = horizon
        covariance_dim = assets * (assets + 1) // 2
        if mode == "mean_std":
            input_dim = 2 * assets
            self.feature_net = self._feature_net(
                input_dim, hidden, embedding_dim
            )
        elif mode == "risk_features":
            input_dim = 4 * assets + covariance_dim
            self.feature_net = self._feature_net(
                input_dim, hidden, embedding_dim
            )
        elif mode == "scenario_set":
            element_dim = horizon * assets
            self.phi = self._feature_net(element_dim, hidden, embedding_dim)
            self.rho = nn.Sequential(
                nn.LayerNorm(embedding_dim),
                nn.Linear(embedding_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, embedding_dim),
            )
        else:
            raise ValueError(f"unknown policy condition mode: {mode}")

    @staticmethod
    def _feature_net(
        input_dim: int,
        hidden: int,
        output_dim: int,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        if self.mode != "scenario_set":
            return self.feature_net(representation)
        if representation.ndim != 4:
            raise ValueError("scenario_set must have shape [batch, scenarios, horizon, assets]")
        batch, scenarios, horizon, assets = representation.shape
        if horizon != self.horizon or assets != self.assets:
            raise ValueError("scenario_set horizon or asset dimension does not match")
        elements = representation.reshape(batch, scenarios, horizon * assets)
        return self.rho(self.phi(elements).mean(dim=1))


class ScenarioConditionedPolicyFlow(DiffusionPolicyFlow):
    """Policy flow with interchangeable, fixed-width scenario encoders."""

    def __init__(
        self,
        mode: str,
        assets: int = 10,
        horizon: int = 5,
        hidden: int = 128,
        condition_embedding_dim: int = 64,
    ):
        super().__init__(assets=assets, hidden=hidden)
        self.mode = mode
        self.condition_encoder = PolicyConditionEncoder(
            mode=mode,
            assets=assets,
            horizon=horizon,
            embedding_dim=condition_embedding_dim,
            hidden=hidden,
        )
        self.vector_field = PolicyVectorField(
            assets=assets,
            hidden=hidden,
            condition_dim=condition_embedding_dim + assets,
        )

    def encode_condition(
        self,
        representation: torch.Tensor,
        previous_weights: torch.Tensor,
    ) -> torch.Tensor:
        embedding = self.condition_encoder(representation)
        if previous_weights.ndim == 1:
            previous_weights = previous_weights.unsqueeze(0)
        if len(previous_weights) == 1 and len(embedding) > 1:
            previous_weights = previous_weights.expand(len(embedding), -1)
        if len(previous_weights) != len(embedding):
            raise ValueError("previous_weights and representation batch sizes must match")
        return torch.cat([embedding, previous_weights.detach()], dim=-1)

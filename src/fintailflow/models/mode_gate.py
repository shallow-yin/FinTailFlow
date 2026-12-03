"""Small binary controller for deciding when to replace a portfolio-mode latent."""
from __future__ import annotations

import torch
from torch import nn


class ModeSwitchGate(nn.Module):
    """Return a logit for switching from the current latent to a new candidate.

    The gate is deliberately separate from the frozen allocation policy.  Its
    inputs are causal diagnostics of the current allocation, the proposed
    alternative, recent realised portfolio behaviour, and optional ranking
    signals.  A positive logit favours the new latent.
    """

    def __init__(self, input_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.network = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[-1] != self.input_dim:
            raise ValueError("features must have shape [batch, input_dim]")
        return self.network(features).squeeze(-1)

    def probability(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self(features))

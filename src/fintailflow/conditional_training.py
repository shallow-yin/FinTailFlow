"""Training utilities for the conditional rolling policy.

The original CL-BC checkpoint remains the initialization point.  This module
contains small, composable losses and stage helpers so experiments can train a
gate on-policy without coupling it to a particular market data loader.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ConditionalRollingConfig:
    """Shared defaults for the four training stages."""

    horizon: int = 5
    rollout_days: int = 20
    revise_candidates: int = 8
    gate_lr: float = 3e-4
    flow_lr: float = 1e-5
    gate_kl_weight: float = 1e-2
    bc_anchor_weight: float = 1e-2
    cap_repair_log: bool = True


def freeze_module(module: nn.Module, frozen: bool = True) -> None:
    """Freeze/unfreeze a module in-place, preserving optimizer state."""
    for parameter in module.parameters():
        parameter.requires_grad_(not frozen)


def stage1_freeze_flow(flow: nn.Module, gate: nn.Module) -> None:
    """Stage 1: train only the discrete gate over a frozen CL-BC flow."""
    freeze_module(flow, True)
    freeze_module(gate, False)


def stage2_unfreeze_adapters(flow: nn.Module, gate: nn.Module) -> None:
    """Stage 2: unfreeze conditional adapters and the gate.

    Adapters are identified by the conventional ``adapter``/``condition``
    names.  If a model exposes no such names, all flow parameters stay frozen;
    this makes the helper safe for legacy checkpoints.
    """
    freeze_module(flow, True)
    for name, parameter in flow.named_parameters():
        if "adapter" in name.lower() or "condition" in name.lower():
            parameter.requires_grad_(True)
    freeze_module(gate, False)


def stage3_freeze_flow(flow: nn.Module, gate: nn.Module) -> None:
    """Stage 3: optimize the gate with a stop-gradient action utility."""
    freeze_module(flow, True)
    freeze_module(gate, False)


def stage4_unfreeze_joint(flow: nn.Module, gate: nn.Module) -> None:
    """Stage 4: jointly optimize flow adapters and the discrete gate."""
    freeze_module(flow, False)
    freeze_module(gate, False)


def soft_action_labels(utility: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Convert teacher action utilities ``[..., 3]`` into softmax labels."""
    if utility.shape[-1] != 3:
        raise ValueError("utility must have three actions: HOLD, KEEP, REVISE")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return torch.softmax(utility / temperature, dim=-1)


def gate_soft_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross entropy against teacher soft labels used by Stage 1/2."""
    if logits.shape[-1] != 3 or labels.shape != logits.shape:
        raise ValueError("logits and labels must have shape [batch, 3]")
    labels = labels.detach().clamp_min(0)
    labels = labels / labels.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return -(labels * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def gate_expected_utility_loss(
    logits: torch.Tensor,
    utility: torch.Tensor,
    old_probs: torch.Tensor | None = None,
    kl_weight: float = 0.0,
) -> torch.Tensor:
    """Stage 3/4 policy-gradient surrogate with stopped action utilities.

    Maximizing expected utility is equivalent to minimizing the returned loss.
    Utility is detached deliberately: no gradient may flow through the
    closed-loop rollout or future realized returns.
    """
    if logits.shape != utility.shape or logits.shape[-1] != 3:
        raise ValueError("logits and utility must have shape [batch, 3]")
    probs = torch.softmax(logits, dim=-1)
    loss = -(probs * utility.detach()).sum(dim=-1).mean()
    if old_probs is not None:
        if old_probs.shape != probs.shape:
            raise ValueError("old_probs must match logits")
        p = probs.clamp_min(1e-8)
        q = old_probs.detach().clamp_min(1e-8)
        loss = loss + kl_weight * (p * (p.log() - q.log())).sum(dim=-1).mean()
    return loss


def revise_nft_loss(candidate_utility: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Diffusion/NFT ranking loss over REVISE candidates.

    ``candidate_utility`` has shape ``[batch, K]`` and is evaluated on the
    same frozen market path.  The best candidate receives the highest target
    probability while all candidates remain differentiable through their
    generated plans.
    """
    if candidate_utility.ndim != 2 or candidate_utility.shape[1] < 2:
        raise ValueError("candidate_utility must have shape [batch, candidates>=2]")
    target = torch.softmax(candidate_utility.detach() / temperature, dim=-1)
    return -(target * F.log_softmax(candidate_utility, dim=-1)).sum(dim=-1).mean()


def combined_flow_loss(
    fm_loss: torch.Tensor,
    weight_loss: torch.Tensor,
    turnover_loss: torch.Tensor,
    gate_loss: torch.Tensor,
    bc_anchor: torch.Tensor | None = None,
    bc_anchor_weight: float = 0.0,
) -> torch.Tensor:
    """Stage 2 objective; invalid/padded plan positions should be masked upstream."""
    total = fm_loss + weight_loss + turnover_loss + gate_loss
    if bc_anchor is not None:
        total = total + bc_anchor_weight * bc_anchor
    return total


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid remaining-plan positions only."""
    if value.shape != mask.shape and value.shape[: mask.ndim] != mask.shape:
        raise ValueError("value and mask have incompatible shapes")
    m = mask.to(dtype=value.dtype)
    while m.ndim < value.ndim:
        m = m.unsqueeze(-1)
    return (value * m).sum() / m.expand_as(value).sum().clamp_min(1.0)


def build_optimizer(
    gate: nn.Module,
    flow: nn.Module | None = None,
    gate_lr: float = 3e-4,
    flow_lr: float = 1e-5,
) -> torch.optim.Optimizer:
    """Create a stage-aware optimizer, omitting frozen parameters."""
    groups = [{"params": [p for p in gate.parameters() if p.requires_grad], "lr": gate_lr}]
    if flow is not None:
        params = [p for p in flow.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": flow_lr})
    return torch.optim.AdamW(groups, weight_decay=1e-4)


import torch

from fintailflow.conditional_training import (
    gate_expected_utility_loss,
    gate_soft_cross_entropy,
    masked_mean,
    revise_nft_loss,
    soft_action_labels,
)


def test_soft_labels_and_gate_loss_are_finite():
    logits = torch.randn(6, 3, requires_grad=True)
    utility = torch.randn(6, 3)
    labels = soft_action_labels(utility)
    loss = gate_soft_cross_entropy(logits, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_gate_utility_stops_rollout_gradient():
    logits = torch.randn(4, 3, requires_grad=True)
    utility = torch.randn(4, 3, requires_grad=True)
    gate_expected_utility_loss(logits, utility).backward()
    assert logits.grad is not None
    assert utility.grad is None


def test_masked_mean_ignores_invalid_plan_rows():
    values = torch.tensor([[1.0, 3.0], [9.0, 9.0]])
    mask = torch.tensor([1.0, 0.0])
    assert torch.equal(masked_mean(values, mask), torch.tensor(2.0))


def test_revise_nft_loss_supports_multiple_candidates():
    utility = torch.randn(3, 8, requires_grad=True)
    loss = revise_nft_loss(utility)
    loss.backward()
    assert utility.grad is not None

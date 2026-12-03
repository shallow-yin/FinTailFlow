import torch

from fintailflow.models import AssetTokenResidualFlow
from fintailflow.experiments.closed_loop_residual_nft import flow_matching_loss


def test_asset_token_variants_train_and_sample_masked_simplex():
    for variant in ("v3", "v4"):
        model = AssetTokenResidualFlow(assets=3, horizon=2, hidden=16,
                                       embedding_dim=8, variant=variant)
        paths = torch.randn(3, 4, 2, 3)
        holdings = torch.full((3, 3), 1 / 3)
        base = torch.full((3, 2, 3), 1 / 3)
        target = torch.softmax(torch.randn(3, 2, 3), dim=-1)
        feedback = torch.zeros(3, 3)
        mask = torch.tensor([[1., 1.], [1., 0.], [1., 1.]])
        loss = flow_matching_loss(model, paths, holdings, base, feedback, mask, target)
        loss.backward()
        assert torch.isfinite(loss)
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for parameter in model.parameters())
        plans = model.sample_plans(paths, holdings, base, feedback, mask, samples=2, steps=2)
        assert plans.shape == (3, 2, 2, 3)
        assert torch.allclose(plans.sum(-1), torch.ones(3, 2, 2), atol=1e-6)
        assert torch.allclose(plans[1, :, 1], base[1, 1].expand(2, -1))


def test_asset_identity_changes_condition_for_equal_paths():
    model = AssetTokenResidualFlow(assets=2, horizon=3, hidden=16,
                                   embedding_dim=8, variant="v4")
    condition = model.condition(torch.zeros(1, 4, 3, 2),
                                torch.full((1, 2), 0.5),
                                torch.full((1, 3, 2), 0.5),
                                torch.zeros(1, 2), torch.ones(1, 3))
    assert not torch.allclose(condition[:, 0], condition[:, 1])

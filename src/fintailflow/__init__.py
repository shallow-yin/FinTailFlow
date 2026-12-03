"""FinTailFlow: risk-calibrated conditional flow matching experiments."""

__version__ = "0.2.0"

# Public stage losses are imported lazily by experiments; keeping the package
# level export small avoids changing the legacy CL-BC import path.
from .conditional_training import (  # noqa: E402,F401
    ConditionalRollingConfig,
    combined_flow_loss,
    gate_expected_utility_loss,
    gate_soft_cross_entropy,
    revise_nft_loss,
    soft_action_labels,
)

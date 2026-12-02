"""Custom RL models and algorithms for Contact-Explicit Multi-Gait RL."""

from .estimator_ppo import (
  ESTIMATOR_DIM,
  ESTIMATOR_TC_SCALE,
  EstimatorPPO,
  EstimatorRNNModel,
  adapt_legacy_actor_state_dict,
  auto_match_actor_cfg_to_checkpoint,
  unscale_phi_hat,
)

__all__ = [
  "ESTIMATOR_DIM",
  "ESTIMATOR_TC_SCALE",
  "EstimatorPPO",
  "EstimatorRNNModel",
  "adapt_legacy_actor_state_dict",
  "auto_match_actor_cfg_to_checkpoint",
  "unscale_phi_hat",
]

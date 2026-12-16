"""RL configuration for the Unitree Go2 contact-explicit locomotion task.

Optimised for faster convergence and higher tracking precision based on Omar &
Khadiv (L4DC 2026 & SLowRL 2026) and rsl-rl 5.0.1 best practices:
  * Running observation normalisation enabled on both actor and critic so
    heterogeneous inputs (metres, rad/s, binary contact indicators) are scaled
    uniformly from iteration 0.
  * Faster linear entropy decay (0.008 -> 0.001 over 2500 iterations) so the
    policy transitions from broad gait exploration to centimetre-level foot
    placement without needing 5000+ iterations.
  * Per-minibatch advantage normalisation enabled and ``desired_kl = 0.015`` so
    the adaptive LR schedule maintains fast step sizes during early training.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

# Accelerated entropy-decay schedule (read by ContactOnPolicyRunner).
ENTROPY_START = 0.008
ENTROPY_END = 0.001
ENTROPY_DECAY_ITERS = 2500


@dataclass
class RslRlRnnModelCfg(RslRlModelCfg):
  """``RslRlModelCfg`` extended with rsl-rl 5.x ``RNNModel`` fields."""

  class_name: str = "RNNModel"
  rnn_type: str = "gru"  # "gru" (paper) or "lstm".
  rnn_hidden_dim: int = 256
  rnn_num_layers: int = 1


@dataclass
class RslRlEstimatorRnnModelCfg(RslRlRnnModelCfg):
  """Phase 1+2: ``RNNModel`` augmented with a lightweight online terrain &
  per-foot compliance estimator head (``256 -> 64 -> 8``) predicting
  ``phi_hat = (n_x, n_y, n_z, t_c_FL/0.08, t_c_FR/0.08, t_c_RL/0.08, t_c_RR/0.08, d_r)``
  from GRU hidden state."""

  class_name: str = "contact_rl.tasks.contact.rl.estimator_ppo:EstimatorRNNModel"
  estimator_dim: int = 8
  estimator_hidden_dims: tuple[int, ...] = (64,)
  inject_estimate_into_actor: bool = True


@dataclass
class RslRlEstimatorPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """Phase 1+2: ``PPO`` extended with weighted supervised estimator loss ``L_est``."""

  class_name: str = "contact_rl.tasks.contact.rl.estimator_ppo:EstimatorPPO"
  estimator_loss_coef: float = 0.75
  estimator_tc_loss_weight: float = 2.0
  estimator_tc_diff_loss_weight: float = 0.0
  estimator_target_group: str = "estimator_target"


def unitree_go2_ppo_runner_cfg(
  improved: bool = False,
  use_estimator: bool = False,
  estimator_dim: int = 8,
  inject_estimate_into_actor: bool = True,
  estimator_loss_coef: float = 0.75,
  estimator_tc_loss_weight: float = 2.0,
  estimator_tc_diff_loss_weight: float = 0.0,
  experiment_name: str | None = None,
) -> RslRlOnPolicyRunnerCfg:
  """PPO runner cfg with running observation normalisation and fast schedule.

  ``improved=False`` keeps ``experiment_name="go2_contact"`` so ``runs/go2_contact``
  is used by default (matching all VPS scripts), while enabling observation
  normalisation and fast PPO convergence on both tasks.
  When ``use_estimator=True``, enables the Phase 1 online terrain & compliance
  estimator head and supervised ``L_est`` loss in PPO.
  """
  if use_estimator:
    actor_cfg: RslRlRnnModelCfg = RslRlEstimatorRnnModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      rnn_type="gru",
      rnn_hidden_dim=256,
      rnn_num_layers=1,
      estimator_dim=int(estimator_dim),
      estimator_hidden_dims=(64,),
      inject_estimate_into_actor=inject_estimate_into_actor,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    )
    alg_cfg: RslRlPpoAlgorithmCfg = RslRlEstimatorPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=ENTROPY_START,  # Decayed by ContactOnPolicyRunner.
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.015,
      max_grad_norm=1.0,
      normalize_advantage_per_mini_batch=True,
      estimator_loss_coef=estimator_loss_coef,
      estimator_tc_loss_weight=estimator_tc_loss_weight,
      estimator_tc_diff_loss_weight=estimator_tc_diff_loss_weight,
      estimator_target_group="estimator_target",
    )
  else:
    actor_cfg = RslRlRnnModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      rnn_type="gru",
      rnn_hidden_dim=256,
      rnn_num_layers=1,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    )
    alg_cfg = RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=ENTROPY_START,  # Decayed by ContactOnPolicyRunner.
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.015,
      max_grad_norm=1.0,
      normalize_advantage_per_mini_batch=True,
    )

  exp_name = (
    experiment_name
    if experiment_name is not None
    else ("go2_contact_improved" if improved else "go2_contact")
  )
  return RslRlOnPolicyRunnerCfg(
    actor=actor_cfg,
    critic=RslRlRnnModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      rnn_type="gru",
      rnn_hidden_dim=256,
      rnn_num_layers=1,
    ),
    algorithm=alg_cfg,
    seed=42,
    experiment_name=exp_name,
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=5_000,
    logger="tensorboard",
    wandb_project="contact-rl",
    upload_model=False,
  )

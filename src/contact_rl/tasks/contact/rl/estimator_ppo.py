"""Phase 1: Online Terrain & Compliance Estimator for the Blind GRU Actor.

Implements concurrent policy + state-estimator learning on top of
``rsl-rl-lib 5.0.1`` (``RNNModel`` + ``PPO``):

* A lightweight MLP head (``256 -> 64 -> 5``) attached to the Actor's GRU hidden
  representation ``h_t`` predicts the 5D privileged terrain & compliance vector:
      phi_hat_t = (n_x_b, n_y_b, n_z_b, t_c / 0.08, d_r)
  using **only** the blind 87-dim proprioceptive + IMU + contact-goal history.
* During PPO updates, ``EstimatorPPO`` adds the supervised regression loss
      L_est = MSE(phi_hat_t, phi_true_t)
  weighted by ``estimator_loss_coef`` (default ``0.75``) to the total loss,
  shaping both the GRU latent representation and the estimator head.
* When ``inject_estimate_into_actor=True`` (default), the calibrated estimate
  ``phi_hat_t.detach()`` is concatenated with ``h_t`` (``256 + 5 = 261`` dims)
  before the Actor's action MLP head so the policy directly leverages online
  slope and ground compliance estimates without letting PPO surrogate gradients
  distort the physical calibration of ``phi_hat_t`` (Ji et al., IEEE RA-L 2022).
* ``adapt_legacy_actor_state_dict`` guarantees zero-shock transfer from legacy
  256-dim checkpoints (``model_7800.pt`` and ``model_28100.pt``) by copying the
  pretrained ``(512, 256)`` first MLP layer into ``[:, :256]`` and zeroing the
  5 new feedback columns ``[:, 256:261]`` so the policy output at iteration 0
  is identical to the source checkpoint.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models.rnn_model import RNNModel
from rsl_rl.modules import HiddenState
from rsl_rl.utils import unpad_trajectories

ESTIMATOR_DIM: int = 5
ESTIMATOR_TC_SCALE: float = 0.08


def unscale_phi_hat(phi_hat: torch.Tensor) -> dict[str, torch.Tensor]:
  """Convert normalized 5D estimator output ``(..., 5)`` to physical quantities.

  Returns a dict with:
    * ``normal_b``  : unit normal in yaw-aligned base frame ``(..., 3)``
    * ``slope_deg`` : inferred slope inclination angle in degrees ``(...)``
    * ``timeconst_s`` : MuJoCo ``solref[0]`` compliance time constant in seconds ``(...)``
    * ``dampratio`` : MuJoCo ``solref[1]`` damping ratio ``(...)``
  """
  raw_n = phi_hat[..., 0:3]
  norm = torch.clamp(torch.norm(raw_n, dim=-1, keepdim=True), min=1e-6)
  normal_b = raw_n / norm
  nz_clamped = torch.clamp(normal_b[..., 2], min=-1.0, max=1.0)
  slope_deg = torch.acos(nz_clamped) * (180.0 / math.pi)
  timeconst_s = torch.clamp(phi_hat[..., 3] * ESTIMATOR_TC_SCALE, min=0.005, max=0.15)
  dampratio = torch.clamp(phi_hat[..., 4], min=0.2, max=2.5)
  return {
    "normal_b": normal_b,
    "slope_deg": slope_deg,
    "timeconst_s": timeconst_s,
    "dampratio": dampratio,
  }


def adapt_legacy_actor_state_dict(
  actor: nn.Module,
  loaded_actor_sd: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], bool]:
  """Adapt a legacy 256-dim ``RNNModel`` state dict to ``EstimatorRNNModel``.

  Returns ``(adapted_state_dict, was_adapted)``.
  If shapes and keys already match, returns ``(loaded_actor_sd, False)``.
  """
  target_sd = actor.state_dict()
  adapted = dict(loaded_actor_sd)
  was_adapted = False

  # 1. Expand mlp.0.weight from (H, 256) -> (H, 256 + estimator_dim) with zero-init
  #    on the new columns so iteration-0 policy output matches pretrained weights exactly.
  w_key = "mlp.0.weight"
  if w_key in adapted and w_key in target_sd:
    src_w = adapted[w_key]
    dst_w = target_sd[w_key]
    if (
      src_w.ndim == 2
      and dst_w.ndim == 2
      and src_w.shape[0] == dst_w.shape[0]
      and src_w.shape[1] < dst_w.shape[1]
    ):
      new_w = torch.zeros_like(dst_w)
      new_w[:, : src_w.shape[1]] = src_w.to(device=dst_w.device, dtype=dst_w.dtype)
      adapted[w_key] = new_w
      was_adapted = True

  # 2. Populate any newly added estimator head parameters from current initialization.
  for key, val in target_sd.items():
    if key.startswith("estimator.") and key not in adapted:
      adapted[key] = val.clone()
      was_adapted = True

  return adapted, was_adapted


def auto_match_actor_cfg_to_checkpoint(agent_cfg: Any, ckpt_path: str | Any) -> Any:
  """Inspect a checkpoint's ``actor_state_dict`` and align ``agent_cfg.actor``
  (and ``agent_cfg.algorithm``) automatically so evaluating either a legacy v13
  256-dim ``RNNModel`` or a v14 ``EstimatorRNNModel`` checkpoint never fails
  due to ``--task`` mismatch.
  """
  from contact_rl.tasks.contact.config.go2.rl_cfg import (
    RslRlEstimatorPpoAlgorithmCfg,
    RslRlEstimatorRnnModelCfg,
    RslRlRnnModelCfg,
  )
  from mjlab.rl import RslRlPpoAlgorithmCfg

  raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
  actor_sd = raw.get("actor_state_dict") or {}
  if not actor_sd:
    return agent_cfg

  has_est = any(k.startswith("estimator.") for k in actor_sd)
  w0 = actor_sd.get("mlp.0.weight")
  rnn_h = int(getattr(agent_cfg.actor, "rnn_hidden_dim", 256))
  inject = bool(w0 is not None and w0.ndim == 2 and w0.shape[1] > rnn_h)

  if has_est and not isinstance(agent_cfg.actor, RslRlEstimatorRnnModelCfg):
    agent_cfg.actor = RslRlEstimatorRnnModelCfg(
      hidden_dims=agent_cfg.actor.hidden_dims,
      activation=agent_cfg.actor.activation,
      obs_normalization=agent_cfg.actor.obs_normalization,
      distribution_cfg=agent_cfg.actor.distribution_cfg,
      rnn_type=getattr(agent_cfg.actor, "rnn_type", "gru"),
      rnn_hidden_dim=rnn_h,
      rnn_num_layers=getattr(agent_cfg.actor, "rnn_num_layers", 1),
      estimator_dim=ESTIMATOR_DIM,
      estimator_hidden_dims=(64,),
      inject_estimate_into_actor=inject,
    )
    if not isinstance(agent_cfg.algorithm, RslRlEstimatorPpoAlgorithmCfg):
      agent_cfg.algorithm = RslRlEstimatorPpoAlgorithmCfg(
        value_loss_coef=agent_cfg.algorithm.value_loss_coef,
        use_clipped_value_loss=agent_cfg.algorithm.use_clipped_value_loss,
        clip_param=agent_cfg.algorithm.clip_param,
        entropy_coef=agent_cfg.algorithm.entropy_coef,
        num_learning_epochs=agent_cfg.algorithm.num_learning_epochs,
        num_mini_batches=agent_cfg.algorithm.num_mini_batches,
        learning_rate=agent_cfg.algorithm.learning_rate,
        schedule=agent_cfg.algorithm.schedule,
        gamma=agent_cfg.algorithm.gamma,
        lam=agent_cfg.algorithm.lam,
        desired_kl=agent_cfg.algorithm.desired_kl,
        max_grad_norm=agent_cfg.algorithm.max_grad_norm,
        normalize_advantage_per_mini_batch=agent_cfg.algorithm.normalize_advantage_per_mini_batch,
      )
  elif (not has_est) and isinstance(agent_cfg.actor, RslRlEstimatorRnnModelCfg):
    agent_cfg.actor = RslRlRnnModelCfg(
      hidden_dims=agent_cfg.actor.hidden_dims,
      activation=agent_cfg.actor.activation,
      obs_normalization=agent_cfg.actor.obs_normalization,
      distribution_cfg=agent_cfg.actor.distribution_cfg,
      rnn_type=agent_cfg.actor.rnn_type,
      rnn_hidden_dim=rnn_h,
      rnn_num_layers=agent_cfg.actor.rnn_num_layers,
    )
    agent_cfg.algorithm = RslRlPpoAlgorithmCfg(
      value_loss_coef=agent_cfg.algorithm.value_loss_coef,
      use_clipped_value_loss=agent_cfg.algorithm.use_clipped_value_loss,
      clip_param=agent_cfg.algorithm.clip_param,
      entropy_coef=agent_cfg.algorithm.entropy_coef,
      num_learning_epochs=agent_cfg.algorithm.num_learning_epochs,
      num_mini_batches=agent_cfg.algorithm.num_mini_batches,
      learning_rate=agent_cfg.algorithm.learning_rate,
      schedule=agent_cfg.algorithm.schedule,
      gamma=agent_cfg.algorithm.gamma,
      lam=agent_cfg.algorithm.lam,
      desired_kl=agent_cfg.algorithm.desired_kl,
      max_grad_norm=agent_cfg.algorithm.max_grad_norm,
      normalize_advantage_per_mini_batch=agent_cfg.algorithm.normalize_advantage_per_mini_batch,
    )
  return agent_cfg


def _build_estimator_head(
  in_dim: int,
  hidden_dims: tuple[int, ...] | list[int],
  out_dim: int,
) -> nn.Sequential:
  layers: list[nn.Module] = []
  prev = in_dim
  for h in hidden_dims:
    layers.append(nn.Linear(prev, int(h)))
    layers.append(nn.ELU())
    prev = int(h)
  final = nn.Linear(prev, out_dim)
  # Small orthogonal init on final layer keeps early estimator outputs bounded near 0.
  nn.init.orthogonal_(final.weight, gain=0.1)
  nn.init.zeros_(final.bias)
  layers.append(final)
  return nn.Sequential(*layers)


class EstimatorRNNModel(RNNModel):
  """Blind GRU Actor augmented with an online 5D Terrain & Compliance Estimator."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = True,
    distribution_cfg: dict | None = None,
    rnn_type: str = "gru",
    rnn_hidden_dim: int = 256,
    rnn_num_layers: int = 1,
    estimator_dim: int = ESTIMATOR_DIM,
    estimator_hidden_dims: tuple[int, ...] | list[int] = (64,),
    inject_estimate_into_actor: bool = True,
  ) -> None:
    self.rnn_hidden_dim = int(rnn_hidden_dim)
    self.estimator_dim = int(estimator_dim)
    self.estimator_hidden_dims = tuple(int(h) for h in estimator_hidden_dims)
    self.inject_estimate_into_actor = bool(inject_estimate_into_actor)

    super().__init__(
      obs=obs,
      obs_groups=obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
      rnn_type=rnn_type,
      rnn_hidden_dim=rnn_hidden_dim,
      rnn_num_layers=rnn_num_layers,
    )

    self.estimator = _build_estimator_head(
      self.rnn_hidden_dim, self.estimator_hidden_dims, self.estimator_dim
    )
    self.last_phi_hat: torch.Tensor | None = None
    self.last_gru_latent: torch.Tensor | None = None

  def _get_latent_dim(self) -> int:
    """Return input dimension to the action MLP head."""
    if self.inject_estimate_into_actor:
      return self.rnn_hidden_dim + self.estimator_dim
    return self.rnn_hidden_dim

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    """Run obs normalizer -> GRU -> online terrain/compliance estimator head."""
    # Extract & normalize actor-only observations via MLPModel.get_latent.
    obs_norm = super(RNNModel, self).get_latent(obs)
    rnn_out = self.rnn(obs_norm, masks, hidden_state)
    # In batch/recurrent training mode (masks is not None), unpad_trajectories
    # returns [T, B, H]; in rollout/inference mode (masks is None), RNN returns
    # [1, N, H] which squeezes to [N, H].
    gru_latent = rnn_out if masks is not None else rnn_out.squeeze(0)
    self.last_gru_latent = gru_latent

    # If RNN is frozen (e.g. during Critic warmup), detach gru_latent explicitly
    # so estimator updates remain clean and isolated.
    rnn_trainable = any(p.requires_grad for p in self.rnn.parameters())
    est_in = gru_latent if rnn_trainable else gru_latent.detach()
    phi_hat = self.estimator(est_in)
    self.last_phi_hat = phi_hat

    if self.inject_estimate_into_actor:
      # Stop PPO surrogate gradients at phi_hat so the estimator stays strictly
      # calibrated to physical (n_x, n_y, n_z, t_c/0.08, d_r) units.
      return torch.cat([gru_latent, phi_hat.detach()], dim=-1)
    return gru_latent

  @torch.no_grad()
  def predict_terrain_physical(self) -> dict[str, torch.Tensor] | None:
    """Return physical slope/compliance estimate from the most recent forward pass."""
    if self.last_phi_hat is None:
      return None
    return unscale_phi_hat(self.last_phi_hat)

  def as_jit(self) -> nn.Module:
    """Return a TorchScript-compatible copy including the online estimator."""
    if isinstance(self.rnn.rnn, nn.GRU):
      return _TorchEstimatorGRUModel(self)
    raise NotImplementedError(
      f"EstimatorRNNModel JIT export only supports GRU, got {type(self.rnn.rnn)}"
    )

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    """Return an ONNX-exportable copy compatible with ``onnx_compat.export_policy_onnx``."""
    return _OnnxEstimatorGRUModel(self, verbose)


class _TorchEstimatorGRUModel(nn.Module):
  """TorchScript export wrapper for ``EstimatorRNNModel`` (GRU)."""

  def __init__(self, model: EstimatorRNNModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.rnn = copy.deepcopy(model.rnn.rnn)
    self.estimator = copy.deepcopy(model.estimator)
    self.mlp = copy.deepcopy(model.mlp)
    self.inject_estimate_into_actor = bool(model.inject_estimate_into_actor)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.rnn.cpu()
    self.register_buffer(
      "hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    x, h = self.rnn(x.unsqueeze(0), self.hidden_state)
    self.hidden_state[:] = h  # type: ignore[index]
    x = x.squeeze(0)
    if self.inject_estimate_into_actor:
      phi_hat = self.estimator(x)
      x = torch.cat([x, phi_hat], dim=-1)
    out = self.mlp(x)
    return self.deterministic_output(out)

  @torch.jit.export
  def reset(self) -> None:
    self.hidden_state[:] = 0.0  # type: ignore[index]


class _OnnxEstimatorGRUModel(nn.Module):
  """ONNX export wrapper for ``EstimatorRNNModel`` (GRU).

  Preserves the exact ``(obs, h_in) -> (actions, h_out)`` external ONNX I/O
  contract (returning ``(out, h, None)`` just like upstream ``_OnnxRNNModel``
  so ``onnx_compat.DropNoneOutputs`` handles it seamlessly).
  """

  is_recurrent: bool = True

  def __init__(self, model: EstimatorRNNModel, verbose: bool) -> None:
    super().__init__()
    self.verbose = verbose
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.rnn = copy.deepcopy(model.rnn.rnn)
    self.estimator = copy.deepcopy(model.estimator)
    self.mlp = copy.deepcopy(model.mlp)
    self.inject_estimate_into_actor = bool(model.inject_estimate_into_actor)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    if not isinstance(self.rnn, nn.GRU):
      raise NotImplementedError(
        f"_OnnxEstimatorGRUModel supports GRU only, got {type(self.rnn)}"
      )
    self.rnn_type = "gru"
    self.input_size = model.obs_dim
    self.hidden_size = self.rnn.hidden_size
    self.num_layers = self.rnn.num_layers

  def forward(
    self,
    obs: torch.Tensor,
    h_in: torch.Tensor,
    c_in: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    del c_in
    x = self.obs_normalizer(obs)
    x, h = self.rnn(x.unsqueeze(0), h_in)
    x = x.squeeze(0)
    if self.inject_estimate_into_actor:
      phi_hat = self.estimator(x)
      x = torch.cat([x, phi_hat], dim=-1)
    out = self.mlp(x)
    out = self.deterministic_output(out)
    return out, h, None

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    obs = torch.zeros(1, self.input_size)
    h_in = torch.zeros(self.num_layers, 1, self.hidden_size)
    return (obs, h_in)

  @property
  def input_names(self) -> list[str]:
    return ["obs", "h_in"]

  @property
  def output_names(self) -> list[str]:
    return ["actions", "h_out"]


class EstimatorPPO(PPO):
  """PPO with concurrent supervised terrain & compliance estimation loss ``L_est``."""

  def __init__(
    self,
    *args: Any,
    estimator_loss_coef: float = 0.75,
    estimator_target_group: str = "estimator_target",
    **kwargs: Any,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.estimator_loss_coef = float(estimator_loss_coef)
    self.estimator_target_group = str(estimator_target_group)

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    """Load models with automatic legacy 256->261 actor state-dict adaptation."""
    if load_cfg is None:
      load_cfg = {
        "actor": True,
        "critic": True,
        "optimizer": True,
        "iteration": True,
        "rnd": True,
      }

    if load_cfg.get("actor") and "actor_state_dict" in loaded_dict:
      adapted_sd, was_adapted = adapt_legacy_actor_state_dict(
        self.actor, loaded_dict["actor_state_dict"]
      )
      if was_adapted:
        print(
          "[INFO] Adapted legacy 256-dim Actor checkpoint into EstimatorRNNModel "
          "(zero-initialized feedback columns + fresh online estimator head).",
          flush=True,
        )
        loaded_dict = {**loaded_dict, "actor_state_dict": adapted_sd}

    return super().load(loaded_dict, load_cfg, strict)

  def update(self) -> dict[str, float]:
    """Run PPO mini-batch updates with auxiliary supervised MSE loss ``L_est``."""
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_rnd_loss = 0.0 if self.rnd else None
    mean_symmetry_loss = 0.0 if self.symmetry else None
    mean_estimator_loss = 0.0
    mean_slope_rmse_deg = 0.0
    mean_tc_rmse_ms = 0.0
    est_batches = 0

    if self.actor.is_recurrent or self.critic.is_recurrent:
      generator = self.storage.recurrent_mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )
    else:
      generator = self.storage.mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )

    for batch in generator:
      original_batch_size = batch.observations.batch_size[0]

      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          batch.advantages = (batch.advantages - batch.advantages.mean()) / (
            batch.advantages.std() + 1e-8
          )

      if self.symmetry and self.symmetry["use_data_augmentation"]:
        data_augmentation_func = self.symmetry["data_augmentation_func"]
        batch.observations, batch.actions = data_augmentation_func(
          env=self.symmetry["_env"],
          obs=batch.observations,
          actions=batch.actions,
        )
        num_aug = int(batch.observations.batch_size[0] / original_batch_size)
        batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
        batch.values = batch.values.repeat(num_aug, 1)
        batch.advantages = batch.advantages.repeat(num_aug, 1)
        batch.returns = batch.returns.repeat(num_aug, 1)

      # Recompute actor distribution (also populates actor.last_phi_hat!)
      self.actor(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[0],
        stochastic_output=True,
      )
      actions_log_prob = self.actor.get_output_log_prob(batch.actions)
      values = self.critic(
        batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
      )
      distribution_params = tuple(
        p[:original_batch_size] for p in self.actor.output_distribution_params
      )
      entropy = self.actor.output_entropy[:original_batch_size]

      # Adaptive LR via KL divergence (only when actor policy weights are trainable).
      actor_policy_trainable = any(
        p.requires_grad for p in self.actor.mlp.parameters()
      )
      if (
        actor_policy_trainable
        and self.desired_kl is not None
        and self.schedule == "adaptive"
      ):
        with torch.inference_mode():
          kl = self.actor.get_kl_divergence(
            batch.old_distribution_params, distribution_params
          )
          kl_mean = torch.mean(kl)
          if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
            kl_mean /= self.gpu_world_size
          if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
              self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
              self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      # Surrogate loss
      ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
      surrogate = -torch.squeeze(batch.advantages) * ratio
      surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      # Value loss
      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_losses = (values - batch.returns).pow(2)
        value_losses_clipped = (value_clipped - batch.returns).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (batch.returns - values).pow(2).mean()

      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy.mean()
      )

      # Phase 1: Supervised online terrain & compliance estimation loss L_est.
      if (
        self.estimator_loss_coef > 0.0
        and hasattr(self.actor, "last_phi_hat")
        and getattr(self.actor, "last_phi_hat", None) is not None
        and self.estimator_target_group in batch.observations.keys()
      ):
        # NOTE (rsl-rl-lib 5.0.1): ``self.rnn.forward`` already calls
        # ``unpad_trajectories(out, masks)`` before ``self.estimator`` runs, so
        # ``phi_hat`` has shape ``[T, mini_batch_envs, 5]`` with ZERO padded
        # steps. ``unpad_trajectories(raw_target, batch.masks)`` likewise strips
        # all padded steps from ``[T, num_trajs, 5]`` into ``[T, mini_batch_envs, 5]``
        # (do NOT re-index with ``batch.masks`` of shape ``[T, num_trajs]``).
        phi_hat = self.actor.last_phi_hat  # type: ignore[attr-defined]
        raw_target = batch.observations[self.estimator_target_group]
        if batch.masks is not None:
          phi_true = unpad_trajectories(raw_target, batch.masks)
        else:
          phi_true = raw_target
        # Align shapes if augmented or single-step squeezed
        if phi_hat.shape != phi_true.shape:
          phi_hat = phi_hat.reshape_as(phi_true)
        est_loss = F.mse_loss(phi_hat, phi_true.detach())
        loss = loss + self.estimator_loss_coef * est_loss

        with torch.no_grad():
          pred_phys = unscale_phi_hat(phi_hat)
          true_phys = unscale_phi_hat(phi_true)
          slope_rmse = torch.sqrt(
            F.mse_loss(pred_phys["slope_deg"], true_phys["slope_deg"])
          ).item()
          tc_rmse_ms = (
            1000.0
            * torch.sqrt(
              F.mse_loss(pred_phys["timeconst_s"], true_phys["timeconst_s"])
            ).item()
          )
          mean_estimator_loss += float(est_loss.item())
          mean_slope_rmse_deg += float(slope_rmse)
          mean_tc_rmse_ms += float(tc_rmse_ms)
          est_batches += 1

      # Symmetry loss (preserved from upstream rsl_rl 5.0.1)
      if self.symmetry:
        if not self.symmetry["use_data_augmentation"]:
          data_augmentation_func = self.symmetry["data_augmentation_func"]
          batch.observations, _ = data_augmentation_func(
            obs=batch.observations, actions=None, env=self.symmetry["_env"]
          )
        mean_actions = self.actor(batch.observations.detach().clone())
        action_mean_orig = mean_actions[:original_batch_size]
        _, actions_mean_symm = data_augmentation_func(
          obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
        )
        symmetry_loss = F.mse_loss(
          mean_actions[original_batch_size:],
          actions_mean_symm.detach()[original_batch_size:],
        )
        if self.symmetry["use_mirror_loss"]:
          loss = loss + self.symmetry["mirror_loss_coeff"] * symmetry_loss
        else:
          symmetry_loss = symmetry_loss.detach()

      # RND loss (preserved from upstream rsl_rl 5.0.1)
      if self.rnd:
        with torch.no_grad():
          rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])
          rnd_state = self.rnd.state_normalizer(rnd_state)
        predicted_embedding = self.rnd.predictor(rnd_state)
        target_embedding = self.rnd.target(rnd_state).detach()
        rnd_loss = F.mse_loss(predicted_embedding, target_embedding)

      # Backprop & optimizer step
      self.optimizer.zero_grad()
      loss.backward()
      if self.rnd:
        self.rnd_optimizer.zero_grad()
        rnd_loss.backward()

      if self.is_multi_gpu:
        self.reduce_parameters()

      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()
      if self.rnd_optimizer:
        self.rnd_optimizer.step()

      mean_value_loss += float(value_loss.item())
      mean_surrogate_loss += float(surrogate_loss.item())
      mean_entropy += float(entropy.mean().item())
      if mean_rnd_loss is not None:
        mean_rnd_loss += float(rnd_loss.item())
      if mean_symmetry_loss is not None:
        mean_symmetry_loss += float(symmetry_loss.item())

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    if mean_rnd_loss is not None:
      mean_rnd_loss /= num_updates
    if mean_symmetry_loss is not None:
      mean_symmetry_loss /= num_updates

    self.storage.clear()

    loss_dict: dict[str, float] = {
      "value": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
    }
    if est_batches > 0:
      loss_dict["estimator"] = mean_estimator_loss / est_batches
      loss_dict["estimator_slope_rmse_deg"] = mean_slope_rmse_deg / est_batches
      loss_dict["estimator_tc_rmse_ms"] = mean_tc_rmse_ms / est_batches
    if self.rnd and mean_rnd_loss is not None:
      loss_dict["rnd"] = mean_rnd_loss
    if self.symmetry and mean_symmetry_loss is not None:
      loss_dict["symmetry"] = mean_symmetry_loss

    return loss_dict

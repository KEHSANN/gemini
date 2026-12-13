"""Contact-explicit observations for the locomotion task.

The bulk of the task observation (current + next contact sequence, current +
next contact locations in base frame, command duration) is produced by the
:class:`ContactGoalCommand` and read through ``mdp.generated_commands``. This
module adds:
  * ``feet_to_goal_distance`` (actor + critic): relative 3D vector from each
    foot to its current desired contact location in the yaw-aligned base frame,
  * ``foot_contact_state`` (critic only): actual per-foot contact indicator, and
  * ``terrain_and_compliance_privileged`` (critic only): local terrain slope
    normal vector in the yaw-aligned base frame (3 dims) + ground softness
    parameters ``(timeconst / 0.08, dmin)`` (2 dims). Giving ground softness
    and slope to the critic only lets the critic compute unbiased advantages
    across hard/soft and flat/sloped terrains while keeping the 87-dim actor
    input shape unchanged so pre-trained actor weights can be loaded directly!
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from contact_rl.tasks.contact.mdp.contact_command import ContactGoalCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def feet_to_goal_distance(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Relative vector from each foot to its current desired contact location.

  Expressed in the base frame (yaw-only), flattened to ``[N, 4*3 = 12]``.
  """
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, ContactGoalCommand)
  asset: Entity = env.scene[asset_cfg.name]

  goal_w = term.goal_pos_w[:, :, 0, :]  # [N, 4, 3]
  foot_w = asset.data.site_pos_w[:, term.foot_site_ids, :]  # [N, 4, 3]
  rel_w = goal_w - foot_w  # [N, 4, 3]

  yaw = asset.data.heading_w  # [N]
  c, s = torch.cos(yaw), torch.sin(yaw)
  rx, ry, rz = rel_w[..., 0], rel_w[..., 1], rel_w[..., 2]
  xb = c.unsqueeze(-1) * rx + s.unsqueeze(-1) * ry
  yb = -s.unsqueeze(-1) * rx + c.unsqueeze(-1) * ry
  rel_b = torch.stack([xb, yb, rz], dim=-1)  # [N, 4, 3]
  return rel_b.reshape(env.num_envs, -1)


def foot_contact_state(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Actual per-foot contact indicator ``I^act`` (privileged; critic only)."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).float()


def terrain_and_compliance_privileged(
  env: ManagerBasedRlEnv,
  command_name: str = "contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Privileged terrain slope normal (3 dims in yaw-aligned base frame) +
  ground softness parameters ``(timeconst / 0.08, dmin)`` (2 dims), shape ``[N, 5]``.
  Provided to the Critic only!
  """
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, ContactGoalCommand)
  asset: Entity = env.scene[asset_cfg.name]

  n_w = term.effective_support_normal_w()  # [N, 3]
  yaw = asset.data.heading_w  # [N]
  c, s = torch.cos(yaw), torch.sin(yaw)
  nx_b = c * n_w[:, 0] + s * n_w[:, 1]
  ny_b = -s * n_w[:, 0] + c * n_w[:, 1]
  nz_b = n_w[:, 2]

  if hasattr(term, "foot_compliance"):
    tc_norm = term.foot_compliance[:, :, 0].mean(dim=1) / 0.08
    dmin = term.foot_compliance[:, :, 2].mean(dim=1)
  else:
    tc_norm = term.ground_compliance[:, 0] / 0.08
    dmin = term.ground_compliance[:, 1]
  return torch.stack([nx_b, ny_b, nz_b, tc_norm, dmin], dim=-1)


def estimator_target_privileged(
  env: ManagerBasedRlEnv,
  command_name: str = "contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Supervised target ``phi_true_t`` for Phase 1+2 online terrain & per-foot
  compliance estimator, shape ``[N, 8]``:
      ``(n_x_b, n_y_b, n_z_b, t_c_FL/0.08, t_c_FR/0.08, t_c_RL/0.08, t_c_RR/0.08, d_r)``
  Never fed into the Actor observation group — only stored in ``RolloutStorage``
  under ``estimator_target`` to compute weighted ``L_est``.
  """
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, ContactGoalCommand)
  asset: Entity = env.scene[asset_cfg.name]

  n_w = term.effective_support_normal_w()  # [N, 3]
  yaw = asset.data.heading_w  # [N]
  c, s = torch.cos(yaw), torch.sin(yaw)
  nx_b = c * n_w[:, 0] + s * n_w[:, 1]
  ny_b = -s * n_w[:, 0] + c * n_w[:, 1]
  nz_b = n_w[:, 2]

  if hasattr(term, "foot_compliance"):
    tc_feet_norm = term.foot_compliance[:, :, 0] / 0.08  # [N, 4] (FL, FR, RL, RR)
    dampratio = term.foot_compliance[:, :, 1].mean(dim=1)
  else:
    tc_mean = term.ground_compliance[:, 0] / 0.08
    tc_feet_norm = tc_mean.unsqueeze(-1).expand(-1, 4)
    dampratio = getattr(term, "ground_dampratio", torch.ones_like(tc_mean))
  return torch.cat(
    [
      torch.stack([nx_b, ny_b, nz_b], dim=-1),
      tc_feet_norm,
      dampratio.unsqueeze(-1),
    ],
    dim=-1,
  )

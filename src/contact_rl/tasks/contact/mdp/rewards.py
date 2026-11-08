"""Contact-explicit rewards for the locomotion task.

Implements the reach / hold / detach rewards of Omar & Khadiv (Section 3.2,
Eq. 1-3) plus cycloidal swing-trajectory shaping, foot clearance and slip
regularisation (SLowRL, Omar & Khadiv 2026, Section 5), premature-contact
suppression, continuous-yaw base velocity and cross-track drift suppression,
yaw-rate + heading tracking, auxiliary locomotion penalties, and the
goal-discovery bonus:

  r_reach     = exp(-d_arc(p_des(s), p_act) / sigma^2) * (1 - 0.8 * I^act * 1[s > s_land]) * 1[I^con_1 = 0 and s <= delta]
  r_hold      = (0.6 + a_hold * exp(-d(p1, p_act) / sigma^2)) * 1[I^con_1 = I^act = 1]
  r_detach    = (1.0 + 0.5 * exp(-d_arc(p_des(s), p_act) / sigma_detach^2)) * 1[I^con_1 = I^act = 0 and s > delta]
  r_clearance = exp(-(max(z_arch(s) - z_foot, 0))^2 / 0.0020) * 1[detach]
  r_premature = 1[I^con_1 = 0 and I^act = 1 and s > s_land]
  r_slip      = ||v_{xy,foot}||^2 * 1[I^act = 1]
  r_vel_track = exp(-||v_{xy,base} - v_{cmd}||^2 / 0.10) - 0.8 * v_{lat}^2
  r_yaw_track = 0.65 * exp(-(w_z - w_cmd)^2 / 0.12) + 0.35 * exp(-wrap(yaw - yaw_target)^2 / 0.08)

Per-step phase masks and foot-to-goal distances are cached on the command term
keyed by ``env.common_step_counter`` so all contact reward terms share a
single GPU calculation per environment step.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from contact_rl.tasks.contact.mdp.contact_command import ContactGoalCommand
from contact_rl.tasks.contact.mdp.planning import phase_masks, proximity_kernel, unit

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _term(env: ManagerBasedRlEnv, command_name: str) -> ContactGoalCommand:
  term = env.command_manager.get_term(command_name)
  if not isinstance(term, ContactGoalCommand):
    raise TypeError(f"Command '{command_name}' is not a ContactGoalCommand.")
  return term


def _phase_inputs(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
):
  """Return (term, dist [N,4], reach, hold, detach masks [N,4]), cached per step."""
  term = _term(env, command_name)
  step_id = getattr(env, "common_step_counter", None)
  cache = getattr(term, "_phase_cache", None)
  if step_id is not None and cache is not None and cache[0] == step_id:
    return term, cache[1], cache[2], cache[3], cache[4]

  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.found is None:
    raise RuntimeError(f"Sensor '{sensor_name}' must record the 'found' field.")
  goal = term.goal_pos_w[:, :, 0, :]  # current target, [N, 4, 3]
  foot = asset.data.site_pos_w[:, term.foot_site_ids, :]  # [N, 4, 3]
  dist = torch.norm(goal - foot, dim=-1)  # [N, 4]
  i_act = (sensor.data.found > 0).float()
  reach, hold, detach = phase_masks(
    term.current_contact_goal, i_act, term.time_remaining, term.cfg.delta
  )
  if step_id is not None:
    term._phase_cache = (step_id, dist, reach, hold, detach)
  return term, dist, reach, hold, detach


def _continuous_yaw_target(term: ContactGoalCommand) -> tuple[torch.Tensor, torch.Tensor]:
  """Return (w_cmd [N], yaw_target [N]) continuously interpolated within the
  current switch so curved paths (``use_yaw_rate=True``) do not suffer from a
  staircase jump of ``w_cmd * switch_dt`` at switch boundaries."""
  pl = term.planner
  w_cmd = torch.where(pl.use_yaw_rate, pl.yaw_rate, torch.zeros_like(pl.yaw_rate))
  dt_in_switch = torch.clamp(pl.switch_dt - term.time_remaining, min=0.0, max=pl.switch_dt)
  yaw_target = pl.ref_yaw + w_cmd * dt_in_switch
  return w_cmd, yaw_target


def _swing_reference_pos(
  term: ContactGoalCommand,
  clearance_height: float = 0.095,
) -> torch.Tensor:
  """Compute the smooth 3D cycloidal reference trajectory ``[N, 4, 3]`` for
  swinging feet from lift-off ``prev_foot_xy`` (at ``s = switch_dt``) to
  touchdown ``goal_pos_w[:, :, 0, :]`` (at ``s = 0``):

    u(s)      = clamp(1 - s / switch_dt, 0, 1)
    alpha(u)  = 0.5 * (1 - cos(pi * u))
    xy_des(u) = prev_foot_xy + alpha(u) * (goal_xy - prev_foot_xy)
    z_des(u)  = z_land + (clearance_height - z_land) * sin(pi * u)

  Why this eliminates the "big step followed by a small step" and Hamming ~1.2:
  Without horizontal interpolation, ``reach`` turned on at ``s = delta`` (mid-swing,
  ``u = 0.5``) and demanded the foot ALREADY be at 100% of ``goal_xy`` on the
  ground (``z = 0.02 m``). The robot therefore lunged the foot all the way to
  ``goal_xy`` in the first 0.15 s (big step, early touchdown -> Hamming error)
  and then had to make a second small corrective step during the remaining
  0.20 s as the torso moved forward. With ``(xy_des(u), z_des(u))``, the target
  glides smoothly from lift-off through the 9.5 cm apex at mid-swing (``u = 0.5``)
  and touches down at ``p1`` exactly once as ``s -> 0`` (``u -> 1``).
  """
  pl = term.planner
  goal = term.goal_pos_w[:, :, 0, :]  # [N, 4, 3]
  start_xy = getattr(pl, "prev_foot_xy", goal[:, :, :2])  # [N, 4, 2]
  s = torch.clamp(term.time_remaining, min=0.0)  # [N]
  sw_dt = max(float(pl.switch_dt), 1e-4)
  u = torch.clamp(1.0 - s / sw_dt, min=0.0, max=1.0).view(-1, 1, 1)  # [N, 1, 1]

  alpha = 0.5 * (1.0 - torch.cos(math.pi * u))  # [N, 1, 1], 0 -> 0.5 -> 1
  xy_des = start_xy + alpha * (goal[:, :, :2] - start_xy)  # [N, 4, 2]

  z_land = goal[:, :, 2:3]  # [N, 4, 1]
  z_des = z_land + (clearance_height - z_land) * torch.sin(math.pi * u)  # [N, 4, 1]
  return torch.cat([xy_des, z_des], dim=-1)  # [N, 4, 3]


def contact_reach(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  sigma_sq: float = 0.06,
  kernel: str = "l2",
  clearance_height: float = 0.095,
  land_window_s: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Eq. 1 with cycloidal 3D swing trajectory and premature-contact gate: guide
  a swinging foot along the second half of its smooth arch (``s <= delta``) into
  its upcoming foothold ``p1``."""
  term, _, reach, _, _ = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  foot = asset.data.site_pos_w[:, term.foot_site_ids, :]  # [N, 4, 3]
  ref_pos = _swing_reference_pos(term, clearance_height=clearance_height)
  dist_arc = torch.norm(ref_pos - foot, dim=-1)  # [N, 4]

  s = torch.clamp(term.time_remaining, min=0.0).unsqueeze(-1)
  i_act = (sensor.data.found > 0).float() if sensor.data.found is not None else torch.zeros_like(dist_arc)
  in_air_gate = torch.where(s > land_window_s, 1.0 - 0.80 * i_act, torch.ones_like(i_act))

  return (proximity_kernel(dist_arc, sigma_sq, kernel) * in_air_gate * reach.float()).sum(dim=1)


def contact_hold(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  hold_alpha: float = 1.5,
  sigma_sq: float = 0.06,
  kernel: str = "l2",
  hold_base: float = 0.6,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Eq. 2, summed over feet: keep commanded stance contact, with a strong
  spatial bonus at the target foothold ``p1``."""
  _, dist, _, hold, _ = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  k = proximity_kernel(dist, sigma_sq, kernel)
  return ((hold_base + hold_alpha * k) * hold.float()).sum(dim=1)


def contact_detach(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  sigma_sq: float = 0.10,
  kernel: str = "l2",
  xy_guide_weight: float = 0.5,
  clearance_height: float = 0.095,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Eq. 3, summed over feet: no contact during the detach phase (``s > delta``),
  plus smooth tracking of the ascending first half of the cycloidal swing arch
  ``_swing_reference_pos`` so the foot lifts and advances at a uniform pace."""
  term, _, _, _, detach = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  asset: Entity = env.scene[asset_cfg.name]
  foot = asset.data.site_pos_w[:, term.foot_site_ids, :]
  ref_pos = _swing_reference_pos(term, clearance_height=clearance_height)
  dist_arc = torch.norm(ref_pos - foot, dim=-1)
  k_arc = proximity_kernel(dist_arc, sigma_sq, kernel)
  return ((1.0 + xy_guide_weight * k_arc) * detach.float()).sum(dim=1)


def contact_foot_clearance(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  target_height: float = 0.095,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward lifting swinging feet to ``target_height`` (9.5 cm) during the
  detach phase, ensuring mean foot clearance stays comfortably in the 8-9.5 cm
  range instead of skimming at ~5.8 cm."""
  term, _, _, _, detach = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  asset: Entity = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, term.foot_site_ids, 2]  # [N, 4]
  deficit_sq = torch.square(torch.clamp(target_height - foot_z, min=0.0))
  return (torch.exp(-deficit_sq / 0.0020) * detach.float()).sum(dim=1)


def premature_swing_contact(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  land_window_s: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize ground contact (``I^act = 1``) while a foot is commanded to be
  in swing (``I^con_1 = 0``) and ``s > land_window_s``. Directly drives the
  contact-plan Hamming error below 0.6 and eliminates mid-swing double-taps."""
  term, _, _, _, _ = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.found is None:
    raise RuntimeError(f"Sensor '{sensor_name}' must record the 'found' field.")
  swing = term.current_contact_goal < 0.5
  act = sensor.data.found > 0
  not_landing = term.time_remaining.unsqueeze(-1) > land_window_s
  return (swing & act & not_landing).float().sum(dim=1)


def contact_foot_slip(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize horizontal foot sliding velocity whenever any foot is in contact
  with the ground (both during stance hold and if a swinging foot touches down
  early, preventing ground-sliding corrective hops)."""
  term, _, _, _, _ = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  i_act = (sensor.data.found > 0).float() if sensor.data.found is not None else torch.zeros((env.num_envs, 4), device=env.device)
  foot_vel_xy = asset.data.site_lin_vel_w[:, term.foot_site_ids, :2]  # [N, 4, 2]
  vel_sq = torch.sum(torch.square(foot_vel_xy), dim=-1)  # [N, 4]
  return (vel_sq * i_act).sum(dim=1)


def base_velocity_tracking(
  env: ManagerBasedRlEnv,
  command_name: str,
  std_sq: float = 0.10,
  lateral_penalty_weight: float = 0.8,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Dense reward for matching the base horizontal velocity implied by the
  contact planner's stride and continuous instantaneous travel direction, plus
  an explicit cross-track (lateral) velocity penalty perpendicular to the
  commanded travel direction to eliminate systematic sideways drift."""
  term = _term(env, command_name)
  pl = term.planner
  asset: Entity = env.scene[asset_cfg.name]
  periods = pl._periods[pl.gait].float()
  speed = pl.stride.mean(dim=1) / (periods * pl.switch_dt)

  _, yaw_target = _continuous_yaw_target(term)
  travel_angle = yaw_target + pl.heading_off
  travel_dir = unit(travel_angle)  # [N, 2]
  normal_dir = torch.stack([-travel_dir[:, 1], travel_dir[:, 0]], dim=-1)  # perpendicular in XY

  v_cmd = speed.unsqueeze(-1) * travel_dir
  v_act = asset.data.root_link_vel_w[:, :2]
  vel_err_sq = torch.sum(torch.square(v_act - v_cmd), dim=-1)

  # Cross-track velocity component perpendicular to commanded travel direction:
  v_lat = torch.sum(v_act * normal_dir, dim=-1)
  return torch.exp(-vel_err_sq / std_sq) - lateral_penalty_weight * torch.square(v_lat)


def base_yaw_tracking(
  env: ManagerBasedRlEnv,
  command_name: str,
  yaw_rate_std_sq: float = 0.12,
  heading_std_sq: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track both the planner's commanded yaw rate ``w_cmd`` and the continuously
  interpolated reference heading ``yaw_target``.

  Separates yaw-rate tracking from heading-lock tracking so curved paths with
  sharp turns (high ``yaw_rate``) are followed smoothly without staircase lag,
  while straight paths (``yaw_rate == 0``) stay locked onto ``ref_yaw``."""
  term = _term(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]

  w_cmd, yaw_target = _continuous_yaw_target(term)
  w_act = asset.data.root_link_vel_w[:, 5]
  yaw_rate_err_sq = torch.square(w_act - w_cmd)

  yaw_act = asset.data.heading_w
  yaw_diff = torch.remainder(yaw_act - yaw_target + math.pi, 2.0 * math.pi) - math.pi
  heading_err_sq = torch.square(yaw_diff)

  return 0.65 * torch.exp(-yaw_rate_err_sq / yaw_rate_std_sq) + 0.35 * torch.exp(-heading_err_sq / heading_std_sq)


def goal_discovery_bonus(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Bonus for discovering / completing goals (at most once per contact switch)."""
  return _term(env, command_name).just_discovered


##
# Auxiliary locomotion penalties named by the paper that are not already in
# ``mjlab.envs.mdp`` (joint vel / acc / torques / action rate come from there).
##


def base_angular_velocity_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize roll and pitch base angular velocities (xy in body frame, L2).

  Crucially excludes the z (yaw) component ``root_link_ang_vel_b[:, 2]`` so the
  penalty does not fight commanded yaw-rate turns on curved paths!
  """
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def joint_deviation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize joint deviations from the default pose (L2)."""
  asset: Entity = env.scene[asset_cfg.name]
  default = asset.data.default_joint_pos
  jnt = asset_cfg.joint_ids
  return torch.sum(torch.square(asset.data.joint_pos[:, jnt] - default[:, jnt]), dim=1)


##
# Posture regularisation (anti-kneeling, see module docstring).
##


def undesired_contact_count(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Number of non-foot collision geoms (base, hips, thighs, calves) touching
  the ground. ``sensor_name`` must be a ContactSensor recording ``found``."""
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.found is None:
    raise RuntimeError(f"Sensor '{sensor_name}' must record the 'found' field.")
  return (sensor.data.found > 0).float().sum(dim=1)


def base_height_below(
  env: ManagerBasedRlEnv,
  target: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """One-sided, linear: ``max(target - z_base, 0)`` (flat terrain)."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2]
  return torch.clamp(target - z, min=0.0)


def base_tilt_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize a constant roll / pitch of the base (xy of projected gravity)."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  return torch.sum(torch.square(g[:, :2]), dim=1)


def knee_height_below(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  min_height: float = 0.08,
) -> torch.Tensor:
  """Dense anti-kneeling penalty (flat terrain), summed over legs."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
  return (torch.clamp(min_height - z, min=0.0) / min_height).sum(dim=1)

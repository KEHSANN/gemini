"""Contact-explicit rewards for the locomotion task.

Implements the reach / hold / detach rewards of Omar & Khadiv (Section 3.2,
Eq. 1-3) plus cycloidal swing-trajectory shaping, foot clearance and slip
regularisation (SLowRL, Omar & Khadiv 2026, Section 5), premature-contact
suppression, continuous-yaw base velocity and cross-track drift suppression,
yaw-rate + heading tracking, auxiliary locomotion penalties, and the
goal-discovery bonus.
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
  foot = asset.data.site_pos_w[:, term.foot_site_ids, :]  # [N, 4, 3]
  dist = term.stance_adjusted_foot_dist(foot)  # [N, 4]
  i_act = (sensor.data.found > 0).float()
  sw_dt = getattr(term, "current_switch_dt", None)
  if sw_dt is None:
    sw_dt = getattr(term, "custom_switch_dt", None)
  delta_eff = (
    torch.minimum(torch.full_like(term.time_remaining, term.cfg.delta), 0.5 * sw_dt)
    if sw_dt is not None
    else term.cfg.delta
  )
  reach, hold, detach = phase_masks(
    term.current_contact_goal, i_act, term.time_remaining, delta_eff
  )
  if step_id is not None:
    term._phase_cache = (step_id, dist, reach, hold, detach)
  return term, dist, reach, hold, detach


def _active_switch_dt(term: ContactGoalCommand) -> torch.Tensor | float:
  """Return per-env active command duration ``S_i`` (supports Phase 3 duration curriculum)."""
  sw_dt = getattr(term, "current_switch_dt", None)
  if sw_dt is not None:
    return torch.clamp(sw_dt, min=1e-4)
  custom = getattr(term, "custom_switch_dt", None)
  if custom is not None:
    return torch.clamp(custom, min=1e-4)
  return max(float(term.planner.switch_dt), 1e-4)


def _continuous_yaw_target(term: ContactGoalCommand) -> tuple[torch.Tensor, torch.Tensor]:
  """Return (w_cmd [N], yaw_target [N]) continuously interpolated within the
  current switch so curved paths (``use_yaw_rate=True``) do not suffer from a
  staircase jump of ``w_cmd * switch_dt`` at switch boundaries."""
  pl = term.planner
  w_cmd = torch.where(pl.use_yaw_rate, pl.yaw_rate, torch.zeros_like(pl.yaw_rate))
  sw_dt = _active_switch_dt(term)
  dt_in_switch = torch.clamp(sw_dt - term.time_remaining, min=0.0)
  if isinstance(sw_dt, torch.Tensor):
    dt_in_switch = torch.minimum(dt_in_switch, sw_dt)
  else:
    dt_in_switch = torch.clamp(dt_in_switch, max=sw_dt)
  yaw_target = pl.ref_yaw + w_cmd * dt_in_switch
  return w_cmd, yaw_target


def _soft_swing_clearance_bonus(
  term: ContactGoalCommand,
  gain: float = 0.65,
  max_bonus: float = 0.035,
) -> torch.Tensor:
  """Per-foot extra swing arch clearance ``[N, 4]`` on soft compliant ground.

  Compensates for the 3-5 cm initial depth a stance foot sinks into spongy
  surfaces so swinging feet lift cleanly above rising undulating wave slopes
  instead of snagging during detach (zero on hard ground and zero when
  ``sink_mode == 'none'`` for fair Phase 4 ablations).
  """
  if getattr(term.cfg, "sink_mode", "static") == "none":
    return torch.zeros((term.num_envs, 4), device=term.device)
  if hasattr(term, "foot_compliance"):
    tc_feet = term.foot_compliance[:, :, 0]  # [N, 4]
  else:
    tc_feet = term.ground_compliance[:, 0].unsqueeze(-1).expand(-1, 4)
  return torch.clamp((tc_feet - 0.025) * float(gain), min=0.0, max=float(max_bonus))


def _swing_reference_pos(
  term: ContactGoalCommand,
  clearance_height: float = 0.095,
) -> torch.Tensor:
  """Compute the smooth 3D cycloidal reference trajectory ``[N, 4, 3]`` for
  swinging feet from lift-off ``prev_foot_xy`` (at ``s = switch_dt``) to
  touchdown ``goal_pos_w[:, :, 0, :]`` (at ``s = 0``), following the sloped
  terrain surface elevation along the step (with per-foot soft-ground clearance
  compensation so sunken feet clear rising undulating crests cleanly).
  """
  pl = term.planner
  goal = term.goal_pos_w[:, :, 0, :]  # [N, 4, 3]
  start_xy = getattr(pl, "prev_foot_xy", goal[:, :, :2])  # [N, 4, 2]
  s = torch.clamp(term.time_remaining, min=0.0)  # [N]
  sw_dt = _active_switch_dt(term)
  u = torch.clamp(1.0 - s / sw_dt, min=0.0, max=1.0).view(-1, 1, 1)  # [N, 1, 1]

  alpha = 0.5 * (1.0 - torch.cos(math.pi * u))  # [N, 1, 1], 0 -> 0.5 -> 1
  xy_des = start_xy + alpha * (goal[:, :, :2] - start_xy)  # [N, 4, 2]

  # Evaluate the terrain surface elevation directly under xy_des(u) so the
  # swing arch follows uphill/downhill slopes and undulating waves seamlessly!
  z_surf = term.surface_height_at(xy_des).unsqueeze(-1)  # [N, 4, 1]
  extra_clear = _soft_swing_clearance_bonus(term).unsqueeze(-1)  # [N, 4, 1]
  z_land = z_surf + float(term.cfg.foot_target_height)
  z_peak = z_surf + clearance_height + extra_clear
  z_des = z_land + (z_peak - z_land) * torch.sin(math.pi * u)  # [N, 4, 1]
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


# ---------------------------------------------------------------------------
# Phase 4 Baseline 1: Pure L4DC-2026 Paper Rewards (Omar & Khadiv, Eq. 1-3)
# Raw Euclidean foot-to-goal distance, NO 3D cycloidal arch, NO in-air gate,
# NO sinkage forgiveness d_sink, NO ascending XY/Z detach guide.
# ---------------------------------------------------------------------------


def paper_contact_reach(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  sigma_sq: float = 0.06,
  kernel: str = "l2",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Pure paper Eq. 1: ``exp(-||p1 - p_act||_2 / sigma^2) * 1[I^con_1=0 & s<=delta]``."""
  term, _, reach, _, _ = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  asset: Entity = env.scene[asset_cfg.name]
  foot = asset.data.site_pos_w[:, term.foot_site_ids, :]  # [N, 4, 3]
  raw_dist = torch.norm(term.goal_pos_w[:, :, 0, :] - foot, dim=-1)
  return (proximity_kernel(raw_dist, sigma_sq, kernel) * reach.float()).sum(dim=1)


def paper_contact_hold(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  hold_alpha: float = 1.5,
  sigma_sq: float = 0.06,
  kernel: str = "l2",
  hold_base: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Pure paper Eq. 2: ``(1 + alpha * exp(-||p1 - p_act||_2 / sigma^2)) * 1[I^con=I^act=1]``."""
  term, _, _, hold, _ = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  asset: Entity = env.scene[asset_cfg.name]
  foot = asset.data.site_pos_w[:, term.foot_site_ids, :]
  raw_dist = torch.norm(term.goal_pos_w[:, :, 0, :] - foot, dim=-1)
  k = proximity_kernel(raw_dist, sigma_sq, kernel)
  return ((hold_base + hold_alpha * k) * hold.float()).sum(dim=1)


def paper_contact_detach(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Pure paper Eq. 3: ``1[I^con_1=0 & I^act=0 & s > delta]``."""
  _, _, _, _, detach = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  return detach.float().sum(dim=1)


def contact_foot_clearance(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  target_height: float = 0.095,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward lifting swinging feet to ``target_height`` (9.5 cm) above the local
  terrain surface during the detach phase."""
  term, _, _, _, detach = _phase_inputs(env, command_name, sensor_name, asset_cfg)
  asset: Entity = env.scene[asset_cfg.name]
  foot_pos = asset.data.site_pos_w[:, term.foot_site_ids, :]  # [N, 4, 3]
  z_surf = term.surface_height_at(foot_pos[:, :, :2])  # [N, 4]
  foot_clearance_above_surf = foot_pos[:, :, 2] - z_surf
  target_eff = target_height + _soft_swing_clearance_bonus(term)  # [N, 4]
  deficit_sq = torch.square(torch.clamp(target_eff - foot_clearance_above_surf, min=0.0))
  return (torch.exp(-deficit_sq / 0.0020) * detach.float()).sum(dim=1)


def premature_swing_contact(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  land_window_s: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize ground contact (``I^act = 1``) while a foot is commanded to be
  in swing (``I^con_1 = 0``) and ``s > land_window_s``."""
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
  with the ground."""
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
  contact planner's stride and continuous instantaneous travel direction."""
  term = _term(env, command_name)
  pl = term.planner
  asset: Entity = env.scene[asset_cfg.name]
  periods = pl._periods[pl.gait].float()
  sw_dt = _active_switch_dt(term)
  speed = pl.stride.mean(dim=1) / (periods * sw_dt)

  _, yaw_target = _continuous_yaw_target(term)
  travel_angle = yaw_target + pl.heading_off
  travel_dir = unit(travel_angle)  # [N, 2]
  normal_dir = torch.stack([-travel_dir[:, 1], travel_dir[:, 0]], dim=-1)

  v_cmd = speed.unsqueeze(-1) * travel_dir
  v_act = asset.data.root_link_vel_w[:, :2]
  vel_err_sq = torch.sum(torch.square(v_act - v_cmd), dim=-1)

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
  interpolated reference heading ``yaw_target``."""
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


def base_angular_velocity_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize roll and pitch base angular velocities (xy in body frame, L2)."""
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


def undesired_contact_count(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Number of non-foot collision geoms touching the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  if sensor.data.found is None:
    raise RuntimeError(f"Sensor '{sensor_name}' must record the 'found' field.")
  return (sensor.data.found > 0).float().sum(dim=1)


def base_height_below(
  env: ManagerBasedRlEnv,
  target: float = 0.25,
  allow_soft_sink: bool = True,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """One-sided, linear: ``max(target - (z_base - z_surface + d_sink), 0)``."""
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  z = pos[:, 2]
  cm = getattr(env, "command_manager", None)
  if cm is not None and "contact" in getattr(cm, "active_terms", ()):
    term = cm.get_term("contact")
    if hasattr(term, "surface_height_at"):
      z_surf = term.surface_height_at(pos[:, :2])
      if allow_soft_sink:
        if hasattr(term, "compute_foot_sink_allowance"):
          # Cap torso forgiveness to mean sinkage <= 2.8 cm (rather than peak single-foot
          # 5.2 cm) and halve on undulating waves (ptype == 1) so the belly never clips
          # convex sinusoidal wave crests!
          soft_sink = torch.clamp(term.compute_foot_sink_allowance().mean(dim=1), max=0.028)
        else:
          soft_sink = torch.clamp((term.ground_compliance[:, 0] - 0.025) * 0.55, min=0.0, max=0.028)
        if hasattr(term, "env_patch_type"):
          soft_sink = torch.where(term.env_patch_type == 1, 0.5 * soft_sink, soft_sink)
      else:
        soft_sink = 0.0
      z = z - z_surf + soft_sink
  return torch.clamp(target - z, min=0.0)


def base_tilt_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize roll / pitch of the base relative to the terrain slope normal."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  cm = getattr(env, "command_manager", None)
  if cm is not None and "contact" in getattr(cm, "active_terms", ()):
    term = cm.get_term("contact")
    if hasattr(term, "effective_support_normal_w") and hasattr(asset.data, "heading_w"):
      n_w = term.effective_support_normal_w()
      yaw = asset.data.heading_w
      c, s = torch.cos(yaw), torch.sin(yaw)
      nx_b = c * n_w[:, 0] + s * n_w[:, 1]
      ny_b = -s * n_w[:, 0] + c * n_w[:, 1]
      return torch.square(g[:, 0] + nx_b) + torch.square(g[:, 1] + ny_b)
    if hasattr(term, "env_normals") and hasattr(asset.data, "heading_w"):
      n_w = term.env_normals
      yaw = asset.data.heading_w
      c, s = torch.cos(yaw), torch.sin(yaw)
      nx_b = c * n_w[:, 0] + s * n_w[:, 1]
      ny_b = -s * n_w[:, 0] + c * n_w[:, 1]
      return torch.square(g[:, 0] + nx_b) + torch.square(g[:, 1] + ny_b)
  return torch.sum(torch.square(g[:, :2]), dim=1)


def knee_height_below(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  min_height: float = 0.08,
  allow_soft_sink: bool = True,
) -> torch.Tensor:
  """Dense anti-kneeling penalty (slope- and soft-ground aware), summed over legs."""
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  z = pos[:, :, 2]
  cm = getattr(env, "command_manager", None)
  if cm is not None and "contact" in getattr(cm, "active_terms", ()):
    term = cm.get_term("contact")
    if hasattr(term, "surface_height_at"):
      z_surf = term.surface_height_at(pos[:, :, :2])
      if allow_soft_sink:
        if hasattr(term, "compute_foot_sink_allowance"):
          # Cap knee forgiveness <= 2.8 cm and halve on undulating waves (ptype == 1)
          # to prevent knees/thighs from scraping convex wave crests on soft ground.
          soft_sink = torch.clamp(term.compute_foot_sink_allowance(), max=0.028)
        else:
          soft_sink = torch.clamp((term.ground_compliance[:, 0] - 0.025) * 0.55, min=0.0, max=0.028).unsqueeze(-1)
        if hasattr(term, "env_patch_type"):
          is_undul = (term.env_patch_type == 1).unsqueeze(-1)
          soft_sink = torch.where(is_undul, 0.5 * soft_sink, soft_sink)
      else:
        soft_sink = 0.0
      z = z - z_surf + soft_sink
  return (torch.clamp(min_height - z, min=0.0) / min_height).sum(dim=1)

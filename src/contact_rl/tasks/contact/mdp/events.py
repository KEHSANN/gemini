"""Startup consistency checks, slope-aware resets, and curriculum-scaled soft-ground randomisation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

from contact_rl.tasks.contact.mdp.contact_command import ContactGoalCommand
from contact_rl.tasks.contact.mdp.planning import yaw_from_quat_wxyz

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _quat_from_z_to_normal(normals: torch.Tensor) -> torch.Tensor:
  """Unit quaternion ``[n, 4]`` rotating ``[0, 0, 1]`` to ``normals [n, 3]``."""
  nx, ny, nz = normals[:, 0], normals[:, 1], normals[:, 2]
  w = 1.0 + nz
  vx = -ny
  vy = nx
  vz = torch.zeros_like(w)
  q = torch.stack([w, vx, vy, vz], dim=-1)
  norm = torch.norm(q, dim=-1, keepdim=True)
  return torch.where(
    norm > 1e-6,
    q / torch.clamp(norm, min=1e-6),
    torch.tensor([1.0, 0.0, 0.0, 0.0], device=normals.device),
  )


def reset_root_state_on_terrain(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]] | None = None,
  command_name: str = "contact",
  split_straddle_prob: float = 0.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset robot root state on flat OR sloped terrain up to 20 degrees.

  Computes the exact terrain surface height ``z_surface(x, y)`` at the sampled
  spawn XY, adds ``h0 / nz`` vertical clearance, and aligns the initial base
  orientation with the local slope normal.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

  asset: Entity = env.scene[asset_cfg.name]
  default_root_state = asset.data.default_root_state
  assert default_root_state is not None
  root_states = default_root_state[env_ids].clone()

  range_list = [
    pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]
  ]
  ranges = torch.tensor(range_list, device=env.device, dtype=torch.float32)
  pose_samples = sample_uniform(
    ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=env.device
  )

  positions = (
    root_states[:, 0:3] + pose_samples[:, 0:3] + env.scene.env_origins[env_ids]
  )

  # Query exact slope surface elevation and normal if ContactGoalCommand is active.
  slope_quat = None
  if hasattr(env, "command_manager") and command_name in getattr(env.command_manager, "active_terms", ()):
    term = env.command_manager.get_term(command_name)
    if isinstance(term, ContactGoalCommand):
      term.refresh_env_origins(env_ids)
      ids_long = env_ids.to(device=env.device, dtype=torch.long)
      if split_straddle_prob > 0.0 and hasattr(term, "env_patch_type"):
        # On Split-Stiffness patches (ptype == 2), spawn directly straddling the
        # y_local = 0 stiffness seam (50% +X, 50% -X within +-0.35 rad) so both
        # Left-Hard/Right-Soft and Left-Soft/Right-Hard orientations are seen.
        is_split = term.env_patch_type[ids_long] == 2
        straddle = is_split & (
          torch.rand(len(env_ids), device=env.device) < float(split_straddle_prob)
        )
        if torch.any(straddle):
          s_loc = torch.nonzero(straddle, as_tuple=False).squeeze(-1)
          oy = env.scene.env_origins[ids_long[s_loc], 1]
          positions[s_loc, 1] = oy + (
            torch.rand(len(s_loc), device=env.device) * 0.16 - 0.08
          )
          flip = (torch.rand(len(s_loc), device=env.device) < 0.5).float() * math.pi
          pose_samples[s_loc, 5] = flip + (
            torch.rand(len(s_loc), device=env.device) * 0.70 - 0.35
          )
      normals = term.surface_normal_at(positions[:, :2], env_ids)
      nz = torch.clamp(normals[:, 2], min=0.75)
      h0 = root_states[:, 2] + pose_samples[:, 2]
      z_surf = term.surface_height_at(positions[:, :2], env_ids)
      positions[:, 2] = z_surf + h0 / nz
      slope_quat = _quat_from_z_to_normal(normals)

  orientations_delta = quat_from_euler_xyz(
    pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]
  )
  orientations = quat_mul(root_states[:, 3:7], orientations_delta)
  if slope_quat is not None:
    orientations = quat_mul(slope_quat, orientations)

  asset.write_root_link_pose_to_sim(
    torch.cat([positions, orientations], dim=-1), env_ids=env_ids
  )
  if velocity_range:
    vel_range_list = [
      velocity_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    v_ranges = torch.tensor(vel_range_list, device=env.device, dtype=torch.float32)
    vel_samples = sample_uniform(
      v_ranges[:, 0], v_ranges[:, 1], (len(env_ids), 6), device=env.device
    )
    asset.write_root_link_velocity_to_sim(
      root_states[:, 7:13] + vel_samples, env_ids=env_ids
    )


def reset_joints_on_terrain(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  position_range: tuple[float, float] = (-0.1, 0.1),
  velocity_range: tuple[float, float] = (0.0, 0.0),
  command_name: str = "contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset robot joints with automatic slope-gravity compensation on the thigh
  and hip joints so that when the torso is tilted parallel to a 20-deg slope by
  ``reset_root_state_on_terrain``, all 4 legs hang vertically under the hips
  (``foot_xy == hip_xy``) with the CoM balanced directly over the feet at t=0!
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  if len(env_ids) == 0:
    return

  asset: Entity = env.scene[asset_cfg.name]
  default_jpos = asset.data.default_joint_pos[env_ids].clone()
  default_jvel = asset.data.default_joint_vel[env_ids].clone()

  jpos = default_jpos + sample_uniform(
    position_range[0], position_range[1], default_jpos.shape, device=env.device
  )
  jvel = default_jvel + sample_uniform(
    velocity_range[0], velocity_range[1], default_jvel.shape, device=env.device
  )

  # Compensate thigh pitch and hip roll by the local slope normal in body frame
  # so the legs point along world vertical at t=0 (keeping CoM centered over feet).
  if hasattr(env, "command_manager") and command_name in getattr(env.command_manager, "active_terms", ()):
    term = env.command_manager.get_term(command_name)
    if isinstance(term, ContactGoalCommand):
      normals = term.env_normals[env_ids]  # [n, 3]
      q_root = asset.data.data.qpos[env_ids[:, None], asset.data.indexing.free_joint_q_adr]
      yaw = yaw_from_quat_wxyz(q_root[:, 3:7])
      c, s = torch.cos(yaw), torch.sin(yaw)
      nx_b = c * normals[:, 0] + s * normals[:, 1]
      ny_b = -s * normals[:, 0] + c * normals[:, 1]
      thigh_ids = getattr(asset, "_cached_thigh_ids", None)
      hip_ids = getattr(asset, "_cached_hip_ids", None)
      if thigh_ids is None or hip_ids is None:
        thigh_ids, _ = asset.find_joints([".*_thigh_joint"])
        hip_ids, _ = asset.find_joints([".*_hip_joint"])
        asset._cached_thigh_ids = thigh_ids  # type: ignore[attr-defined]
        asset._cached_hip_ids = hip_ids  # type: ignore[attr-defined]
      if thigh_ids:
        jpos[:, thigh_ids] += (-0.85 * nx_b).unsqueeze(-1)
      if hip_ids:
        jpos[:, hip_ids] += (0.50 * ny_b).unsqueeze(-1)

  limits = asset.data.soft_joint_pos_limits[env_ids]
  jpos = torch.clamp(jpos, limits[:, :, 0], limits[:, :, 1])
  asset.write_joint_state_to_sim(jpos, jvel, env_ids=env_ids)


@requires_model_fields("geom_solref", "geom_solimp")
def randomize_ground_compliance(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  soft_prob: float = 0.5,
  hard_timeconst_range: tuple[float, float] = (0.018, 0.025),
  soft_timeconst_range: tuple[float, float] = (0.045, 0.080),
  hard_dampratio_range: tuple[float, float] = (0.90, 1.10),
  soft_dampratio_range: tuple[float, float] = (0.65, 1.30),
  hard_dmin_range: tuple[float, float] = (0.85, 0.95),
  soft_dmin_range: tuple[float, float] = (0.15, 0.45),
  soft_width_range: tuple[float, float] = (0.035, 0.055),
  scale_by_terrain_level: bool = True,
  min_level_scale: float = 0.35,
  undulating_soft_prob: float | None = None,
  undulating_min_level_scale: float | None = None,
  independent_foot_soft_prob: float = 0.0,
  command_name: str = "contact",
) -> None:
  """Randomize MuJoCo foot-ground contact impedance (``geom_solref`` and
  ``geom_solimp``) strictly on the spherical foot geoms (``.*_foot_collision``,
  which have ``condim = 3`` and ``priority = 1``).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  if len(env_ids) == 0:
    return

  asset: Entity = env.scene[asset_cfg.name]
  geom_ids = asset_cfg.geom_ids
  if isinstance(geom_ids, slice):
    geom_indices = asset.indexing.geom_ids
  else:
    geom_indices = asset.indexing.geom_ids[
      torch.tensor(geom_ids, device=env.device, dtype=torch.long)
    ]

  n = len(env_ids)
  dev = env.device

  # Check whether any of these envs sit on undulating sinusoidal patches (ptype == 1)
  # so we can boost soft-ground sampling & minimum compliance depth on waves.
  term: ContactGoalCommand | None = None
  is_undul = torch.zeros(n, device=dev, dtype=torch.bool)
  if hasattr(env, "command_manager") and command_name in getattr(
    env.command_manager, "active_terms", ()
  ):
    cand = env.command_manager.get_term(command_name)
    if isinstance(cand, ContactGoalCommand):
      term = cand
      if hasattr(term, "env_patch_type"):
        is_undul = term.env_patch_type[env_ids.to(dtype=torch.long)] == 1

  if undulating_soft_prob is not None:
    eff_soft_prob = torch.where(
      is_undul,
      torch.full((n,), float(undulating_soft_prob), device=dev),
      torch.full((n,), float(soft_prob), device=dev),
    )
    is_soft = torch.rand(n, device=dev) < eff_soft_prob
  else:
    is_soft = torch.rand(n, device=dev) < soft_prob

  def _u(lo_hi: tuple[float, float]) -> torch.Tensor:
    lo, hi = lo_hi
    return torch.rand(n, device=dev) * (hi - lo) + lo

  tc_hard = _u(hard_timeconst_range)
  tc_soft = _u(soft_timeconst_range)
  dr_hard = _u(hard_dampratio_range)
  dr_soft = _u(soft_dampratio_range)
  dm_hard = _u(hard_dmin_range)
  dm_soft = _u(soft_dmin_range)
  w_hard = torch.full((n,), 0.023, device=dev)
  w_soft = _u(soft_width_range)

  terrain = getattr(env.scene, "terrain", None)
  if (
    scale_by_terrain_level
    and terrain is not None
    and hasattr(terrain, "terrain_levels")
    and getattr(terrain, "max_terrain_level", None)
  ):
    denom = float(max(terrain.max_terrain_level - 1, 1))
    lvl_frac = torch.clamp(terrain.terrain_levels[env_ids].float() / denom, 0.0, 1.0)
    if undulating_min_level_scale is not None:
      min_s = torch.where(
        is_undul,
        torch.full((n,), float(undulating_min_level_scale), device=dev),
        torch.full((n,), float(min_level_scale), device=dev),
      )
    else:
      min_s = min_level_scale
    alpha = min_s + (1.0 - min_s) * lvl_frac
    tc_soft = tc_hard + alpha * (tc_soft - tc_hard)
    dm_soft = dm_hard - alpha * (dm_hard - dm_soft)
    w_soft = w_hard + alpha * (w_soft - w_hard)

  tc = torch.where(is_soft, tc_soft, tc_hard)
  dratio = torch.where(is_soft, dr_soft, dr_hard)
  dmin = torch.where(is_soft, dm_soft, dm_hard)
  width = torch.where(is_soft, w_soft, w_hard)

  n_geoms = len(geom_indices)
  tc_4 = tc.unsqueeze(-1).expand(-1, n_geoms).clone()
  dr_4 = dratio.unsqueeze(-1).expand(-1, n_geoms).clone()
  dm_4 = dmin.unsqueeze(-1).expand(-1, n_geoms).clone()
  w_4 = width.unsqueeze(-1).expand(-1, n_geoms).clone()

  # Sample independent non-trivial per-foot compliance masks on a fraction of
  # planar columns (ptype == 0) so the 8D estimator sees all 14 asymmetric soft/hard
  # foot patterns (1-soft, L/R, F/H, diagonal, 3-soft) on flat & 20-deg slopes
  # without diluting uniform Undulating 20-deg Soft (ptype == 1) exposure.
  if independent_foot_soft_prob > 0.0 and n_geoms == 4:
    ids_long = env_ids.to(dtype=torch.long)
    is_indep = torch.rand(n, device=dev) < float(independent_foot_soft_prob)
    if term is not None and hasattr(term, "env_patch_type"):
      is_indep = is_indep & (term.env_patch_type[ids_long] == 0)
    if torch.any(is_indep):
      ind_ids = torch.nonzero(is_indep, as_tuple=False).squeeze(-1)
      codes = torch.randint(1, 15, (len(ind_ids), 1), device=dev)
      bits = torch.tensor([[1, 2, 4, 8]], device=dev)
      f_soft = (codes & bits) > 0  # [m, 4]: at least 1 soft and 1 hard foot
      tc_4[ind_ids] = torch.where(f_soft, tc_soft[ind_ids, None], tc_hard[ind_ids, None])
      dr_4[ind_ids] = torch.where(f_soft, dr_soft[ind_ids, None], dr_hard[ind_ids, None])
      dm_4[ind_ids] = torch.where(f_soft, dm_soft[ind_ids, None], dm_hard[ind_ids, None])
      w_4[ind_ids] = torch.where(f_soft, w_soft[ind_ids, None], w_hard[ind_ids, None])

  env_grid, geom_grid = torch.meshgrid(env_ids, geom_indices, indexing="ij")
  env.sim.model.geom_solref[env_grid, geom_grid, 0] = tc_4
  env.sim.model.geom_solref[env_grid, geom_grid, 1] = dr_4
  env.sim.model.geom_solimp[env_grid, geom_grid, 0] = dm_4
  env.sim.model.geom_solimp[env_grid, geom_grid, 1] = 0.95
  env.sim.model.geom_solimp[env_grid, geom_grid, 2] = w_4

  if term is not None:
    term.ground_compliance[env_ids, 0] = tc_4.mean(dim=1)
    term.ground_compliance[env_ids, 1] = dm_4.mean(dim=1)
    if hasattr(term, "ground_dampratio"):
      term.ground_dampratio[env_ids] = dr_4.mean(dim=1)
    if hasattr(term, "foot_compliance"):
      if n_geoms == 4:
        term.foot_compliance[env_ids] = torch.stack([tc_4, dr_4, dm_4, w_4], dim=-1)
      else:
        fc = torch.stack(
          [tc_4.mean(dim=1), dr_4.mean(dim=1), dm_4.mean(dim=1), w_4.mean(dim=1)],
          dim=-1,
        ).unsqueeze(1).expand(-1, 4, -1)
        term.foot_compliance[env_ids] = fc


@requires_model_fields("geom_solref", "geom_solimp")
def update_spatial_foot_compliance(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  hard_tc: float = 0.020,
  hard_dr: float = 1.00,
  hard_dmin: float = 0.90,
  hard_width: float = 0.023,
  soft_tc: float = 0.072,
  soft_dr: float = 0.85,
  soft_dmin: float = 0.22,
  soft_width: float = 0.048,
  blend_half_width: float = 0.030,
  buried_thresh_m: float = 0.012,
  buried_full_m: float = 0.032,
  foot_radius_m: float = 0.022,
  command_name: str = "contact",
) -> None:
  """Phase 2 ``mode="step"`` event: dynamically updates each foot's MuJoCo
  contact impedance (``geom_solref`` & ``geom_solimp``) in-place on GPU based on
  each individual foot's live world ``(x_i, y_i, z_i)`` position on spatially
  heterogeneous patches:

    * ``patch_type == 2`` (``Split-Stiffness``):
        ``y_local >= 0`` (left lane) -> Hard; ``y_local < 0`` (right lane) -> Soft.
    * ``patch_type == 3`` (``Step-Change Hard->Soft->Hard``):
        ``x1 <= x_local < x2`` -> Soft; outside -> Hard.
    * ``patch_type == 4`` (``Step-Change Soft->Hard->Soft``):
        ``x1 <= x_local < x2`` -> Hard; outside -> Soft.

  Uses a smooth ``±blend_half_width`` spatial transition AND an anti-detonation
  penetration guard so a deeply sunken foot sliding across a stiffness boundary
  never snaps abruptly to rigid ``solref`` while still underground.
  Environments on uniform patches (``patch_type in (0, 1)``) are untouched.
  CUDA-graph safe: modifies pre-expanded GPU buffers strictly in-place.
  """
  del env_ids
  if not hasattr(env, "command_manager") or command_name not in getattr(
    env.command_manager, "active_terms", ()
  ):
    return
  term = env.command_manager.get_term(command_name)
  if not isinstance(term, ContactGoalCommand):
    return

  ptype = term.env_patch_type  # [N]
  spatial_mask = ptype >= 2
  if not torch.any(spatial_mask):
    return

  dev = env.device
  s_ids_long = torch.nonzero(spatial_mask, as_tuple=False).squeeze(-1)  # [M]
  s_ids_int = s_ids_long.to(dtype=torch.int)

  asset: Entity = env.scene[asset_cfg.name]
  geom_ids = asset_cfg.geom_ids
  if isinstance(geom_ids, slice):
    geom_indices = asset.indexing.geom_ids
  else:
    geom_indices = asset.indexing.geom_ids[
      torch.tensor(geom_ids, device=dev, dtype=torch.long)
    ]

  foot_pos = term.foot_pos_w()[s_ids_long]  # [M, 4, 3]
  orig_xy = term.env_origins[s_ids_long, :2].unsqueeze(1)  # [M, 1, 2]
  rel_x = foot_pos[..., 0] - orig_xy[..., 0]  # [M, 4]
  rel_y = foot_pos[..., 1] - orig_xy[..., 1]  # [M, 4]

  pt_m = ptype[s_ids_long].unsqueeze(-1)  # [M, 1]
  x1 = term.env_stiff_bounds[s_ids_long, 0:1]  # [M, 1]
  x2 = term.env_stiff_bounds[s_ids_long, 1:2]  # [M, 1]
  dist_band = torch.minimum(rel_x - x1, x2 - rel_x)

  # Signed distance (>0 inside Soft region, <0 inside Hard region)
  signed_soft = torch.zeros_like(rel_x)
  signed_soft = torch.where(pt_m == 2, -rel_y, signed_soft)
  signed_soft = torch.where(pt_m == 3, dist_band, signed_soft)
  signed_soft = torch.where(pt_m == 4, -dist_band, signed_soft)

  bw = max(float(blend_half_width), 1e-4)
  w_soft = torch.clamp(0.5 + signed_soft / (2.0 * bw), 0.0, 1.0)

  # Guard against stiffness explosion if a sunken foot slides across a Soft->Hard boundary:
  # gate by previous per-foot compliance w_prev so an already-soft foot stays soft while
  # buried, whereas a rigid Hard foot never spontaneously softens on hard landings.
  # Freshly reset envs (episode_length_buf == 0) immediately use exact spatial w_soft.
  z_surf = term.surface_height_at(foot_pos[..., :2], s_ids_long)
  pen = (z_surf + float(foot_radius_m)) - foot_pos[..., 2]
  buried_span = max(float(buried_full_m) - float(buried_thresh_m), 1e-4)
  w_buried = torch.clamp((pen - float(buried_thresh_m)) / buried_span, 0.0, 1.0)
  tc_span = max(float(soft_tc) - float(hard_tc), 1e-4)
  w_prev = torch.clamp((term.foot_compliance[s_ids_long, :, 0] - hard_tc) / tc_span, 0.0, 1.0)
  ep_len_buf = getattr(env, "episode_length_buf", None)
  if ep_len_buf is not None:
    is_fresh_reset = (ep_len_buf[s_ids_long] == 0).unsqueeze(-1)
    w_prev = torch.where(is_fresh_reset, w_soft, w_prev)
  w_eff = torch.nan_to_num(
    torch.maximum(w_soft, torch.minimum(w_prev, w_buried)), nan=0.5, posinf=1.0, neginf=0.0
  )

  tc = hard_tc + w_eff * (soft_tc - hard_tc)
  dr = hard_dr + w_eff * (soft_dr - hard_dr)
  dmin = hard_dmin + w_eff * (soft_dmin - hard_dmin)
  width = hard_width + w_eff * (soft_width - hard_width)

  env_grid, geom_grid = torch.meshgrid(s_ids_int, geom_indices, indexing="ij")
  env.sim.model.geom_solref[env_grid, geom_grid, 0] = tc
  env.sim.model.geom_solref[env_grid, geom_grid, 1] = dr
  env.sim.model.geom_solimp[env_grid, geom_grid, 0] = dmin
  env.sim.model.geom_solimp[env_grid, geom_grid, 1] = 0.95
  env.sim.model.geom_solimp[env_grid, geom_grid, 2] = width

  term.foot_compliance[s_ids_long, :, 0] = tc
  term.foot_compliance[s_ids_long, :, 1] = dr
  term.foot_compliance[s_ids_long, :, 2] = dmin
  term.foot_compliance[s_ids_long, :, 3] = width
  term.ground_compliance[s_ids_long, 0] = tc.mean(dim=1)
  term.ground_compliance[s_ids_long, 1] = dmin.mean(dim=1)
  term.ground_dampratio[s_ids_long] = dr.mean(dim=1)


def check_foot_ordering(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  command_name: str,
  sensor_name: str,
  foot_order: Sequence[str],
) -> None:
  """Verify the command term and the contact sensor use ``foot_order``."""
  del env_ids  # Startup event.
  expected = tuple(foot_order)

  term = env.command_manager.get_term(command_name)
  if not isinstance(term, ContactGoalCommand):
    raise ValueError(
      f"Command term '{command_name}' is {type(term).__name__}, "
      f"expected ContactGoalCommand."
    )
  if tuple(term.cfg.foot_site_names) != expected:
    raise ValueError(
      f"Command term '{command_name}' foot sites {tuple(term.cfg.foot_site_names)} "
      f"!= expected foot order {expected}."
    )
  if len(term.foot_site_ids) != len(expected):
    raise ValueError(
      f"Command term '{command_name}' resolved {len(term.foot_site_ids)} foot "
      f"sites, expected {len(expected)}."
    )

  sensor = env.scene[sensor_name]
  if not isinstance(sensor, ContactSensor):
    raise ValueError(
      f"Sensor '{sensor_name}' is {type(sensor).__name__}, expected ContactSensor."
    )

  slots = getattr(sensor, "_slots", None)
  if not slots:
    return
  primaries = [s.primary_name for s in slots if s.field_name == "found"]
  if len(primaries) != len(expected):
    raise ValueError(
      f"Sensor '{sensor_name}' has {len(primaries)} 'found' columns "
      f"({primaries}), expected {len(expected)} for feet {expected}."
    )
  resolved = tuple(p.rsplit("/", 1)[-1].split("_", 1)[0] for p in primaries)
  if resolved != expected:
    raise ValueError(
      f"Sensor '{sensor_name}' contact columns resolve to feet {resolved} "
      f"(from {primaries}), but the rewards and goals assume {expected}. "
      f"Fix the sensor's geom pattern order or the MJCF declaration order."
    )

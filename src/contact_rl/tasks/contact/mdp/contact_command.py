"""Contact-goal command for the contact-explicit locomotion task.

Implements the contact goals of Omar & Khadiv, *Learning to Act Through Contact:
A Unified View of Multi-Task Robot Learning* (L4DC 2026, arXiv:2510.03599v2),
Section 3, for a quadruped end-effector set (the four feet), extended with:
  * Exact 3D surface elevation projection and GPU-cached terrain normal lookup,
  * Per-environment custom command duration override (``custom_switch_dt``) for
    single-pass parallel evaluation of Figure 6 (``S in [0.2, 0.9] s``) and
    Figure 7 (``15x15 (v_x, v_y)`` velocity grids), and
  * 3D soft-ground indentation crater + footprint trail visualization in
    ``_debug_vis_impl`` so foot sinkage into light-brown soft ground is
    unmistakably visible in rendered video clips.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactSensor

from contact_rl.tasks.contact.mdp.planning import (
  FOOT_ORDER,
  GAITS,
  GO2_HIP_X,
  NUM_FEET,
  NUM_SWITCHES,
  GaitPlanner,
  unit,
  yaw_from_quat_wxyz,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

__all__ = ["GAITS", "ContactGoalCommand", "ContactGoalCommandCfg"]


def _quat_rotate_z_np(q: np.ndarray) -> np.ndarray:
  """Rotate ``[0, 0, 1]`` by quaternion ``q = (w, x, y, z)``."""
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  nx = 2.0 * (x * z + w * y)
  ny = 2.0 * (y * z - w * x)
  nz = 1.0 - 2.0 * (x * x + y * y)
  return np.stack([nx, ny, nz], axis=-1)


class ContactGoalCommand(CommandTerm):
  """Generates per-foot contact goals (locations + indicators + duration)."""

  cfg: ContactGoalCommandCfg

  def __init__(self, cfg: ContactGoalCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    if self.robot.data.is_fixed_base:
      raise ValueError("ContactGoalCommand requires a floating-base robot.")
    if not 0.0 < cfg.delta < cfg.resampling_time_range[0]:
      raise ValueError(
        f"delta={cfg.delta} must lie in (0, min command duration "
        f"{cfg.resampling_time_range[0]})."
      )

    site_ids, site_names = self.robot.find_sites(
      list(cfg.foot_site_names), preserve_order=True
    )
    if tuple(site_names) != tuple(cfg.foot_site_names):
      raise ValueError(
        f"Resolved foot sites {tuple(site_names)} do not match the requested "
        f"order {tuple(cfg.foot_site_names)}."
      )
    self._foot_site_ids = site_ids

    self._sensor: ContactSensor | None = (
      env.scene[cfg.sensor_name] if cfg.sensor_name is not None else None
    )

    N, dev = self.num_envs, self.device
    self.planner = GaitPlanner(cfg, N, dev, hip_x=cfg.hip_x)

    # Optional per-environment command duration override [N] (used during
    # diagnostic evaluation to sweep S in [0.2, 0.9] s in parallel).
    self.custom_switch_dt: torch.Tensor | None = None

    # Persistent trail of sunken footprints on soft ground for 3D indentation vis.
    self._footprint_trail: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    self._vis_frame_counter: int = 0

    # Cache terrain box XY centers [G, 2] and upward unit normals [G, 3] on GPU
    # so curriculum level promotions/demotions refresh env_normals in <10 us.
    self._terrain_box_xy: torch.Tensor | None = None
    self._terrain_box_normals: torch.Tensor | None = None
    self._cache_terrain_boxes(env)

    # Per-environment terrain plane origin [N, 3] and unit surface normal [N, 3].
    self.env_origins = env.scene.env_origins.clone().to(dev)
    self.env_normals = torch.zeros(N, 3, device=dev)
    self.env_normals[:, 2] = 1.0
    self.refresh_env_origins(torch.arange(N, device=dev, dtype=torch.long))

    # Per-environment ground compliance state [N, 2]: (timeconst, dmin),
    # populated by randomize_ground_compliance (defaults to hard ground).
    self.ground_compliance = torch.tensor([[0.02, 0.90]], device=dev).expand(N, 2).clone()
    # Per-environment damping ratio solref[1] [N] and per-foot compliance
    # [N, 4, 4]: (timeconst, dampratio, dmin, width) for (FL, FR, RL, RR).
    self.ground_dampratio = torch.ones(N, device=dev)
    self.foot_compliance = (
      torch.tensor([0.02, 1.00, 0.90, 0.023], device=dev)
      .view(1, 1, 4)
      .expand(N, NUM_FEET, 4)
      .clone()
    )

    # Goal buffers (world frame).
    self._goal_pos_w = torch.zeros(N, NUM_FEET, NUM_SWITCHES, 3, device=dev)
    self._goal_pos_w[..., 2] = cfg.foot_target_height
    self._goal_contact = torch.zeros(N, NUM_FEET, NUM_SWITCHES, device=dev)
    self._phase_cache = None

    # Goal-discovery bookkeeping.
    self.just_discovered = torch.zeros(N, device=dev)
    self._discovered_this_switch = torch.zeros(N, device=dev, dtype=torch.bool)
    self.goals_discovered = torch.zeros(N, device=dev)
    self._dwell_time_left_max = (1.0 - cfg.goal_dwell_frac) * cfg.resampling_time_range[1]

    # Flat command vector: per foot [p1(3), p2(3)], then [I1, I2], then s.
    self._command = torch.zeros(N, NUM_FEET * 8 + 1, device=dev)

    # Episode-averaged metrics (paper Fig. 6 protocol + legacy tracking error).
    self._m_steps = torch.zeros(N, device=dev)
    self._m_track = torch.zeros(N, device=dev)
    self._m_hamming = torch.zeros(N, device=dev)
    self._m_loc_sum = torch.zeros(N, device=dev)
    self._m_loc_cnt = torch.zeros(N, device=dev)
    self._skip_metrics = torch.ones(N, device=dev, dtype=torch.bool)
    for key in ("tracking_error", "goals_discovered", "terrain_level"):
      self.metrics[key] = torch.zeros(N, device=dev)
    if self._sensor is not None:
      self.metrics["contact_plan_hamming"] = torch.zeros(N, device=dev)
      self.metrics["contact_location_error"] = torch.zeros(N, device=dev)

  # ------------------------------------------------------------ terrain math

  def _cache_terrain_boxes(self, env: ManagerBasedRlEnv) -> None:
    """Cache all terrain box XY centers and unit surface normals on GPU."""
    mj_model = env.sim.mj_model
    terrain_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    if terrain_body_id < 0:
      return
    geom_ids = [
      g for g in range(mj_model.ngeom)
      if mj_model.geom_bodyid[g] == terrain_body_id
      and mj_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    if not geom_ids:
      return
    g_pos = np.asarray([mj_model.geom_pos[g, :2] for g in geom_ids], dtype=np.float32)  # [G, 2]
    g_quat = np.asarray([mj_model.geom_quat[g] for g in geom_ids], dtype=np.float32)  # [G, 4]
    g_norm = _quat_rotate_z_np(g_quat).astype(np.float32)  # [G, 3]
    self._terrain_box_xy = torch.tensor(g_pos, dtype=torch.float32, device=self.device)
    self._terrain_box_normals = torch.tensor(g_norm, dtype=torch.float32, device=self.device)

  def refresh_env_origins(self, env_ids: torch.Tensor) -> None:
    """Refresh ``env_origins`` and ``env_normals`` on GPU when terrain patches change."""
    if len(env_ids) == 0:
      return
    ids_long = env_ids.to(device=self.device, dtype=torch.long)
    self.env_origins[ids_long] = self._env.scene.env_origins[ids_long]
    if self._terrain_box_xy is not None and self._terrain_box_normals is not None:
      orig_xy = self.env_origins[ids_long, :2]  # [n, 2]
      dists = torch.cdist(orig_xy, self._terrain_box_xy)  # [n, G]
      nearest = torch.argmin(dists, dim=1)  # [n]
      self.env_normals[ids_long] = self._terrain_box_normals[nearest]

  def surface_height_at(
    self, xy_w: torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Exact terrain surface height ``z_surface(x, y)`` for points ``xy_w``.

    ``xy_w`` can have shape ``[n, 2]`` or ``[n, ..., 2]``.
    """
    if env_ids is None:
      orig = self.env_origins
      norm = self.env_normals
    else:
      ids_long = env_ids.to(device=self.device, dtype=torch.long)
      orig = self.env_origins[ids_long]
      norm = self.env_normals[ids_long]
    extra = xy_w.dim() - 2
    shape = (xy_w.shape[0],) + (1,) * extra
    ox = orig[:, 0].view(shape)
    oy = orig[:, 1].view(shape)
    oz = orig[:, 2].view(shape)
    nx = norm[:, 0].view(shape)
    ny = norm[:, 1].view(shape)
    nz = torch.clamp(norm[:, 2].view(shape), min=0.5)
    dx = xy_w[..., 0] - ox
    dy = xy_w[..., 1] - oy
    return oz - (nx * dx + ny * dy) / nz

  def effective_support_normal_w(
    self, env_ids: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Return effective unit terrain normal ``[n, 3]`` under the robot."""
    if env_ids is None:
      return self.env_normals
    ids_long = env_ids.to(device=self.device, dtype=torch.long)
    return self.env_normals[ids_long]

  def stance_adjusted_foot_dist(self, foot_w: torch.Tensor) -> torch.Tensor:
    """3D distance ``[N, 4]`` from ``foot_w [N, 4, 3]`` to current goal ``p1``,
    forgiving natural downward compression (up to ``soft_sink <= 2.8 cm``) when
    a foot is on soft compliant ground so the policy is never penalized for
    pressing its stance foot firmly into a soft slope, while keeping ``goal_pos_w``
    and the Actor's observations 100% unchanged!
    """
    goal = self._goal_pos_w[:, :, 0, :]  # [N, 4, 3]
    diff = goal - foot_w  # [N, 4, 3]
    soft_sink = torch.clamp(
      (self.ground_compliance[:, 0] - 0.025) * 0.55, min=0.0, max=0.028
    ).unsqueeze(-1)  # [N, 1]
    dz = torch.where(
      diff[..., 2] > 0.0,
      torch.clamp(diff[..., 2] - soft_sink, min=0.0),
      diff[..., 2],
    )
    return torch.sqrt(
      torch.square(diff[..., 0]) + torch.square(diff[..., 1]) + torch.square(dz) + 1e-12
    )

  # ------------------------------------------------------------ helpers

  def _root_pose_from_qpos(self, env_ids: torch.Tensor):
    """Root xy + yaw read from ``qpos`` (valid right after a state write)."""
    data = self.robot.data
    q = data.data.qpos[env_ids[:, None], data.indexing.free_joint_q_adr]  # [n, 7]
    return q[:, 0:2], yaw_from_quat_wxyz(q[:, 3:7])

  def _init_command_from_qpos(self, env_ids: torch.Tensor) -> None:
    """Populate ``_command[env_ids]`` directly from ``qpos`` on reset so
    ``contact_goal`` is never all-zeros before the first ``step()`` call."""
    data = self.robot.data
    q = data.data.qpos[env_ids[:, None], data.indexing.free_joint_q_adr]  # [n, 7]
    base_pos = q[:, 0:3]
    yaw = yaw_from_quat_wxyz(q[:, 3:7])
    pos_w = self._goal_pos_w[env_ids]  # [n, 4, 2, 3]
    n = len(env_ids)
    shape = (n, 1, 1)
    rel = pos_w - base_pos.view(n, 1, 1, 3)
    z_goal_surf = self.surface_height_at(pos_w[..., :2], env_ids)
    z_base_surf = self.surface_height_at(base_pos[:, :2], env_ids).view(shape)
    rel_z = rel[..., 2] - (z_goal_surf - z_base_surf)
    c, s = torch.cos(yaw).view(shape), torch.sin(yaw).view(shape)
    rx, ry = rel[..., 0], rel[..., 1]
    goal_b = torch.stack([c * rx + s * ry, -s * rx + c * ry, rel_z], dim=-1)
    n_pos = NUM_FEET * NUM_SWITCHES * 3
    n_con = NUM_FEET * NUM_SWITCHES
    self._command[env_ids, :n_pos] = goal_b.reshape(n, n_pos)
    self._command[env_ids, n_pos : n_pos + n_con] = self._goal_contact[env_ids].reshape(n, n_con)
    self._command[env_ids, -1] = torch.clamp(self.time_left[env_ids], min=0.0)

  def _sync_goals(self, env_ids: torch.Tensor) -> None:
    pl = self.planner
    self._goal_pos_w[env_ids, :, 0, :2] = pl.foot_xy[env_ids]
    self._goal_pos_w[env_ids, :, 1, :2] = pl.next_xy[env_ids]
    z0 = self.surface_height_at(pl.foot_xy[env_ids], env_ids)
    z1 = self.surface_height_at(pl.next_xy[env_ids], env_ids)
    self._goal_pos_w[env_ids, :, 0, 2] = z0 + self.cfg.foot_target_height
    self._goal_pos_w[env_ids, :, 1, 2] = z1 + self.cfg.foot_target_height
    self._goal_contact[env_ids, :, 0] = pl.cur_contact[env_ids]
    self._goal_contact[env_ids, :, 1] = pl.next_contact[env_ids]
    self._discovered_this_switch[env_ids] = False

  def foot_pos_w(self) -> torch.Tensor:
    return self.robot.data.site_pos_w[:, self._foot_site_ids, :]  # [N, 4, 3]

  def actual_contact(self) -> torch.Tensor:
    if self._sensor is None or self._sensor.data.found is None:
      raise RuntimeError("ContactGoalCommand has no contact sensor configured.")
    return (self._sensor.data.found > 0).float()  # [N, 4]

  # -------------------------------------------------------- CommandTerm

  @property
  def command(self) -> torch.Tensor:
    return self._command

  @property
  def num_feet(self) -> int:
    return NUM_FEET

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Advance the contact plan by one switch (or re-anchor on reset)."""
    if len(env_ids) == 0:
      return
    if self.custom_switch_dt is not None:
      self.time_left[env_ids] = self.custom_switch_dt[env_ids]

    first = self.command_counter[env_ids] == 0  # (re)initialisation
    init_ids = env_ids[first]
    cont_ids = env_ids[~first]
    if len(init_ids) > 0:
      if self.cfg.resample_on_reset_prob > 0.0 and getattr(self._env, "common_step_counter", 0) > 0:
        reroll_mask = torch.rand(len(init_ids), device=self.device) < self.cfg.resample_on_reset_prob
        reroll_ids = init_ids[reroll_mask]
        if len(reroll_ids) > 0:
          diff_scale = None
          terrain = getattr(self._env.scene, "terrain", None)
          if terrain is not None and hasattr(terrain, "terrain_levels") and getattr(terrain, "max_terrain_level", None):
            denom = float(max(terrain.max_terrain_level - 1, 1))
            diff_scale = terrain.terrain_levels[reroll_ids].float() / denom
          self.planner.resample_commands(reroll_ids, difficulty_scale=diff_scale)

      base_xy, base_yaw = self._root_pose_from_qpos(init_ids)
      self.planner.reset(init_ids, base_xy, base_yaw)
      self.goals_discovered[init_ids] = 0.0
      self._m_steps[init_ids] = 0.0
      self._m_track[init_ids] = 0.0
      self._m_hamming[init_ids] = 0.0
      self._m_loc_sum[init_ids] = 0.0
      self._m_loc_cnt[init_ids] = 0.0
      self._skip_metrics[init_ids] = True
      if (init_ids == 0).any():
        self._footprint_trail.clear()
    if len(cont_ids) > 0:
      prev_contact = self.planner.cur_contact[cont_ids].clone()
      self.planner.advance(cont_ids)
      if self.cfg.max_ref_drift is not None and self.cfg.max_ref_drift > 0.0:
        base_xy = self.robot.data.root_link_pos_w[cont_ids, :2]
        travel_dir = unit(self.planner.ref_yaw[cont_ids] + self.planner.heading_off[cont_ids])
        rel = self.planner.ref_xy[cont_ids] - base_xy
        along = torch.sum(rel * travel_dir, dim=-1, keepdim=True)
        excess_along = torch.clamp(along - self.cfg.max_ref_drift, min=0.0)
        self.planner.ref_xy[cont_ids] = self.planner.ref_xy[cont_ids] - excess_along * travel_dir
        cur = self.planner.cur_contact[cont_ids]
        lifted = (prev_contact > 0.5) & (cur < 0.5)
        self.planner._refresh_goals(cont_ids, lifted=lifted)
    self._sync_goals(env_ids)
    if len(init_ids) > 0:
      self._init_command_from_qpos(init_ids)

  def _update_command(self) -> None:
    """Per-step update: build the observation vector and detect goal completion."""
    N = self.num_envs
    goal_b = self._world_to_base(self._goal_pos_w)  # [N, 4, 2, 3]
    n_pos = NUM_FEET * NUM_SWITCHES * 3
    n_con = NUM_FEET * NUM_SWITCHES
    self._command[:, :n_pos] = goal_b.reshape(N, n_pos)
    self._command[:, n_pos : n_pos + n_con] = self._goal_contact.reshape(N, n_con)
    self._command[:, -1] = torch.clamp(self.time_left, min=0.0)

    base_xy = self.robot.data.root_link_pos_w[:, :2]
    centroid = self._goal_pos_w[:, :, 0, :2].mean(dim=1)
    dist_base = torch.norm(base_xy - centroid, dim=-1)

    foot_xy = self.foot_pos_w()[:, :, :2]
    foot_err_xy = torch.norm(self._goal_pos_w[:, :, 0, :2] - foot_xy, dim=-1)
    stance_mask = (self._goal_contact[:, :, 0] > 0.5).float()
    stance_cnt = torch.clamp(stance_mask.sum(dim=1), min=1.0)
    stance_foot_err = (foot_err_xy * stance_mask).sum(dim=1) / stance_cnt

    reached = (
      (dist_base < self.cfg.goal_proximity_threshold)
      & (stance_foot_err < self.cfg.goal_proximity_threshold)
      & (~self._discovered_this_switch)
      & (self.time_left < self._dwell_time_left_max)
    )
    self.just_discovered.copy_(reached)
    self._discovered_this_switch |= reached
    self.goals_discovered += reached.float()
    if self.cfg.discovery_advances_goals:  # Legacy behaviour (ablation only).
      self.time_left.masked_fill_(reached, 0.0)

  def _update_metrics(self) -> None:
    # Runs at the start of compute(), i.e. on the goals the policy just acted on.
    valid = (~self._skip_metrics).float()
    self._skip_metrics.fill_(False)
    foot = self.foot_pos_w()
    dist = self.stance_adjusted_foot_dist(foot)  # [N, 4]
    self._m_steps += valid
    self._m_track += valid * dist.mean(dim=1)
    denom = torch.clamp(self._m_steps, min=1.0)
    self.metrics["tracking_error"] = self.metrics["tracking_error"] * 0.0 + self._m_track / denom
    self.metrics["goals_discovered"] = self.goals_discovered
    terrain = getattr(self._env.scene, "terrain", None)
    if terrain is not None and hasattr(terrain, "terrain_levels"):
      self.metrics["terrain_level"] = terrain.terrain_levels.float()
    if self._sensor is not None:
      i_con = self._goal_contact[:, :, 0]
      i_act = self.actual_contact()
      self._m_hamming += valid * (torch.abs(i_con - i_act)).sum(dim=1)
      in_contact = (i_con > 0.5) & (i_act > 0.5)
      self._m_loc_sum += valid * (dist * in_contact).sum(dim=1)
      self._m_loc_cnt += valid * in_contact.float().sum(dim=1)
      self.metrics["contact_plan_hamming"] = self._m_hamming / denom
      self.metrics["contact_location_error"] = self._m_loc_sum / torch.clamp(
        self._m_loc_cnt, min=1.0
      )

  # ---------------------------------------------------------- debug vis

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    self._vis_frame_counter += 1
    goal = self._goal_pos_w
    con = self._goal_contact
    feet = self.robot.data.site_pos_w
    radius = 0.028

    for i in visualizer.get_env_indices(self.num_envs):
      tc_i = float(self.ground_compliance[i, 0].item())
      dmin_i = float(self.ground_compliance[i, 1].item())
      is_soft_i = (tc_i > 0.030) or (dmin_i < 0.70)
      n_w = self.env_normals[i].detach().cpu().numpy().astype(np.float64)

      for f in range(NUM_FEET):
        stance = bool(con[i, f, 0] > 0.5)
        c1 = (0.1, 0.9, 0.2, 0.80) if stance else (0.95, 0.25, 0.2, 0.80)
        visualizer.add_sphere(goal[i, f, 0], radius, c1, label=f"{FOOT_ORDER[f]}_p1")
        stance_next = bool(con[i, f, 1] > 0.5)
        c2 = (0.1, 0.9, 0.2, 0.28) if stance_next else (0.95, 0.25, 0.2, 0.28)
        visualizer.add_sphere(goal[i, f, 1], 0.6 * radius, c2, label=f"{FOOT_ORDER[f]}_p2")

        f_pos = feet[i, self._foot_site_ids[f]].detach().cpu().numpy().astype(np.float64)
        if not stance:
          visualizer.add_arrow(
            f_pos,
            goal[i, f, 0],
            (1.0, 0.6, 0.0, 0.85),
            width=0.007,
            label=f"{FOOT_ORDER[f]}_reach",
          )

        # Render 3D soft-ground indentation craters (تورفتگی سه‌بعدی زمین نرم زیر پا)
        if is_soft_i:
          idx_t = torch.tensor([i], device=self.device, dtype=torch.long)
          xy_t = torch.tensor([[f_pos[0], f_pos[1]]], device=self.device, dtype=torch.float32)
          z_surf = float(self.surface_height_at(xy_t, idx_t).item())
          in_contact = (
            bool(self._sensor.data.found[i, f].item() > 0)
            if (self._sensor is not None and self._sensor.data.found is not None)
            else (f_pos[2] - z_surf < 0.026)
          )
          # Physical penetration below surface + viscoelastic compliance depression
          raw_pen = max(0.0, (z_surf + 0.022) - f_pos[2])
          soft_factor = max(0.0, min(1.0, (0.90 - dmin_i) / 0.72))
          sink_depth = max(raw_pen, (0.028 * soft_factor) if in_contact else 0.0)

          if in_contact and sink_depth > 0.003:
            p_surf = np.array([f_pos[0], f_pos[1], z_surf], dtype=np.float64)
            # 1. Outer stretched depression rim on the light-brown surface
            visualizer.add_cylinder(
              p_surf - 0.001 * n_w,
              p_surf + 0.0025 * n_w,
              radius=0.056 + 0.6 * sink_depth,
              color=(0.56, 0.39, 0.22, 0.85),
              label=f"{FOOT_ORDER[f]}_rim",
            )
            # 2. Middle slope of the indentation crater
            visualizer.add_cylinder(
              p_surf - 0.5 * sink_depth * n_w,
              p_surf + 0.004 * n_w,
              radius=0.041 + 0.4 * sink_depth,
              color=(0.35, 0.22, 0.10, 0.94),
              label=f"{FOOT_ORDER[f]}_mid_crater",
            )
            # 3. Deep dark shadow cavity right under the sunken foot
            visualizer.add_cylinder(
              p_surf - sink_depth * n_w,
              p_surf + 0.0055 * n_w,
              radius=0.028 + 0.2 * sink_depth,
              color=(0.14, 0.08, 0.03, 0.98),
              label=f"{FOOT_ORDER[f]}_deep_crater",
            )
            # Save in footprint trail if far enough from existing trail prints
            if i == 0:
              keep = True
              for old_p, _, _, _ in self._footprint_trail:
                if np.linalg.norm(p_surf[:2] - old_p[:2]) < 0.055:
                  keep = False
                  break
              if keep:
                self._footprint_trail.append((p_surf.copy(), n_w.copy(), sink_depth, self._vis_frame_counter))
                if len(self._footprint_trail) > 16:
                  self._footprint_trail.pop(0)

      # Draw persistent sunken footprints left behind on the light-brown soft ground
      if i == 0 and is_soft_i and self._footprint_trail:
        active_trail = []
        for p_tr, n_tr, d_tr, f_step in self._footprint_trail:
          age = self._vis_frame_counter - f_step
          if age < 90:
            decay = max(0.25, 1.0 - age / 95.0)
            visualizer.add_cylinder(
              p_tr - 0.001 * n_tr,
              p_tr + 0.002 * n_tr,
              radius=0.044 * decay,
              color=(0.45, 0.30, 0.16, 0.70 * decay),
            )
            visualizer.add_cylinder(
              p_tr - (d_tr * decay) * n_tr,
              p_tr + 0.0035 * n_tr,
              radius=0.027 * decay,
              color=(0.18, 0.10, 0.04, 0.90 * decay),
            )
            active_trail.append((p_tr, n_tr, d_tr, f_step))
        self._footprint_trail = active_trail

  # -------------------------------------------------------------- utils

  def _world_to_base(self, pos_w: torch.Tensor) -> torch.Tensor:
    """Yaw-only world->base transform of positions ``[N, ..., 3]``, with Z
    measured relative to the local terrain slope so that uphill/downhill goals
    stay invariant in the actor's observation space."""
    base_pos = self.robot.data.root_link_pos_w  # [N, 3]
    yaw = self.robot.data.heading_w  # [N]
    extra = pos_w.dim() - 2
    shape = (self.num_envs,) + (1,) * extra
    rel = pos_w - base_pos.view(shape + (3,))
    z_goal_surf = self.surface_height_at(pos_w[..., :2])
    z_base_surf = self.surface_height_at(base_pos[:, :2]).view(shape)
    rel_z = rel[..., 2] - (z_goal_surf - z_base_surf)
    c, s = torch.cos(yaw).view(shape), torch.sin(yaw).view(shape)
    rx, ry = rel[..., 0], rel[..., 1]
    return torch.stack([c * rx + s * ry, -s * rx + c * ry, rel_z], dim=-1)

  # ------------------------------------------------------ goal accessors

  @property
  def goal_pos_w(self) -> torch.Tensor:
    return self._goal_pos_w

  @property
  def current_contact_goal(self) -> torch.Tensor:
    return self._goal_contact[:, :, 0]

  @property
  def next_contact_goal(self) -> torch.Tensor:
    return self._goal_contact[:, :, 1]

  @property
  def time_remaining(self) -> torch.Tensor:
    return self.time_left

  @property
  def foot_site_ids(self):
    return self._foot_site_ids


@dataclass(kw_only=True)
class ContactGoalCommandCfg(CommandTermCfg):
  """Configuration for :class:`ContactGoalCommand`."""

  entity_name: str = "robot"
  foot_site_names: tuple[str, ...] = FOOT_ORDER
  sensor_name: str | None = None
  hip_x: tuple[float, ...] = GO2_HIP_X

  resampling_time_range: tuple[float, float] = (0.34, 0.36)

  stride_length_range: tuple[float, float] = (0.0, 0.3)
  stance_width_range: tuple[float, float] = (0.1, 0.3)
  leg_offset_range: tuple[float, float] = (-0.15, 0.15)
  heading_range: tuple[float, float] = (-3.141592653589793, 3.141592653589793)
  yaw_rate_range: tuple[float, float] = (-3.141592653589793, 3.141592653589793)
  rel_yaw_rate_envs: float = 0.5
  resample_on_reset_prob: float = 0.0

  gaits: tuple[str, ...] | None = None

  delta: float = 0.18
  foot_target_height: float = 0.02
  goal_proximity_threshold: float = 0.10
  max_ref_drift: float | None = 0.35

  goal_dwell_frac: float = 0.5
  discovery_advances_goals: bool = False
  debug_vis: bool = True

  def build(self, env: ManagerBasedRlEnv) -> ContactGoalCommand:
    return ContactGoalCommand(self, env)

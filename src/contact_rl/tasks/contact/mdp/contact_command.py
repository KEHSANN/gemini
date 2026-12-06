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
import re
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
    # Active per-environment switch duration [N] (kept synchronized with
    # GaitPlanner.env_switch_dt on every resample so variable S in [0.25, 0.55]
    # is consistent across footholds, velocity tracking, yaw interpolation, and
    # cycloidal swing trajectories).
    self.current_switch_dt = torch.full((N,), float(self.planner.switch_dt), device=dev)
    self.planner.env_switch_dt = self.current_switch_dt

    # Robot total weight (N) for physics-based dynamic sinkage fallback.
    try:
      root_bid = int(self.robot.indexing.root_body_id)
      self._robot_weight_n = max(float(env.sim.mj_model.body_subtreemass[root_bid]) * 9.81, 1.0)
    except Exception:
      self._robot_weight_n = 149.17

    # Persistent trail of sunken footprints on soft ground for 3D indentation vis.
    self._footprint_trail: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    self._vis_frame_counter: int = 0

    # Cache terrain patch geometry (planar boxes, sinusoidal heightfields,
    # split-stiffness lanes, and step-change corridors) on GPU so per-foot
    # surface_height_at / surface_normal_at and curriculum switches run in <15 us.
    # Patch types: 0=planar, 1=undulating, 2=split_stiff, 3=step_hsh, 4=step_shs.
    self._terrain_patch_xy: torch.Tensor | None = None
    self._terrain_patch_normals: torch.Tensor | None = None
    self._terrain_patch_types: torch.Tensor | None = None
    self._terrain_patch_wave: torch.Tensor | None = None  # [P, 3]: (A, k, az_rad)
    self._terrain_patch_bounds: torch.Tensor | None = None  # [P, 2]: (x1, x2)
    self._cache_terrain_patches(env)

    # Per-environment terrain patch origin [N, 3], plane normal [N, 3], and
    # Phase 2 heterogeneous patch descriptors.
    self.env_origins = env.scene.env_origins.clone().to(dev)
    self.env_normals = torch.zeros(N, 3, device=dev)
    self.env_normals[:, 2] = 1.0
    self.env_patch_type = torch.zeros(N, dtype=torch.long, device=dev)
    self.env_wave_params = torch.zeros(N, 3, device=dev)
    self.env_stiff_bounds = torch.tensor([[0.60, 2.10]], device=dev).expand(N, 2).clone()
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

  def _cache_terrain_patches(self, env: ManagerBasedRlEnv) -> None:
    """Cache per-patch surface descriptors (planar boxes, sinusoidal heightfields,
    split-stiffness lanes, and step-change stiffness corridors) on GPU."""
    mj_model = env.sim.mj_model
    terrain_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    if terrain_body_id < 0:
      return

    t_geoms: list[tuple[int, str, np.ndarray, np.ndarray]] = []
    for g in range(mj_model.ngeom):
      if mj_model.geom_bodyid[g] != terrain_body_id:
        continue
      gtype = mj_model.geom_type[g]
      if gtype not in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_HFIELD):
        continue
      # Skip visual-only color veneer overlays (contype=0, conaffinity=0).
      if int(mj_model.geom_contype[g]) == 0 and int(mj_model.geom_conaffinity[g]) == 0:
        continue
      gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
      # Recover hfield & material names too because mjlab's TerrainGenerator.compile()
      # overwrites every geom.name in body("terrain") to "terrain_i", leaving hfield &
      # material names intact.
      hname = ""
      if gtype == mujoco.mjtGeom.mjGEOM_HFIELD:
        hid = int(mj_model.geom_dataid[g])
        if hid >= 0:
          hname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_HFIELD, hid) or ""
      mname = ""
      mid = int(mj_model.geom_matid[g])
      if mid >= 0:
        mname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_MATERIAL, mid) or ""
      desc = f"{gname}|{hname}|{mname}"
      gpos = np.asarray(mj_model.geom_pos[g], dtype=np.float64)
      gquat = np.asarray(mj_model.geom_quat[g], dtype=np.float64)
      t_geoms.append((g, desc, gpos, gquat))
    if not t_geoms:
      return

    undul_re = re.compile(r"undul_a([-0-9.eE]+)_k([-0-9.eE]+)_az([-0-9.eE]+)_")
    step_re = re.compile(r"stepstiff_(hsh|shs)_x1_([-0-9.eE]+)_x2_([-0-9.eE]+)_")

    terrain = getattr(env.scene, "terrain", None)
    origins = getattr(terrain, "terrain_origins", None)
    tg_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)

    patch_xy: list[list[float]] = []
    patch_norm: list[list[float]] = []
    patch_type: list[int] = []
    patch_wave: list[list[float]] = []
    patch_bounds: list[list[float]] = []

    if origins is not None and tg_cfg is not None:
      orig_np = origins.detach().cpu().numpy().reshape(-1, 3)
      half_x = 0.5 * float(tg_cfg.size[0]) + 0.25
      half_y = 0.5 * float(tg_cfg.size[1]) + 0.25
      for ox, oy, _ in orig_np:
        in_patch = [
          item for item in t_geoms
          if abs(item[2][0] - ox) <= half_x and abs(item[2][1] - oy) <= half_y
        ]
        if not in_patch:
          # Fallback to nearest geom
          nearest = min(
            t_geoms, key=lambda it: (it[2][0] - ox) ** 2 + (it[2][1] - oy) ** 2
          )
          in_patch = [nearest]

        ptype = 0
        wave = [0.0, 0.0, 0.0]
        bounds = [0.60, 2.10]
        norm = [0.0, 0.0, 1.0]

        for _, gname, _, gquat in in_patch:
          m_u = undul_re.search(gname)
          if m_u:
            ptype = 1
            wave = [float(m_u.group(1)), float(m_u.group(2)), float(m_u.group(3))]
            norm = [0.0, 0.0, 1.0]
            break
          if "splitstiff_" in gname:
            ptype = 2
            norm = _quat_rotate_z_np(gquat).tolist()
            break
          m_s = step_re.search(gname)
          if m_s:
            ptype = 3 if m_s.group(1) == "hsh" else 4
            bounds = [float(m_s.group(2)), float(m_s.group(3))]
            norm = _quat_rotate_z_np(gquat).tolist()
            break
        else:
          norm = _quat_rotate_z_np(in_patch[0][3]).tolist()

        patch_xy.append([float(ox), float(oy)])
        patch_norm.append([float(norm[0]), float(norm[1]), float(norm[2])])
        patch_type.append(ptype)
        patch_wave.append(wave)
        patch_bounds.append(bounds)
    else:
      for _, gname, gpos, gquat in t_geoms:
        ptype = 0
        wave = [0.0, 0.0, 0.0]
        bounds = [0.60, 2.10]
        norm = _quat_rotate_z_np(gquat).tolist()
        m_u = undul_re.search(gname)
        if m_u:
          ptype = 1
          wave = [float(m_u.group(1)), float(m_u.group(2)), float(m_u.group(3))]
          norm = [0.0, 0.0, 1.0]
        elif "splitstiff_" in gname:
          ptype = 2
        else:
          m_s = step_re.search(gname)
          if m_s:
            ptype = 3 if m_s.group(1) == "hsh" else 4
            bounds = [float(m_s.group(2)), float(m_s.group(3))]
        patch_xy.append([float(gpos[0]), float(gpos[1])])
        patch_norm.append([float(norm[0]), float(norm[1]), float(norm[2])])
        patch_type.append(ptype)
        patch_wave.append(wave)
        patch_bounds.append(bounds)

    self._terrain_patch_xy = torch.tensor(patch_xy, dtype=torch.float32, device=self.device)
    self._terrain_patch_normals = torch.tensor(patch_norm, dtype=torch.float32, device=self.device)
    self._terrain_patch_types = torch.tensor(patch_type, dtype=torch.long, device=self.device)
    self._terrain_patch_wave = torch.tensor(patch_wave, dtype=torch.float32, device=self.device)
    self._terrain_patch_bounds = torch.tensor(patch_bounds, dtype=torch.float32, device=self.device)
    if any(p > 0 for p in patch_type):
      counts = {k: patch_type.count(k) for k in range(5) if patch_type.count(k) > 0}
      print(
        f"[ContactGoalCommand] Cached {len(patch_type)} terrain patches (types={counts}).",
        flush=True,
      )

  def refresh_env_origins(self, env_ids: torch.Tensor) -> None:
    """Refresh ``env_origins``, ``env_normals``, and Phase 2 patch descriptors on GPU."""
    if len(env_ids) == 0:
      return
    ids_long = env_ids.to(device=self.device, dtype=torch.long)
    self.env_origins[ids_long] = self._env.scene.env_origins[ids_long]
    if self._terrain_patch_xy is not None and self._terrain_patch_normals is not None:
      orig_xy = self.env_origins[ids_long, :2]  # [n, 2]
      dists = torch.cdist(orig_xy, self._terrain_patch_xy)  # [n, P]
      nearest = torch.argmin(dists, dim=1)  # [n]
      self.env_normals[ids_long] = self._terrain_patch_normals[nearest]
      assert self._terrain_patch_types is not None
      assert self._terrain_patch_wave is not None
      assert self._terrain_patch_bounds is not None
      self.env_patch_type[ids_long] = self._terrain_patch_types[nearest]
      self.env_wave_params[ids_long] = self._terrain_patch_wave[nearest]
      self.env_stiff_bounds[ids_long] = self._terrain_patch_bounds[nearest]

  def surface_height_at(
    self, xy_w: torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Exact local terrain surface height ``z_surface(x, y)`` evaluated independently
    at every point in ``xy_w`` (shape ``[n, 2]``, ``[n, 4, 2]``, or ``[n, 4, 2, 2]``).
    Supports both planar slopes and Phase 2 continuous sinusoidal undulating waves.
    """
    if env_ids is None:
      orig = self.env_origins
      norm = self.env_normals
      ptype = self.env_patch_type
      wave = self.env_wave_params
    else:
      ids_long = env_ids.to(device=self.device, dtype=torch.long)
      orig = self.env_origins[ids_long]
      norm = self.env_normals[ids_long]
      ptype = self.env_patch_type[ids_long]
      wave = self.env_wave_params[ids_long]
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
    z_plane = oz - (nx * dx + ny * dy) / nz

    is_undul = (ptype == 1).view(shape)
    if not torch.any(is_undul):
      return z_plane
    amp = wave[:, 0].view(shape)
    k = wave[:, 1].view(shape)
    az = wave[:, 2].view(shape)
    u = dx * torch.cos(az) + dy * torch.sin(az)
    z_wave = oz + amp * torch.sin(k * u)
    return torch.where(is_undul, z_wave, z_plane)

  def surface_normal_at(
    self, xy_w: torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Exact local unit terrain surface normal ``[n, ..., 3]`` evaluated independently
    under every point ``xy_w [n, ..., 2]`` (e.g. under each of the 4 feet!).
    """
    if env_ids is None:
      orig = self.env_origins
      norm = self.env_normals
      ptype = self.env_patch_type
      wave = self.env_wave_params
    else:
      ids_long = env_ids.to(device=self.device, dtype=torch.long)
      orig = self.env_origins[ids_long]
      norm = self.env_normals[ids_long]
      ptype = self.env_patch_type[ids_long]
      wave = self.env_wave_params[ids_long]
    extra = xy_w.dim() - 2
    shape = (xy_w.shape[0],) + (1,) * extra
    expand_shape = tuple(xy_w.shape[:-1]) + (3,)
    n_plane = norm.view(shape + (3,)).expand(expand_shape)

    is_undul = (ptype == 1).view(shape)
    if not torch.any(is_undul):
      return n_plane

    ox = orig[:, 0].view(shape)
    oy = orig[:, 1].view(shape)
    dx = xy_w[..., 0] - ox
    dy = xy_w[..., 1] - oy
    amp = wave[:, 0].view(shape)
    k = wave[:, 1].view(shape)
    az = wave[:, 2].view(shape)
    ca, sa = torch.cos(az), torch.sin(az)
    u = dx * ca + dy * sa
    su = amp * k * torch.cos(k * u)
    sx = su * ca
    sy = su * sa
    inv_len = torch.rsqrt(sx * sx + sy * sy + 1.0)
    n_wave = torch.stack([-sx * inv_len, -sy * inv_len, inv_len], dim=-1)
    return torch.where(is_undul.unsqueeze(-1), n_wave, n_plane)

  def effective_support_normal_w(
    self, env_ids: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Return effective unit terrain normal ``[n, 3]`` averaged independently over
    all 4 feet's local surface normals so crests/valleys smoothly align the torso."""
    if env_ids is None:
      foot_xy = self.foot_pos_w()[:, :, :2]  # [N, 4, 2]
      n_feet = self.surface_normal_at(foot_xy)  # [N, 4, 3]
    else:
      ids_long = env_ids.to(device=self.device, dtype=torch.long)
      foot_xy = self.foot_pos_w()[ids_long, :, :2]
      n_feet = self.surface_normal_at(foot_xy, ids_long)
    n_mean = n_feet.mean(dim=1)
    return n_mean / torch.clamp(torch.norm(n_mean, dim=-1, keepdim=True), min=1e-6)

  def compute_foot_sink_allowance(self) -> torch.Tensor:
    """Per-foot physical sinkage forgiveness ``d_sink`` of shape ``[N, 4]`` (meters).

    Modes (configured via ``cfg.sink_mode``):
      * ``"none"``    : zero sinkage forgiveness (Phase 4 Baseline 2 ablation).
      * ``"static"``  : legacy v13 static formula ``clip(0.55 * (tc - 0.025), 0, 0.028)``.
      * ``"dynamic"`` : Phase 3 force-dependent formula:
            ``d_sink_dyn,i = clip(alpha * (t_c,i - 0.025) * (F_z,i / F_nom), 0, d_max)``
        so high-impact gaits such as ``Jump`` on 20-deg downhill soft mats
        (where landing force reaches 120-160 N) receive realistic compliance
        allowance up to ``d_max = 5.2 cm`` without false tracking/hold penalties.
    """
    mode = getattr(self.cfg, "sink_mode", "static")
    tc_feet = self.foot_compliance[:, :, 0]  # [N, 4]
    if mode == "none":
      return torch.zeros_like(tc_feet)
    if mode == "static":
      return torch.clamp((tc_feet - 0.025) * 0.55, min=0.0, max=0.028)

    # Dynamic force-dependent sinkage allowance (Phase 3)
    alpha = float(getattr(self.cfg, "sink_alpha", 0.55))
    f_nom = max(float(getattr(self.cfg, "sink_f_nom", 55.0)), 1.0)
    d_max = float(getattr(self.cfg, "sink_d_max", 0.052))
    min_ratio = float(getattr(self.cfg, "sink_min_load_ratio", 0.50))

    if self._sensor is not None and getattr(self._sensor.data, "force", None) is not None:
      force_w = self._sensor.data.force  # [N, 4, 3] in global frame (reduce="netforce")
      foot_xy = self.foot_pos_w()[:, :, :2]  # [N, 4, 2]
      n_feet = self.surface_normal_at(foot_xy)  # [N, 4, 3]
      f_normal = torch.abs(torch.sum(force_w * n_feet, dim=-1))  # [N, 4]
      in_contact = (
        (self._sensor.data.found > 0)
        if self._sensor.data.found is not None
        else (f_normal > 1.0)
      )
      cmd_stance = self._goal_contact[:, :, 0] > 0.5
      # Maintain a smooth floor during active/commanded stance so unloading just
      # before liftoff does not create discontinuous reward spikes.
      load_ratio = f_normal / f_nom
      load_ratio = torch.where(
        in_contact | cmd_stance,
        torch.clamp(load_ratio, min=min_ratio),
        torch.zeros_like(load_ratio),
      )
    else:
      # Sensor-free fallback (unit tests): distribute robot weight over commanded stance feet.
      cmd_stance = (self._goal_contact[:, :, 0] > 0.5).float()
      n_stance = torch.clamp(cmd_stance.sum(dim=1, keepdim=True), min=1.0)
      load_ratio = (self._robot_weight_n / (n_stance * f_nom)) * cmd_stance

    return torch.clamp(alpha * torch.clamp(tc_feet - 0.025, min=0.0) * load_ratio, min=0.0, max=d_max)

  def stance_adjusted_foot_dist(self, foot_w: torch.Tensor) -> torch.Tensor:
    """3D distance ``[N, 4]`` from ``foot_w [N, 4, 3]`` to current goal ``p1``,
    forgiving natural downward compression ``d_sink`` when a foot is on soft
    compliant ground, while keeping ``goal_pos_w`` and Actor observations unchanged.
    """
    goal = self._goal_pos_w[:, :, 0, :]  # [N, 4, 3]
    diff = goal - foot_w  # [N, 4, 3]
    soft_sink = self.compute_foot_sink_allowance()  # [N, 4]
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
      self.current_switch_dt[env_ids] = torch.clamp(self.custom_switch_dt[env_ids], min=1e-4)
    elif (
      self.cfg.duration_curriculum_init_range is not None
      and self.cfg.duration_curriculum_target_range is not None
    ):
      lo0, hi0 = self.cfg.duration_curriculum_init_range
      lo1, hi1 = self.cfg.duration_curriculum_target_range
      terrain = getattr(self._env.scene, "terrain", None)
      if (
        terrain is not None
        and hasattr(terrain, "terrain_levels")
        and getattr(terrain, "max_terrain_level", None)
      ):
        denom = float(max(terrain.max_terrain_level - 1, 1))
        lvl_frac = torch.clamp(terrain.terrain_levels[env_ids].float() / denom, 0.0, 1.0)
      else:
        lvl_frac = torch.ones(len(env_ids), device=self.device)
      lo_e = lo0 + lvl_frac * (lo1 - lo0)
      hi_e = hi0 + lvl_frac * (hi1 - hi0)
      s_new = lo_e + torch.rand(len(env_ids), device=self.device) * (hi_e - lo_e)
      self.time_left[env_ids] = s_new
      self.current_switch_dt[env_ids] = torch.clamp(s_new, min=1e-4)
    else:
      self.current_switch_dt[env_ids] = torch.clamp(self.time_left[env_ids], min=1e-4)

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

    dwell_time_left_max = (1.0 - self.cfg.goal_dwell_frac) * self.current_switch_dt
    reached = (
      (dist_base < self.cfg.goal_proximity_threshold)
      & (stance_foot_err < self.cfg.goal_proximity_threshold)
      & (~self._discovered_this_switch)
      & (self.time_left < dwell_time_left_max)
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
    finite_mask = torch.isfinite(dist).all(dim=1).float()
    valid = valid * finite_mask
    dist = torch.nan_to_num(dist, nan=0.0, posinf=1.0, neginf=0.0)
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
  duration_curriculum_init_range: tuple[float, float] | None = None
  duration_curriculum_target_range: tuple[float, float] | None = None

  # Phase 3: Dynamic force-dependent sinkage forgiveness parameters
  sink_mode: str = "static"  # "static" (v13) | "dynamic" (Phase 3) | "none" (ablation)
  sink_alpha: float = 0.55
  sink_f_nom: float = 55.0
  sink_d_max: float = 0.052
  sink_min_load_ratio: float = 0.50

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

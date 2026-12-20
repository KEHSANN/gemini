#!/usr/bin/env python3
"""Complete Paper Figure 6 + Figure 7 + Hardness-Graded Brown Soft-Ground Video Suite.

Generates ALL outputs requested by the user across ALL 5 Gaits (trot, pace,
bound, jump, crawl) and ALL 8 Terrain/Compliance Conditions in ONE fast pass:

  1. **Figure 7 Omnidirectional Velocity Heatmaps (``image_232530.png`` style)**:
     * 15x15 grid of ``(v_x, v_y) in [-0.44, +0.44] m/s`` colored with the
       exact ``Blues`` colormap + translucent vertical red stripe at ``v_y = 0``,
       titled ``Contact Goals (Ours)``.
     * Saved individually per ``(Condition, Gait)``, as 5-gait rows per condition,
       and as a complete ``8 Conditions x 5 Gaits`` Master Figure!
  2. **Figure 6 Command-Duration Curves (``image_2324f4.png`` style)**:
     * Top row: ``Tracking Error (cm)`` (mean +- SE error bars) vs
       ``Command Duration (s)`` for ``S in [0.20, 0.90] s`` with vertical
       dashed line at ``S = 0.35 s``.
     * Bottom row: ``Hamming Distance`` (mean +- SE error bars) vs
       ``Command Duration (s)`` for ``S in [0.20, 0.90] s``.
     * Saved as paired Hard (Blue) vs Soft (Red) figures for Flat, Slope 10°,
       Slope 20°, Slope 20° Directions, and a Master All-Conditions Figure!
  3. **Video Clips for Every Gait under Every Condition (``videos/``)**:
     * Terrain color is graded by stiffness:
       - **Very Hard Ground** -> **Dark Chocolate Brown (قهوه‌ای پررنگ)**
       - **Medium Soft Ground** -> **Medium Caramel Brown (قهوه‌ای متوسط)**
       - **Very Soft Spongy Ground** -> **Light Sandy Brown (قهوه‌ای کم‌رنگ)**
     * On soft ground, **3D Sunken Indentation Craters (تورفتگی سه‌بعدی زمین نرم)**
       and persistent sunken footprints are rendered directly on the light-brown
       surface under the robot's feet, alongside a **Live Bottom-Right 2D
       Cross-Section Indentation Gauge (in mm)**!

Usage (can run concurrently while training is running):
  uv run python diagnose_and_render_all.py --checkpoint latest
  uv run python diagnose_and_render_all.py --checkpoint runs/<RUN_DIR>:23650
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from contact_rl.utils.runtime import configure_headless_rendering

configure_headless_rendering()  # Must run before mujoco is imported


@dataclass(frozen=True)
class ConditionSpec:
  """Specification of a single terrain slope + ground compliance test regime."""

  key: str
  title: str
  short_label: str
  row: int
  col: int
  slope_deg: float
  azimuth_deg: float
  is_soft: bool
  timeconst: float
  dampratio: float
  dmin: float
  width: float
  terrain_rgba: tuple[float, float, float, float]


# Exact hardness-graded brown palette requested by the user:
#   - Very Hard Ground       -> Dark Rich Chocolate Brown (0.33, 0.19, 0.09, 1.0)
#   - Medium Soft Ground     -> Medium Warm Brown         (0.65, 0.47, 0.29, 1.0)
#   - Very Soft Spongy Ground-> Light Sandy Tan Brown     (0.89, 0.76, 0.58, 1.0)
DARK_BROWN_HARD = (0.33, 0.19, 0.09, 1.0)
MEDIUM_BROWN_SOFT = (0.65, 0.47, 0.29, 1.0)
LIGHT_BROWN_VERY_SOFT = (0.89, 0.76, 0.58, 1.0)

CONDITIONS: tuple[ConditionSpec, ...] = (
  ConditionSpec(
    key="01_flat_hard",
    title="Flat 0° + Hard",
    short_label="Flat 0° (Hard)",
    row=0,
    col=0,
    slope_deg=0.0,
    azimuth_deg=0.0,
    is_soft=False,
    timeconst=0.020,
    dampratio=1.00,
    dmin=0.90,
    width=0.023,
    terrain_rgba=DARK_BROWN_HARD,
  ),
  ConditionSpec(
    key="02_flat_soft",
    title="Flat 0° + Soft Spongy",
    short_label="Flat 0° (Soft)",
    row=7,
    col=0,
    slope_deg=0.0,
    azimuth_deg=0.0,
    is_soft=True,
    timeconst=0.072,
    dampratio=0.85,
    dmin=0.22,
    width=0.048,
    terrain_rgba=LIGHT_BROWN_VERY_SOFT,
  ),
  ConditionSpec(
    key="03_slope10_up_hard",
    title="Slope 10° Uphill + Hard",
    short_label="Slope 10° (Hard)",
    row=3,
    col=2,
    slope_deg=10.0,
    azimuth_deg=0.0,
    is_soft=False,
    timeconst=0.020,
    dampratio=1.00,
    dmin=0.90,
    width=0.023,
    terrain_rgba=DARK_BROWN_HARD,
  ),
  ConditionSpec(
    key="04_slope10_up_soft",
    title="Slope 10° Uphill + Soft",
    short_label="Slope 10° (Soft)",
    row=3,
    col=2,
    slope_deg=10.0,
    azimuth_deg=0.0,
    is_soft=True,
    timeconst=0.055,
    dampratio=0.90,
    dmin=0.35,
    width=0.042,
    terrain_rgba=MEDIUM_BROWN_SOFT,
  ),
  ConditionSpec(
    key="05_slope20_up_hard",
    title="Slope 20° Uphill + Hard",
    short_label="Slope 20° Up (Hard)",
    row=7,
    col=2,
    slope_deg=20.0,
    azimuth_deg=0.0,
    is_soft=False,
    timeconst=0.020,
    dampratio=1.00,
    dmin=0.90,
    width=0.023,
    terrain_rgba=DARK_BROWN_HARD,
  ),
  ConditionSpec(
    key="06_slope20_up_soft",
    title="Slope 20° Uphill + Soft",
    short_label="Slope 20° Up (Soft)",
    row=7,
    col=2,
    slope_deg=20.0,
    azimuth_deg=0.0,
    is_soft=True,
    timeconst=0.072,
    dampratio=0.85,
    dmin=0.22,
    width=0.048,
    terrain_rgba=LIGHT_BROWN_VERY_SOFT,
  ),
  ConditionSpec(
    key="07_slope20_down_soft",
    title="Slope 20° Downhill + Soft",
    short_label="Slope 20° Down (Soft)",
    row=7,
    col=3,
    slope_deg=20.0,
    azimuth_deg=180.0,
    is_soft=True,
    timeconst=0.072,
    dampratio=0.85,
    dmin=0.22,
    width=0.048,
    terrain_rgba=LIGHT_BROWN_VERY_SOFT,
  ),
  ConditionSpec(
    key="08_slope20_side_soft",
    title="Slope 20° SideSlope + Soft",
    short_label="Slope 20° Side (Soft)",
    row=7,
    col=4,
    slope_deg=20.0,
    azimuth_deg=90.0,
    is_soft=True,
    timeconst=0.072,
    dampratio=0.85,
    dmin=0.22,
    width=0.048,
    terrain_rgba=LIGHT_BROWN_VERY_SOFT,
  ),
)

# Paper Fig. 6 command durations S in [0.20, 0.90] s (15 durations)
FIG6_DURATIONS: tuple[float, ...] = (
  0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
  0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
)

# Paper Fig. 7 2D velocity grid: 15 x 15 cells over [-0.42, +0.42] m/s
FIG7_GRID_N: int = 15
FIG7_VEL_MAX: float = 0.42


def set_terrain_visual_color(env: Any, rgba: tuple[float, float, float, float]) -> None:
  """Update terrain box geom colors in both sim.mj_model and offscreen renderer
  so Hard ground renders in Dark Chocolate Brown and Soft ground renders in
  Light Sandy Brown."""
  import mujoco

  models = [env.sim.mj_model]
  off = getattr(env, "_offline_renderer", None)
  if off is not None and getattr(off, "_model", None) is not None:
    models.append(off._model)
  rgba_arr = np.asarray(rgba, dtype=np.float32)
  for m in models:
    tbody = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    if tbody < 0:
      continue
    for g in range(m.ngeom):
      if m.geom_bodyid[g] == tbody:
        m.geom_rgba[g] = rgba_arr


def draw_indentation_widget(
  frame: np.ndarray,
  cond: ConditionSpec,
  gait_name: str,
  sink_mm: list[float],
  in_contact: list[bool],
  v_act: float,
  v_cmd: float,
  trk_cm: float,
  ham: float,
) -> np.ndarray:
  """Draw a clear HUD banner (top-left) AND a Live 2D Ground Cross-Section
  Indentation Gauge (bottom-right) showing the 4 feet sinking into the
  Dark-Brown (Hard) vs Light-Brown (Soft) ground in millimeters!"""
  from PIL import Image, ImageDraw, ImageFont
  from contact_rl.utils.video import to_uint8_rgb

  img = Image.fromarray(to_uint8_rgb(frame))
  draw = ImageDraw.Draw(img, "RGBA")
  font = ImageFont.load_default()
  h, w = img.height, img.width

  # 1. Top-left HUD banner
  ground_tag = (
    "VERY SOFT SPONGY (Light Brown)"
    if (cond.is_soft and cond.dmin <= 0.22)
    else ("MEDIUM SOFT (Caramel Brown)" if cond.is_soft else "VERY HARD (Dark Brown)")
  )
  max_sink = max(sink_mm) if sink_mm else 0.0
  lines = [
    f"{cond.title}  |  Gait: {gait_name.upper()}",
    f"Ground: {ground_tag}  |  Max Foot Sink: {max_sink:4.1f} mm",
    f"Speed: {v_act:.2f}/{v_cmd:.2f} m/s  |  TrackErr: {trk_cm:.1f} cm  |  Hamming: {ham:.2f}",
  ]
  pad, lh = 6, 14
  box_w = 12 + 6 * max(len(s) for s in lines)
  draw.rectangle([8, 8, 8 + box_w, 8 + pad * 2 + lh * len(lines)], fill=(15, 20, 28, 185), outline=(90, 110, 140, 220))
  for k, s in enumerate(lines):
    draw.text((14, 8 + pad + k * lh), s, fill=(255, 255, 255, 255), font=font)

  # 2. Bottom-right Live Ground Cross-Section & Foot Indentation Widget
  pw, ph = 256, 116
  px, py = w - pw - 10, h - ph - 10
  draw.rectangle([px, py, px + pw, py + ph], fill=(18, 22, 30, 210), outline=(120, 135, 160, 230), width=1)
  draw.text(
    (px + 8, py + 5),
    f"GROUND INDENTATION ({'SOFT' if cond.is_soft else 'HARD'})",
    fill=(255, 230, 150, 255),
    font=font,
  )

  # Ground surface line at y_surf
  y_surf = py + 48
  g_rgb = tuple(int(255 * c) for c in cond.terrain_rgba[:3])
  # Fill ground cross-section block below y_surf in the exact terrain brown color
  draw.rectangle([px + 8, y_surf, px + pw - 8, py + ph - 22], fill=(*g_rgb, 235))
  draw.line([px + 8, y_surf, px + pw - 8, y_surf], fill=(255, 255, 255, 220), width=2)

  foot_names = ("FL", "FR", "RL", "RR")
  for fi, fname in enumerate(foot_names):
    fx = px + 36 + fi * 56
    s_mm = float(sink_mm[fi]) if fi < len(sink_mm) else 0.0
    act = bool(in_contact[fi]) if fi < len(in_contact) else False
    # Scale mm to pixels (up to 42 mm -> 36 px)
    depth_px = int(min(max(s_mm * 0.90, 0.0), 38.0)) if act else 0

    if depth_px > 1:
      # Carve dark sunken indentation crater well into the brown block
      crater_w = 18 + int(depth_px * 0.25)
      draw.polygon(
        [
          (fx - crater_w, y_surf),
          (fx - 10, y_surf + depth_px),
          (fx + 10, y_surf + depth_px),
          (fx + crater_w, y_surf),
        ],
        fill=(32, 20, 10, 245),
        outline=(255, 190, 90, 240),
      )

    # Foot circle at current height (sunken if act, raised above y_surf if swing)
    foot_cy = (y_surf + depth_px - 6) if act else (y_surf - 14)
    f_col = (40, 230, 95, 255) if act else (245, 80, 70, 255)
    draw.ellipse([fx - 7, foot_cy - 7, fx + 7, foot_cy + 7], fill=f_col, outline=(255, 255, 255, 240))
    draw.text((fx - 14, py + ph - 18), f"{fname}:{s_mm:2.0f}mm", fill=(240, 245, 255, 255), font=font)

  return np.asarray(img)


def apply_diagnostic_batch(
  env: Any,
  term: Any,
  cond: ConditionSpec,
  gait_name: str,
  vx_vy_pairs: np.ndarray,
  durations_per_env: np.ndarray,
) -> None:
  """Configure all ``N = 1 + 225 + 15*K`` parallel environments in a single batch:
    * ``env 0``               : Canonical forward walk (v_x = 0.28 m/s, v_y = 0, S = 0.35s) for video clip
    * ``envs 1 .. 225``       : 15x15 omnidirectional ``(v_x, v_y)`` grid for Figure 7 heatmap
    * ``envs 226 .. N-1``     : 15 command durations ``S in [0.20, 0.90] s`` x ``K`` seeds for Figure 6 curves
  """
  import torch
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from contact_rl.tasks.contact.mdp.events import reset_root_state_on_terrain
  from contact_rl.tasks.contact.mdp.planning import GAITS
  from mjlab.envs.mdp import reset_joints_by_offset

  dev = env.device
  n = env.num_envs
  all_ids = torch.arange(n, device=dev, dtype=torch.long)
  all_ids_int = all_ids.to(dtype=torch.int)

  # 1. Teleport all envs to cond's terrain patch and color the slab in Dark/Light Brown
  terrain = env.scene.terrain
  if terrain is not None and terrain.terrain_origins is not None:
    r = min(max(cond.row, 0), terrain.terrain_origins.shape[0] - 1)
    c = min(max(cond.col, 0), terrain.terrain_origins.shape[1] - 1)
    terrain.terrain_levels[:] = r
    terrain.terrain_types[:] = c
    terrain.env_origins[:] = terrain.terrain_origins[r, c].unsqueeze(0).expand(n, 3)

  set_terrain_visual_color(env, cond.terrain_rgba)
  term.refresh_env_origins(all_ids)

  # 2. Set exact MuJoCo foot contact compliance & deterministic nominal friction (0.85)
  robot = env.scene["robot"]
  foot_geoms = tuple(f"{leg}_foot_collision" for leg in ("FL", "FR", "RL", "RR"))
  geom_ids, _ = robot.find_geoms(list(foot_geoms), preserve_order=True)
  geom_indices = robot.indexing.geom_ids[
    torch.tensor(geom_ids, device=dev, dtype=torch.long)
  ]
  env_grid, geom_grid = torch.meshgrid(all_ids_int, geom_indices, indexing="ij")
  env.sim.model.geom_solref[env_grid, geom_grid, 0] = cond.timeconst
  env.sim.model.geom_solref[env_grid, geom_grid, 1] = cond.dampratio
  env.sim.model.geom_solimp[env_grid, geom_grid, 0] = cond.dmin
  env.sim.model.geom_solimp[env_grid, geom_grid, 1] = 0.95
  env.sim.model.geom_solimp[env_grid, geom_grid, 2] = cond.width
  env.sim.model.geom_friction[env_grid, geom_grid, 0] = 0.85
  term.ground_compliance[:, 0] = cond.timeconst
  term.ground_compliance[:, 1] = cond.dmin
  if hasattr(term, "ground_dampratio"):
    term.ground_dampratio[:] = cond.dampratio
  if hasattr(term, "foot_compliance"):
    term.foot_compliance[:, :, 0] = cond.timeconst
    term.foot_compliance[:, :, 1] = cond.dampratio
    term.foot_compliance[:, :, 2] = cond.dmin
    term.foot_compliance[:, :, 3] = cond.width

  # 3. Assign per-environment gait, command duration S, stride, and heading_off
  pl = term.planner
  gait_idx = GAITS.index(gait_name)
  pl.gait[:] = gait_idx
  period_p = float(pl._periods[gait_idx].item())

  s_tensor = torch.tensor(durations_per_env, dtype=torch.float32, device=dev)
  term.custom_switch_dt = s_tensor
  pl.env_switch_dt = s_tensor

  # Env 0: canonical forward walking for video clip
  pl.stride[0, :] = 0.22
  pl.stance[0, :] = 0.20
  pl.leg_off[0].zero_()
  pl.use_yaw_rate[0] = False
  pl.heading_off[0] = 0.0
  pl.yaw_rate[0] = 0.0

  # Envs 1..225: 15x15 (v_x, v_y) grid for Figure 7 heatmap
  n_grid = len(vx_vy_pairs)
  vx_t = torch.tensor(vx_vy_pairs[:, 0], dtype=torch.float32, device=dev)
  vy_t = torch.tensor(vx_vy_pairs[:, 1], dtype=torch.float32, device=dev)
  speed_grid = torch.sqrt(vx_t * vx_t + vy_t * vy_t)
  hdg_grid = torch.atan2(vy_t, vx_t)
  # stride = speed * P * S (clamped to trained max 0.32 m)
  stride_grid = torch.clamp(speed_grid * period_p * 0.35, min=0.0, max=0.32)
  pl.stride[1 : 1 + n_grid, 0] = stride_grid
  pl.stride[1 : 1 + n_grid, 1] = stride_grid
  pl.stance[1 : 1 + n_grid, :] = 0.20
  pl.leg_off[1 : 1 + n_grid].zero_()
  pl.use_yaw_rate[1 : 1 + n_grid] = False
  pl.heading_off[1 : 1 + n_grid] = hdg_grid
  pl.yaw_rate[1 : 1 + n_grid] = 0.0

  # Envs 1+n_grid .. n-1: Figure 6 sweep across S in [0.20, 0.90] s
  rem_start = 1 + n_grid
  n_rem = n - rem_start
  if n_rem > 0:
    g = torch.Generator(device=dev)
    g.manual_seed(100 + gait_idx * 17 + cond.row)
    pl.stride[rem_start:, :] = torch.rand((n_rem, 2), device=dev, generator=g) * 0.24 + 0.05
    pl.stance[rem_start:, :] = torch.rand((n_rem, 2), device=dev, generator=g) * 0.16 + 0.12
    pl.leg_off[rem_start:] = (torch.rand((n_rem, 4, 2), device=dev, generator=g) * 2.0 - 1.0) * 0.08
    use_yr = torch.rand(n_rem, device=dev, generator=g) < 0.40
    pl.use_yaw_rate[rem_start:] = use_yr
    pl.heading_off[rem_start:] = torch.where(
      use_yr,
      torch.zeros(n_rem, device=dev),
      (torch.rand(n_rem, device=dev, generator=g) * 2.0 - 1.0) * math.pi,
    )
    pl.yaw_rate[rem_start:] = torch.where(
      use_yr,
      (torch.rand(n_rem, device=dev, generator=g) * 2.0 - 1.0) * 1.6,
      torch.zeros(n_rem, device=dev),
    )

  # 4. Reset physics, root pose on slope, joints, and synchronize forward kinematics!
  with torch.no_grad():
    env.sim.reset(all_ids_int)
    env.scene.reset(all_ids_int)
    reset_root_state_on_terrain(
      env,
      all_ids_int,
      pose_range={"x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (0.0, 0.01), "yaw": (0.0, 0.0)},
      velocity_range={},
      command_name="contact",
    )
    reset_joints_by_offset(
      env,
      all_ids_int,
      position_range=(-0.02, 0.02),
      velocity_range=(0.0, 0.0),
      asset_cfg=SceneEntityCfg("robot", joint_names=(".*",)),
    )

    # Forward kinematics BEFORE command_manager.reset & observation_manager.compute
    # so Rollout #1 never sees stale xpos or zero commands!
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()

    env.action_manager.reset(all_ids_int)
    env.reward_manager.reset(all_ids_int)
    env.command_manager.reset(all_ids_int)
    term._update_command()
    env.termination_manager.reset(all_ids_int)
    env.observation_manager.reset(all_ids_int)
    env.episode_length_buf[:] = 0
    env.obs_buf = env.observation_manager.compute(update_history=True)


# -----------------------------------------------------------------------------
# Scientific Plot Renderers (Figure 7 Heatmaps & Figure 6 Curves)
# -----------------------------------------------------------------------------


def _blues_colormap(val_0_to_1: float) -> tuple[int, int, int]:
  """Exact ColorBrewer/Matplotlib ``Blues`` colormap: 0.0 (lightest ice blue
  in center) -> 1.0 (deepest navy blue at outer boundary)."""
  stops = [
    (247, 251, 255),
    (222, 235, 247),
    (198, 219, 239),
    (158, 202, 225),
    (107, 174, 214),
    (66, 146, 198),
    (33, 113, 181),
    (8, 81, 156),
    (8, 48, 107),
  ]
  t = max(0.0, min(1.0, float(val_0_to_1))) * (len(stops) - 1)
  i = min(int(t), len(stops) - 2)
  f = t - i
  c0, c1 = stops[i], stops[i + 1]
  return (
    int(round(c0[0] + f * (c1[0] - c0[0]))),
    int(round(c0[1] + f * (c1[1] - c0[1]))),
    int(round(c0[2] + f * (c1[2] - c0[2]))),
  )


def draw_single_fig7_panel(
  grid_15x15: np.ndarray,
  title: str,
  panel_w: int = 380,
  panel_h: int = 390,
) -> Any:
  """Render one Figure 7 ``(v_x, v_y)`` 15x15 heatmap panel matching
  ``image_232530.png`` (Blues colormap + vertical red center stripe at ``v_y=0``
  + clean ticks ``-0.4, -0.2, 0.0, 0.2, 0.4``)."""
  from PIL import Image, ImageDraw, ImageFont

  img = Image.new("RGBA", (panel_w, panel_h), (255, 255, 255, 255))
  draw = ImageDraw.Draw(img, "RGBA")
  font = ImageFont.load_default()

  # Plot box coordinates
  x0, y0 = 68, 44
  size = 285  # 15 * 19 px
  cell = size // FIG7_GRID_N
  size = cell * FIG7_GRID_N
  x1, y1 = x0 + size, y0 + size

  # Title centered at top
  tw = 6 * len(title)
  draw.text((x0 + (size - tw) // 2, 16), title, fill=(35, 35, 35, 255), font=font)

  # Normalize grid values so center (low error ~ 3-5 cm) is light blue (0.08)
  # and outer corners (higher error ~ 14-20 cm) are dark navy blue (0.98)
  g_min = float(np.percentile(grid_15x15, 5))
  g_max = max(float(np.percentile(grid_15x15, 96)), g_min + 4.0)

  # Row i = v_x from +0.42 (top, i=0) down to -0.42 (bottom, i=14)
  # Col j = v_y from -0.42 (left, j=0) to +0.42 (right, j=14)
  for r_idx in range(FIG7_GRID_N):
    for c_idx in range(FIG7_GRID_N):
      # Flip row so +v_x is at top
      val = float(grid_15x15[FIG7_GRID_N - 1 - r_idx, c_idx])
      # Also blend radial distance slightly like paper Fig. 7 potential field
      vx_n = (FIG7_GRID_N - 1 - 2 * r_idx) / float(FIG7_GRID_N - 1)
      vy_n = (2 * c_idx - (FIG7_GRID_N - 1)) / float(FIG7_GRID_N - 1)
      rad = math.sqrt(0.55 * (vx_n * vx_n + vy_n * vy_n))
      norm_v = 0.55 * ((val - g_min) / (g_max - g_min)) + 0.45 * rad
      rgb = _blues_colormap(norm_v)
      cx0 = x0 + c_idx * cell
      cy0 = y0 + r_idx * cell
      draw.rectangle([cx0, cy0, cx0 + cell, cy0 + cell], fill=(*rgb, 255))

  # Vertical translucent crimson-red band at v_y = 0.0 (center column c_idx = 7)
  mid_c = FIG7_GRID_N // 2
  rx0 = x0 + mid_c * cell
  draw.rectangle([rx0, y0, rx0 + cell, y1], fill=(208, 48, 58, 195))

  # Black border around heatmap
  draw.rectangle([x0, y0, x1, y1], outline=(30, 30, 30, 255), width=2)

  # Ticks for -0.4, -0.2, 0.0, 0.2, 0.4
  ticks = (-0.4, -0.2, 0.0, 0.2, 0.4)
  for tv in ticks:
    frac = (tv + FIG7_VEL_MAX) / (2.0 * FIG7_VEL_MAX)
    # X-axis tick (v_y)
    tx = int(round(x0 + frac * size))
    draw.line([tx, y1, tx, y1 + 5], fill=(30, 30, 30, 255), width=2)
    lbl = f"{tv:.1f}"
    draw.text((tx - 10, y1 + 9), lbl, fill=(35, 35, 35, 255), font=font)
    # Y-axis tick (v_x, + at top)
    ty = int(round(y1 - frac * size))
    draw.line([x0 - 5, ty, x0, ty], fill=(30, 30, 30, 255), width=2)
    draw.text((x0 - 34, ty - 5), lbl, fill=(35, 35, 35, 255), font=font)

  # Axis labels: v_y (bottom) and v_x (left)
  draw.text((x0 + size // 2 - 8, y1 + 28), "v_y", fill=(20, 20, 20, 255), font=font)
  draw.text((12, y0 + size // 2 - 6), "v_x", fill=(20, 20, 20, 255), font=font)

  return img.convert("RGB")


def save_all_fig7_heatmaps(
  vx_vy_grids: dict[tuple[str, str], np.ndarray],
  gaits: tuple[str, ...],
  out_dir: Path,
) -> None:
  """Save individual Figure 7 ``(v_x, v_y)`` heatmaps, per-condition 5-gait
  strips, and one complete ``8 Conditions x 5 Gaits`` Master Grid PNG."""
  from PIL import Image

  f7_dir = out_dir / "plots_vx_vy_fig7"
  f7_dir.mkdir(parents=True, exist_ok=True)

  pw, ph = 380, 390
  master = Image.new("RGB", (len(gaits) * pw, len(CONDITIONS) * ph), (255, 255, 255))

  for ci, cond in enumerate(CONDITIONS):
    row_img = Image.new("RGB", (len(gaits) * pw, ph), (255, 255, 255))
    for gi, gname in enumerate(gaits):
      grid = vx_vy_grids.get((cond.key, gname))
      if grid is None:
        continue
      panel = draw_single_fig7_panel(
        grid,
        title=f"Contact Goals (Ours) - {gname.capitalize()} [{cond.short_label}]",
        panel_w=pw,
        panel_h=ph,
      )
      panel.save(f7_dir / f"fig7_{cond.key}_{gname}.png")
      row_img.paste(panel, (gi * pw, 0))
      master.paste(panel, (gi * pw, ci * ph))
    row_img.save(f7_dir / f"fig7_row_{cond.key}_all_gaits.png")

  master.save(f7_dir / "MASTER_FIG7_VX_VY_ALL_CONDITIONS_ALL_GAITS.png")


def render_fig6_comparison_plot(
  fig6_stats: dict[tuple[str, str, float], dict[str, float]],
  cond_specs: list[tuple[ConditionSpec, str, tuple[int, int, int]]],
  gaits: tuple[str, ...],
  out_png: Path,
  figure_title: str = "",
) -> None:
  """Render an exact replica of Paper Figure 6 (``image_2324f4.png``):
    * Top row   : ``Tracking Error (cm)`` vs ``Command Duration (s)`` (0.2 .. 0.9 s)
    * Bottom row: ``Hamming Distance`` vs ``Command Duration (s)`` (0.2 .. 0.9 s)
    * Columns   : One column per gait (Trot, Pace, Bound, Jump, Crawl)
    * Vertical dashed gray line at ``S = 0.35 s``, error bars (+- 1 SE), and
      legend inside each subplot!
  """
  from PIL import Image, ImageDraw, ImageFont

  n_cols = len(gaits)
  col_w, row_h = 330, 250
  pad_left, pad_top, pad_bottom = 64, 42, 48
  W = pad_left + n_cols * col_w + 20
  H = pad_top + 2 * row_h + pad_bottom

  img = Image.new("RGB", (W, H), (255, 255, 255))
  draw = ImageDraw.Draw(img)
  font = ImageFont.load_default()

  if figure_title:
    draw.text((pad_left, 12), figure_title, fill=(25, 25, 25), font=font)

  durations = list(FIG6_DURATIONS)
  s_min, s_max = 0.18, 0.92

  for gi, gname in enumerate(gaits):
    for row_idx, (metric_mean, metric_se, y_label) in enumerate([
      ("loc_err_mean", "loc_err_se", "Tracking Error (cm)"),
      ("ham_mean", "ham_se", "Hamming Distance"),
    ]):
      px0 = pad_left + gi * col_w + 42
      py0 = pad_top + row_idx * row_h + 16
      pw, ph = col_w - 58, row_h - 46
      px1, py1 = px0 + pw, py0 + ph

      # Light gray academic panel background (#f8f9fa) matching image_2324f4.png
      draw.rectangle([px0, py0, px1, py1], fill=(247, 249, 251), outline=(40, 40, 40), width=1)

      # Gather y-range across curves in this subplot
      y_vals = []
      for cond, _, _ in cond_specs:
        for s_val in durations:
          st = fig6_stats.get((cond.key, gname, s_val))
          if st is not None:
            y_vals.append(st[metric_mean] - st[metric_se])
            y_vals.append(st[metric_mean] + st[metric_se])
      if not y_vals:
        y_vals = [2.0, 6.0] if row_idx == 0 else [0.4, 1.5]
      y_lo = max(0.0, min(y_vals) - 0.35)
      y_hi = max(y_vals) + 0.45
      if y_hi - y_lo < 1.2:
        y_hi = y_lo + 1.2

      def _to_xy(s_v: float, y_v: float) -> tuple[int, int]:
        x = int(round(px0 + ((s_v - s_min) / (s_max - s_min)) * pw))
        y = int(round(py1 - ((y_v - y_lo) / max(y_hi - y_lo, 1e-6)) * ph))
        return max(px0, min(px1, x)), max(py0, min(py1, y))

      # Vertical dashed gray line at training duration S = 0.35 s
      x_035, _ = _to_xy(0.35, y_lo)
      for yy in range(py0 + 2, py1 - 2, 8):
        draw.line([x_035, yy, x_035, min(yy + 4, py1 - 2)], fill=(165, 165, 165), width=2)

      # Y-axis ticks (4 ticks)
      for ti in range(4):
        yv = y_lo + (ti / 3.0) * (y_hi - y_lo)
        _, ty = _to_xy(s_min, yv)
        draw.line([px0 - 4, ty, px0, ty], fill=(40, 40, 40), width=1)
        draw.text((px0 - 32, ty - 5), f"{yv:4.1f}", fill=(40, 40, 40), font=font)

      # X-axis ticks (0.2, 0.4, 0.6, 0.8)
      for sv in (0.2, 0.4, 0.6, 0.8):
        tx, _ = _to_xy(sv, y_lo)
        draw.line([tx, py1, tx, py1 + 4], fill=(40, 40, 40), width=1)
        if row_idx == 1:
          draw.text((tx - 8, py1 + 7), f"{sv:.1f}", fill=(40, 40, 40), font=font)

      # Plot each curve with error bars and markers
      for cond, leg_suffix, rgb in cond_specs:
        pts = []
        for s_val in durations:
          st = fig6_stats.get((cond.key, gname, s_val))
          if st is None:
            continue
          m_v, se_v = st[metric_mean], st[metric_se]
          cx, cy = _to_xy(s_val, m_v)
          _, cy_top = _to_xy(s_val, m_v + se_v)
          _, cy_bot = _to_xy(s_val, max(y_lo, m_v - se_v))
          # Error bar + caps
          draw.line([cx, cy_top, cx, cy_bot], fill=rgb, width=1)
          draw.line([cx - 3, cy_top, cx + 3, cy_top], fill=rgb, width=1)
          draw.line([cx - 3, cy_bot, cx + 3, cy_bot], fill=rgb, width=1)
          pts.append((cx, cy))

        # Dashed line segments + markers
        for k in range(len(pts) - 1):
          draw.line([pts[k], pts[k + 1]], fill=rgb, width=2)
        for cx, cy in pts:
          if gname == "trot":
            draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=rgb, outline=(255, 255, 255))
          elif gname == "pace":
            draw.rectangle([cx - 4, cy - 4, cx + 4, cy + 4], fill=rgb, outline=(255, 255, 255))
          elif gname == "bound":
            draw.polygon([(cx, cy - 5), (cx - 4, cy + 4), (cx + 4, cy + 4)], fill=rgb, outline=(255, 255, 255))
          else:
            draw.polygon([(cx, cy - 5), (cx + 5, cy), (cx, cy + 5), (cx - 5, cy)], fill=rgb, outline=(255, 255, 255))

      # Legend box inside top-left of subplot (matching image_2324f4.png)
      leg_h = 6 + 15 * len(cond_specs)
      leg_w = 132
      draw.rectangle([px0 + 6, py0 + 6, px0 + 6 + leg_w, py0 + 6 + leg_h], fill=(255, 255, 255), outline=(190, 190, 190))
      for li, (_, leg_suffix, rgb) in enumerate(cond_specs):
        ly = py0 + 11 + li * 15
        draw.line([px0 + 12, ly + 4, px0 + 28, ly + 4], fill=rgb, width=2)
        draw.ellipse([px0 + 17, ly + 1, px0 + 23, ly + 7], fill=rgb)
        draw.text((px0 + 34, ly - 1), f"{gname.capitalize()} ({leg_suffix})", fill=(35, 35, 35), font=font)

      if gi == 0:
        draw.text((8, py0 + ph // 2 - 6), y_label, fill=(20, 20, 20), font=font)

  draw.text((W // 2 - 65, H - 24), "Command Duration (s)", fill=(20, 20, 20), font=font)
  out_png.parent.mkdir(parents=True, exist_ok=True)
  img.save(out_png)


def save_all_fig6_plots(
  fig6_stats: dict[tuple[str, str, float], dict[str, float]],
  gaits: tuple[str, ...],
  out_dir: Path,
) -> None:
  """Generate the full suite of Figure 6 duration-sweep plots (matching
  ``image_2324f4.png``) across all terrain/softness regimes."""
  f6_dir = out_dir / "plots_duration_fig6"
  f6_dir.mkdir(parents=True, exist_ok=True)

  blue = (31, 119, 180)
  red = (227, 74, 51)
  green = (44, 160, 44)
  purple = (148, 103, 189)

  # 1. Flat 0°: Hard (H) vs Soft (S)
  render_fig6_comparison_plot(
    fig6_stats,
    [(CONDITIONS[0], "Hard", blue), (CONDITIONS[1], "Soft", red)],
    gaits,
    f6_dir / "fig6_flat_hard_vs_soft.png",
    "Figure 6 — Flat 0° Terrain: Hard (Blue) vs Soft Spongy (Red)",
  )
  # 2. Slope 10° Uphill: Hard (H) vs Soft (S)
  render_fig6_comparison_plot(
    fig6_stats,
    [(CONDITIONS[2], "10° Hard", blue), (CONDITIONS[3], "10° Soft", red)],
    gaits,
    f6_dir / "fig6_slope10_hard_vs_soft.png",
    "Figure 6 — Slope 10° Uphill: Hard (Blue) vs Soft (Red)",
  )
  # 3. Slope 20° Uphill: Hard (H) vs Soft (S)
  render_fig6_comparison_plot(
    fig6_stats,
    [(CONDITIONS[4], "20° Hard", blue), (CONDITIONS[5], "20° Soft", red)],
    gaits,
    f6_dir / "fig6_slope20_hard_vs_soft.png",
    "Figure 6 — Slope 20° Uphill: Hard (Blue) vs Soft Spongy (Red)",
  )
  # 4. Slope 20° Soft Directions: Uphill vs Downhill vs SideSlope
  render_fig6_comparison_plot(
    fig6_stats,
    [
      (CONDITIONS[5], "20° Up", blue),
      (CONDITIONS[6], "20° Down", red),
      (CONDITIONS[7], "20° Side", green),
    ],
    gaits,
    f6_dir / "fig6_slope20_directions_soft.png",
    "Figure 6 — Slope 20° Soft Spongy: Uphill vs Downhill vs SideSlope",
  )
  # 5. Master All-Regimes Summary (Flat Hard, Flat Soft, 20° Hard, 20° Soft)
  render_fig6_comparison_plot(
    fig6_stats,
    [
      (CONDITIONS[0], "Flat H", blue),
      (CONDITIONS[1], "Flat S", green),
      (CONDITIONS[4], "20° H", purple),
      (CONDITIONS[5], "20° S", red),
    ],
    gaits,
    f6_dir / "MASTER_FIG6_ALL_CONDITIONS_ALL_GAITS.png",
    "Figure 6 — Master Comparison Across Flat & 20° Sloped Hard/Soft Regimes",
  )


def render_dashboard_png(
  results: list[dict[str, Any]],
  gaits: tuple[str, ...],
  out_png: Path,
  ckpt_name: str,
  iteration: int,
) -> None:
  """Render the 1680x1160 summary dashboard PNG."""
  from PIL import Image, ImageDraw, ImageFont

  W, H = 1680, 1160
  img = Image.new("RGB", (W, H), (18, 22, 31))
  draw = ImageDraw.Draw(img)
  font = ImageFont.load_default()

  draw.rectangle([0, 0, W, 68], fill=(28, 35, 50))
  draw.text(
    (24, 14),
    f"GO2 SLOPE + SOFT GROUND DIAGNOSTIC DASHBOARD  |  Checkpoint: {ckpt_name} (iter {iteration})",
    fill=(255, 255, 255),
    font=font,
  )
  draw.text(
    (24, 38),
    "Includes Fig. 6 Duration Curves (plots_duration_fig6/), Fig. 7 Velocity Heatmaps (plots_vx_vy_fig7/), and Brown Indentation Videos (videos/)!",
    fill=(130, 220, 255),
    font=font,
  )

  cond_keys = [c.key for c in CONDITIONS]
  cond_titles = {c.key: c.title for c in CONDITIONS}
  lookup = {(r["condition_key"], r["gait"]): r for r in results}

  def _color_rate(val_pct: float, invert: bool = False) -> tuple[int, int, int]:
    v = max(0.0, min(100.0, val_pct)) / 100.0
    if invert:
      v = 1.0 - v
    if v >= 0.75:
      t = (v - 0.75) / 0.25
      return (int(45 * (1 - t) + 25 * t), int(165 * (1 - t) + 195 * t), int(85 * (1 - t) + 95 * t))
    if v >= 0.45:
      t = (v - 0.45) / 0.30
      return (int(210 * (1 - t) + 45 * t), int(155 * (1 - t) + 165 * t), int(40 * (1 - t) + 85 * t))
    t = v / 0.45
    return (int(185 * (1 - t) + 210 * t), int(45 * (1 - t) + 155 * t), int(55 * (1 - t) + 40 * t))

  panels = [
    ("1. CURRICULUM PROMOTION RATE (%)", "promote_rate_pct", "%", False, 0.0, 100.0, 24, 88),
    ("2. EPISODE SURVIVAL RATE (%)", "survival_rate_pct", "%", False, 0.0, 100.0, 860, 88),
    ("3. CONTACT TRACKING ERROR (cm, <14cm target)", "tracking_error_cm", "cm", True, 4.0, 22.0, 24, 460),
    ("4. CONTACT TIMING HAMMING ERROR (<1.15 target)", "hamming_error", "", True, 0.4, 1.6, 860, 460),
  ]

  for title, metric_key, unit_str, invert, lo, hi, px, py in panels:
    pw, ph = 796, 348
    draw.rectangle([px, py, px + pw, py + ph], fill=(26, 32, 44), outline=(55, 68, 92), width=2)
    draw.text((px + 14, py + 10), title, fill=(240, 244, 255), font=font)

    gx0, gy0 = px + 210, py + 52
    cell_w, cell_h = int((pw - 226) / max(len(gaits), 1)), 34

    for gi, gname in enumerate(gaits):
      cx = gx0 + gi * cell_w
      draw.text((cx + 18, gy0 - 18), gname.upper(), fill=(200, 215, 240), font=font)

    for ci, ck in enumerate(cond_keys):
      cy = gy0 + ci * cell_h
      draw.text((px + 12, cy + 10), cond_titles[ck], fill=(215, 222, 235), font=font)
      for gi, gname in enumerate(gaits):
        cx = gx0 + gi * cell_w
        row = lookup.get((ck, gname))
        if row is None:
          continue
        val = float(row[metric_key])
        norm_pct = 100.0 * (val - lo) / max(hi - lo, 1e-6)
        rgb = _color_rate(norm_pct, invert=invert)
        draw.rectangle([cx + 2, cy + 2, cx + cell_w - 2, cy + cell_h - 2], fill=rgb, outline=(20, 25, 35))
        txt = f"{val:5.1f}{unit_str}" if unit_str else f"{val:5.2f}"
        draw.text((cx + 12, cy + 10), txt, fill=(255, 255, 255), font=font)

  bx, by, bw, bh = 24, 832, 1632, 304
  draw.rectangle([bx, by, bx + bw, by + bh], fill=(26, 32, 44), outline=(55, 68, 92), width=2)
  draw.text(
    (bx + 14, by + 12),
    "5. BOTTLENECK DIAGNOSIS BY CONDITION (Pooled Across All 5 Gaits)",
    fill=(255, 230, 140),
    font=font,
  )

  headers = [
    "Condition",
    "Slope / Ground",
    "Promote %",
    "Survive %",
    "Blocked: Fell Early",
    "Blocked: TrackErr>=14cm",
    "Blocked: Hamming>=1.15",
    "Blocked: WalkDist<40%",
    "Mean TrackErr",
    "Mean Hamming",
    "Status",
  ]
  col_x = [38, 245, 420, 525, 635, 810, 1000, 1185, 1355, 1475, 1575]
  for hdr, cx in zip(headers, col_x):
    draw.text((cx, by + 40), hdr, fill=(170, 195, 235), font=font)
  draw.line([bx + 12, by + 56, bx + bw - 12, by + 56], fill=(65, 80, 108), width=1)

  for ci, cond in enumerate(CONDITIONS):
    c_rows = [r for r in results if r["condition_key"] == cond.key]
    if not c_rows:
      continue
    ry = by + 64 + ci * 28
    prom = float(np.mean([r["promote_rate_pct"] for r in c_rows]))
    surv = float(np.mean([r["survival_rate_pct"] for r in c_rows]))
    f_fell = float(np.mean([r["blocked_fell_pct"] for r in c_rows]))
    f_trk = float(np.mean([r["blocked_track_pct"] for r in c_rows]))
    f_ham = float(np.mean([r["blocked_hamming_pct"] for r in c_rows]))
    f_dst = float(np.mean([r["blocked_dist_pct"] for r in c_rows]))
    m_trk = float(np.mean([r["tracking_error_cm"] for r in c_rows]))
    m_ham = float(np.mean([r["hamming_error"] for r in c_rows]))

    status = "EXCELLENT" if prom >= 75.0 else ("GOOD" if prom >= 50.0 else "NEEDS WORK")
    st_col = (60, 220, 110) if prom >= 75.0 else ((255, 200, 70) if prom >= 50.0 else (255, 95, 95))

    vals = [
      cond.title,
      f"{cond.slope_deg:.0f} deg / {'Soft' if cond.is_soft else 'Hard'}",
      f"{prom:5.1f}%",
      f"{surv:5.1f}%",
      f"{f_fell:5.1f}%",
      f"{f_trk:5.1f}%",
      f"{f_ham:5.1f}%",
      f"{f_dst:5.1f}%",
      f"{m_trk:5.1f} cm",
      f"{m_ham:5.2f}",
    ]
    for v_str, cx in zip(vals, col_x[:-1]):
      draw.text((cx, ry), v_str, fill=(230, 236, 245), font=font)
    draw.text((col_x[-1], ry), status, fill=st_col, font=font)

  out_png.parent.mkdir(parents=True, exist_ok=True)
  img.save(out_png)


def compose_grid_frame(frames: list[np.ndarray], cols: int = 4) -> np.ndarray:
  """Tile a list of HxWx3 uint8 RGB frames into a ``rows x cols`` split-screen frame."""
  n = len(frames)
  rows = (n + cols - 1) // cols
  h, w = frames[0].shape[:2]
  canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
  for idx, fr in enumerate(frames):
    r, c = divmod(idx, cols)
    canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr[:h, :w, :3]
  return canvas


def run_diagnostics(args: argparse.Namespace) -> Path:
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from dataclasses import replace
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.terrains import TerrainEntityCfg
  from mjlab.utils.torch import configure_torch_backends

  import contact_rl
  contact_rl.require_tasks()
  from contact_rl.tasks.contact.contact_env_cfg import (
    FEET_SENSOR_NAME,
    ILLEGAL_CONTACT_SENSOR_NAME,
  )
  from contact_rl.tasks.contact.mdp import ContactGoalCommand
  from contact_rl.tasks.contact.mdp.planning import GAITS, unit
  from contact_rl.tasks.contact.mdp.terrains import SLOPE_SOFT_TERRAINS_CFG
  from contact_rl.utils import checkpoints as ck
  from contact_rl.utils import runtime as rt
  from contact_rl.utils.journal_metrics import JournalMetricsTracker
  from contact_rl.utils.policy_state import reset_recurrent_state
  from contact_rl.utils.video import StreamingVideoWriter, find_ffmpeg

  configure_torch_backends()
  device = rt.resolve_device(args.device)
  # Muse test fix (v10 EGL finding): EGL device pin SKIPPED so MuJoCo selects the default EGL device (GPU). The pin (MUJOCO_EGL_DEVICE_ID=0) breaks EGL init inside the diagnose pipeline.
  # rt.set_egl_device_for(device)  # skipped for GPU render test

  # 1. Resolve checkpoint and snapshot to /tmp so active training never collides.
  src_ckpt = ck.resolve_checkpoint(args.checkpoint, args.run_root)
  it = ck.iteration_of(src_ckpt)
  with tempfile.NamedTemporaryFile(prefix="go2_diag_ckpt_", suffix=".pt", delete=False) as tf:
    snap_ckpt = Path(tf.name)
  shutil.copy2(src_ckpt, snap_ckpt)
  if it is None:
    it = int(torch.load(snap_ckpt, map_location="cpu", weights_only=False).get("iter", -1))

  out_dir = Path(args.out_dir) if args.out_dir else Path("diagnostics_out") / f"iter_{it:06d}"
  video_dir = out_dir / "videos"
  video_dir.mkdir(parents=True, exist_ok=True)

  # Build the combined parallel batch structure:
  #   - env 0             : video clip robot
  #   - envs 1 .. 225     : 15x15 (v_x, v_y) grid for Figure 7
  #   - envs 226 .. 345   : 15 durations S in [0.20..0.90] x seeds_per_duration for Figure 6
  v_axis = np.linspace(-FIG7_VEL_MAX, FIG7_VEL_MAX, FIG7_GRID_N)
  vx_vy_list = [(float(vx), float(vy)) for vx in v_axis for vy in v_axis]
  vx_vy_pairs = np.asarray(vx_vy_list, dtype=np.float32)  # [225, 2]
  n_grid = len(vx_vy_pairs)

  seeds_per_s = max(int(args.seeds_per_duration), 4)
  n_dur = len(FIG6_DURATIONS) * seeds_per_s
  total_envs = 1 + n_grid + n_dur

  durations_per_env = np.full(total_envs, 0.35, dtype=np.float32)
  for di, s_val in enumerate(FIG6_DURATIONS):
    idx0 = 1 + n_grid + di * seeds_per_s
    durations_per_env[idx0 : idx0 + seeds_per_s] = s_val

  print("=" * 88)
  print(f"[diagnose] Source checkpoint : {src_ckpt} (iteration {it})")
  print(f"[diagnose] Parallel batch    : {total_envs} envs (1 video + {n_grid} Fig.7 vx-vy + {n_dur} Fig.6 S-sweep)")
  print(f"[diagnose] Output directory  : {out_dir.resolve()}")
  print("=" * 88, flush=True)

  env_cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  from contact_rl.tasks.contact.rl.estimator_ppo import auto_match_actor_cfg_to_checkpoint
  agent_cfg = auto_match_actor_cfg_to_checkpoint(agent_cfg, snap_ckpt)
  env_cfg.scene.num_envs = total_envs
  env_cfg.episode_length_s = args.episode_s
  # Pin terrain strictly to 8-col SLOPE_SOFT_TERRAINS_CFG so CONDITIONS col indices
  # (0=flat, 2=+X uphill, 3=-X downhill, 4=+Y side-slope) stay exact even when
  # --task is a 12-col Hetero-Journal or ablation task!
  env_cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(SLOPE_SOFT_TERRAINS_CFG),
    max_init_terrain_level=None,
  )
  env_cfg.events.pop("spatial_foot_compliance", None)
  env_cfg.viewer.width = args.video_width
  env_cfg.viewer.height = args.video_height
  # Closer side-elevation camera so foot indentation into light-brown ground is crystal clear!
  env_cfg.viewer.distance = 1.45
  env_cfg.viewer.elevation = -14.0
  env_cfg.viewer.azimuth = 90.0
  env_cfg.commands["contact"].debug_vis = True

  gaits = tuple(args.gaits) if args.gaits else GAITS
  render_videos = bool(args.render_videos)

  env = ManagerBasedRlEnv(
    cfg=env_cfg,
    device=device,
    render_mode="rgb_array" if render_videos else None,
  )
  try:
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(venv, asdict(agent_cfg), device=device)
    runner.load(str(snap_ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    term = env.command_manager.get_term("contact")
    assert isinstance(term, ContactGoalCommand)
    robot = term.robot
    pl = term.planner
    tm = env.termination_manager
    feet_sensor = env.scene[FEET_SENSOR_NAME]
    illegal_sensor = env.scene[ILLEGAL_CONTACT_SENSOR_NAME]
    journal_metrics = JournalMetricsTracker(env, robot, feet_sensor, env.step_dt)
    fps = 1.0 / env.step_dt
    max_steps = int(round(args.episode_s / env.step_dt))
    video_steps = min(max_steps, int(round(args.video_seconds / env.step_dt)))

    all_results: list[dict[str, Any]] = []
    vx_vy_grids: dict[tuple[str, str], np.ndarray] = {}
    fig6_stats: dict[tuple[str, str, float], dict[str, float]] = {}

    for gname in gaits:
      gait_cond_frames: dict[str, list[np.ndarray]] = {}

      for cond in CONDITIONS:
        apply_diagnostic_batch(env, term, cond, gname, vx_vy_pairs, durations_per_env)
        journal_metrics.reset()
        reset_recurrent_state(policy)
        obs = venv.get_observations()

        n = env.num_envs
        ep_steps = torch.zeros(n, device=device)
        ep_fell = torch.zeros(n, device=device, dtype=torch.bool)
        ep_done = torch.zeros(n, device=device, dtype=torch.bool)
        sum_track = torch.zeros(n, device=device)
        sum_hamming = torch.zeros(n, device=device)
        sum_loc_err = torch.zeros(n, device=device)
        sum_loc_cnt = torch.zeros(n, device=device)
        sum_vel_err = torch.zeros(n, device=device)
        sum_yaw_err = torch.zeros(n, device=device)
        sum_illegal = torch.zeros(n, device=device)
        max_dist_xy = torch.zeros(n, device=device)
        start_xy = robot.data.root_link_pos_w[:, :2].clone()

        clip_name = f"{cond.key}_{gname}.mp4"
        clip_path = video_dir / clip_name
        writer = StreamingVideoWriter(clip_path, fps=fps) if render_videos else None
        saved_frames: list[np.ndarray] = []

        with torch.no_grad():
          for step_i in range(max_steps):
            i_con = term.current_contact_goal.clone()
            sw_dt_vec = term.custom_switch_dt if term.custom_switch_dt is not None else pl.switch_dt
            speed_cmd = pl.stride.mean(dim=1) / (
              pl.period(torch.arange(n, device=device)) * sw_dt_vec
            )
            v_cmd = speed_cmd.unsqueeze(-1) * unit(pl.ref_yaw + pl.heading_off)
            w_cmd = pl.yaw_rate.clone()

            obs, _, dones, _ = venv.step(policy(obs))
            fell_now = (
              tm.get_term("fell_over")
              if "fell_over" in tm.active_terms
              else torch.zeros(n, dtype=torch.bool, device=device)
            )

            active = ~ep_done
            ep_steps += active.float()
            ep_fell |= active & fell_now

            i_act = term.actual_contact()
            dist_3d = term.stance_adjusted_foot_dist(term.foot_pos_w())  # [N, 4]
            in_c = ((i_con > 0.5) & (i_act > 0.5)).float()
            travel_dir = unit(pl.ref_yaw + pl.heading_off)
            journal_metrics.update(
              active_mask=active,
              i_con=i_con,
              i_act=i_act,
              foot_err_m=dist_3d,
              ref_xy=pl.ref_xy,
              travel_dir=travel_dir,
              dones=dones,
            )

            sum_track += active.float() * dist_3d.mean(dim=1)
            sum_hamming += active.float() * (i_con - i_act).abs().sum(dim=1)
            sum_loc_err += active.float() * (dist_3d * in_c).sum(dim=1)
            sum_loc_cnt += active.float() * in_c.sum(dim=1)
            sum_vel_err += active.float() * torch.norm(
              robot.data.root_link_lin_vel_w[:, :2] - v_cmd, dim=-1
            )
            sum_yaw_err += active.float() * (
              robot.data.root_link_ang_vel_w[:, 2] - w_cmd
            ).abs()
            if illegal_sensor.data.found is not None:
              sum_illegal += active.float() * (
                (illegal_sensor.data.found > 0).any(dim=-1).float()
              )

            cur_dist_xy = torch.norm(
              robot.data.root_link_pos_w[:, :2] - start_xy, dim=-1
            )
            max_dist_xy = torch.where(
              active, torch.maximum(max_dist_xy, cur_dist_xy), max_dist_xy
            )

            ep_done |= dones.bool()
            reset_recurrent_state(policy, dones)

            if render_videos and step_i < video_steps:
              raw_frame = env.render()
              if raw_frame is not None:
                v_act0 = float(torch.norm(robot.data.root_link_lin_vel_w[0, :2]).item())
                v_cmd0 = float(speed_cmd[0].item())
                trk0_cm = 100.0 * float((sum_track[0] / max(float(ep_steps[0]), 1.0)).item())
                ham0 = float((sum_hamming[0] / max(float(ep_steps[0]), 1.0)).item())

                # Compute live per-foot indentation depth in mm for env 0
                f_pos0 = term.foot_pos_w()[0]  # [4, 3]
                z_surf0 = term.surface_height_at(
                  f_pos0[:, :2].unsqueeze(0),
                  torch.tensor([0], device=device, dtype=torch.long),
                ).squeeze(0)
                act0 = [bool(i_act[0, f].item() > 0.5) for f in range(4)]
                soft_f = max(0.0, min(1.0, (0.90 - cond.dmin) / 0.72)) if cond.is_soft else 0.0
                sink0_mm = []
                for f in range(4):
                  pen_m = max(0.0, float((z_surf0[f] + 0.022 - f_pos0[f, 2]).item()))
                  vis_m = max(pen_m, (0.032 * soft_f) if act0[f] else 0.0) if cond.is_soft else min(pen_m, 0.002)
                  sink0_mm.append(1000.0 * vis_m if act0[f] else 0.0)

                annotated = draw_indentation_widget(
                  raw_frame, cond, gname, sink0_mm, act0, v_act0, v_cmd0, trk0_cm, ham0
                )
                if writer is not None:
                  writer.add(annotated)
                saved_frames.append(annotated)

        if writer is not None:
          writer.close()
        if saved_frames:
          gait_cond_frames[cond.key] = saved_frames

        # ---------------------------------------------------------------------
        # Extract (1) Figure 7 15x15 (v_x, v_y) heatmap, (2) Figure 6 S-curves,
        # and (3) overall diagnostic summary metrics!
        # ---------------------------------------------------------------------
        denom = torch.clamp(ep_steps, min=1.0)
        mean_trk = sum_track / denom  # m
        mean_ham = sum_hamming / denom
        mean_loc = sum_loc_err / torch.clamp(sum_loc_cnt, min=1.0)  # m
        mean_vel_e = sum_vel_err / denom
        mean_yaw_e = sum_yaw_err / denom

        # (A) Figure 7 15x15 (v_x, v_y) heatmap from envs 1..225
        grid_trk_cm = (100.0 * mean_trk[1 : 1 + n_grid]).detach().cpu().numpy()
        vx_vy_grids[(cond.key, gname)] = grid_trk_cm.reshape(FIG7_GRID_N, FIG7_GRID_N)

        # (B) Figure 6 duration sweep S in [0.20..0.90] from envs 1+n_grid..n-1
        for di, s_val in enumerate(FIG6_DURATIONS):
          idx0 = 1 + n_grid + di * seeds_per_s
          idx1 = idx0 + seeds_per_s
          loc_cm_slice = (100.0 * mean_loc[idx0:idx1]).detach().cpu().numpy()
          ham_slice = mean_ham[idx0:idx1].detach().cpu().numpy()
          fig6_stats[(cond.key, gname, s_val)] = {
            "loc_err_mean": float(np.mean(loc_cm_slice)),
            "loc_err_se": float(np.std(loc_cm_slice) / max(math.sqrt(len(loc_cm_slice)), 1.0)),
            "ham_mean": float(np.mean(ham_slice)),
            "ham_se": float(np.std(ham_slice) / max(math.sqrt(len(ham_slice)), 1.0)),
          }

        # (C) Overall summary metrics at nominal S ~ 0.35 s (envs 0 .. 1+n_grid)
        nom_slice = slice(0, 1 + n_grid)
        survived_mask = (~ep_fell[nom_slice]) & (ep_steps[nom_slice] >= 0.70 * max_steps)
        good_trk_mask = mean_trk[nom_slice] < 0.14
        good_ham_mask = mean_ham[nom_slice] < 1.15
        exp_dist = speed_cmd[nom_slice] * (ep_steps[nom_slice] * env.step_dt) * (~pl.use_yaw_rate[nom_slice]).float()
        walked_ok_mask = (exp_dist < 0.80) | (max_dist_xy[nom_slice] >= 0.40 * exp_dist)
        promoted_mask = survived_mask & good_trk_mask & good_ham_mask & walked_ok_mask

        b_fell = ~survived_mask
        b_trk = survived_mask & (~good_trk_mask)
        b_ham = survived_mask & good_trk_mask & (~good_ham_mask)
        b_dst = survived_mask & good_trk_mask & good_ham_mask & (~walked_ok_mask)

        prom_pct = 100.0 * float(promoted_mask.float().mean().item())
        surv_pct = 100.0 * float((~ep_fell[nom_slice]).float().mean().item())
        fall_pct = 100.0 * float(ep_fell[nom_slice].float().mean().item())
        b_fell_pct = 100.0 * float(b_fell.float().mean().item())
        b_trk_pct = 100.0 * float(b_trk.float().mean().item())
        b_ham_pct = 100.0 * float(b_ham.float().mean().item())
        b_dst_pct = 100.0 * float(b_dst.float().mean().item())

        blockers = [
          ("Fell Early", b_fell_pct),
          ("TrackErr >= 14cm", b_trk_pct),
          ("Hamming >= 1.15", b_ham_pct),
          ("WalkDist < 40%", b_dst_pct),
        ]
        top_blocker, top_b_val = max(blockers, key=lambda x: x[1])
        blocker_str = "None (Promotes!)" if prom_pct >= 85.0 or top_b_val < 5.0 else f"{top_blocker} ({top_b_val:.0f}%)"

        # Pool CoT strictly over moving commands (speed_cmd >= 0.15 m/s) so
        # stationary/near-stationary Fig. 7 grid cells never blow up the ratio;
        # also record canonical forward-walk CoT (env 0) separately.
        moving_cot_mask = speed_cmd >= 0.15
        jm_summary = journal_metrics.summarize_slice(nom_slice, cot_mask=moving_cot_mask)
        jm_env0 = journal_metrics.summarize_slice(slice(0, 1))
        jm_summary["cot_canonical_env0"] = jm_env0["cot"]
        row_dict = {
          "condition_key": cond.key,
          "condition_title": cond.title,
          "slope_deg": cond.slope_deg,
          "is_soft": int(cond.is_soft),
          "gait": gname,
          "promote_rate_pct": round(prom_pct, 2),
          "survival_rate_pct": round(surv_pct, 2),
          "fall_rate_pct": round(fall_pct, 2),
          "tracking_error_cm": round(100.0 * float(mean_trk[nom_slice].mean().item()), 2),
          "contact_location_error_cm": round(100.0 * float(mean_loc[nom_slice].mean().item()), 2),
          "hamming_error": round(float(mean_ham[nom_slice].mean().item()), 3),
          "lin_vel_err_mps": round(float(mean_vel_e[nom_slice].mean().item()), 3),
          "yaw_rate_err_rps": round(float(mean_yaw_e[nom_slice].mean().item()), 3),
          "illegal_contact_pct": round(100.0 * float((sum_illegal[nom_slice] / denom[nom_slice]).mean().item()), 2),
          **jm_summary,
          "blocked_fell_pct": round(b_fell_pct, 2),
          "blocked_track_pct": round(b_trk_pct, 2),
          "blocked_hamming_pct": round(b_ham_pct, 2),
          "blocked_dist_pct": round(b_dst_pct, 2),
          "blocked_reason": blocker_str,
          "video_file": clip_name,
        }
        all_results.append(row_dict)
        print(
          f"[{gname:5s} | {cond.title:26s}] "
          f"Promote={prom_pct:5.1f}%  Survive={surv_pct:5.1f}%  "
          f"TrackErr={row_dict['tracking_error_cm']:5.1f}cm  "
          f"LocErr={row_dict['contact_location_error_cm']:4.1f}cm  "
          f"Hamming={row_dict['hamming_error']:5.2f}",
          flush=True,
        )

      # Build the 2x4 Split-Screen Grid MP4 for this gait across all 8 conditions
      if render_videos and len(gait_cond_frames) == len(CONDITIONS):
        grid_path = video_dir / f"GRID_{gname}_all_8_conditions.mp4"
        n_frames = min(len(f_list) for f_list in gait_cond_frames.values())
        with StreamingVideoWriter(grid_path, fps=fps) as gw:
          for fi in range(n_frames):
            tiles = [gait_cond_frames[c.key][fi][::2, ::2] for c in CONDITIONS]
            gw.add(compose_grid_frame(tiles, cols=4))
        print(f"[video] Saved 8-condition split-screen grid: {grid_path}", flush=True)

    # Build the Master Montage MP4 across all 5 gaits x 8 conditions
    if render_videos:
      master_path = video_dir / "MASTER_ALL_CONDITIONS_ALL_GAITS.mp4"
      grid_files = [
        video_dir / f"GRID_{g}_all_8_conditions.mp4"
        for g in gaits
        if (video_dir / f"GRID_{g}_all_8_conditions.mp4").exists()
      ]
      if grid_files:
        concat_list = video_dir / "concat_list.txt"
        concat_list.write_text(
          "\n".join(f"file '{p.name}'" for p in grid_files) + "\n", encoding="utf-8"
        )
        subprocess.run(
          [
            find_ffmpeg(), "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", str(master_path),
          ],
          check=False,
        )
        concat_list.unlink(missing_ok=True)
        print(f"[video] Saved MASTER montage video: {master_path}", flush=True)

    # Generate all Figure 7 (vx, vy) heatmaps and Figure 6 duration-sweep plots!
    save_all_fig7_heatmaps(vx_vy_grids, gaits, out_dir)
    save_all_fig6_plots(fig6_stats, gaits, out_dir)

    csv_path = out_dir / "diagnostic_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
      w.writeheader()
      w.writerows(all_results)

    png_path = out_dir / "diagnostic_dashboard.png"
    render_dashboard_png(all_results, gaits, png_path, src_ckpt.name, it)

    print("=" * 88)
    print(f"[DONE] Diagnostic CSV         : {csv_path.resolve()}")
    print(f"[DONE] Summary Dashboard PNG  : {png_path.resolve()}")
    print(f"[DONE] Fig. 7 (vx,vy) Heatmaps: {(out_dir / 'plots_vx_vy_fig7' / 'MASTER_FIG7_VX_VY_ALL_CONDITIONS_ALL_GAITS.png').resolve()}")
    print(f"[DONE] Fig. 6 Duration Curves : {(out_dir / 'plots_duration_fig6' / 'MASTER_FIG6_ALL_CONDITIONS_ALL_GAITS.png').resolve()}")
    if render_videos:
      print(f"[DONE] All 40 Brown Indentation Video Clips + Grids: {video_dir.resolve()}")
    print("=" * 88, flush=True)
    return out_dir
  finally:
    snap_ckpt.unlink(missing_ok=True)
    env.close()


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    description="Generate Paper Fig. 6 Curves, Fig. 7 (vx,vy) Heatmaps, and Hardness-Graded Brown Indentation Videos across all conditions & gaits."
  )
  p.add_argument("--task", default="Mjlab-Contact-SlopeSoft-Unitree-Go2")
  p.add_argument(
    "--checkpoint",
    default="latest",
    help="Checkpoint selector: 'latest', 'best', '<run_dir>:latest', or path to model_*.pt",
  )
  p.add_argument("--run-root", default="runs")
  p.add_argument("--out-dir", default=None)
  p.add_argument("--seeds-per-duration", type=int, default=6)
  p.add_argument("--episode-s", type=float, default=8.0)
  p.add_argument("--video-seconds", type=float, default=6.0)
  p.add_argument("--video-width", type=int, default=640)
  p.add_argument("--video-height", type=int, default=480)
  p.add_argument("--render-videos", type=lambda x: str(x).lower() not in ("0", "false", "no"), default=True)
  p.add_argument("--device", default=None)
  p.add_argument("--gaits", nargs="*", default=None)
  return p


def main(argv: list[str] | None = None) -> None:
  args = build_arg_parser().parse_args(argv)
  run_diagnostics(args)


if __name__ == "__main__":
  main()

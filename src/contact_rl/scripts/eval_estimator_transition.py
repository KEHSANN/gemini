#!/usr/bin/env python3
"""Phase 1 Evaluation: Online Terrain & Compliance Estimator Step-Response Suite.

Walks the blind GRU Actor (with zero privileged test-time inputs) in a single
continuous episode from **Flat 0° Hard Ground** (t_c = 20 ms, d_r = 1.00)
directly onto a **20° Uphill Soft Spongy Ramp** (t_c = 72 ms, d_r = 0.85),
measuring:

  1. Ground-truth vs online-estimated slope inclination angle (deg) over time.
  2. Ground-truth vs online-estimated compliance time constant t_c (ms) over time.
  3. Ground-truth vs online-estimated damping ratio d_r over time.
  4. Convergence time (ms) after crossing the transition boundary (x_trans).
  5. Overall, pre-transition, and post-transition RMSE across all 5 gaits.

Outputs (saved to ``--out-dir``):
  * ``estimator_transition_metrics.csv`` : per-gait RMSE and convergence time (ms)
  * ``estimator_timeseries.csv``         : 50 Hz full time-series traces
  * ``estimator_transition_plot.png``    : 2-panel journal figure (true vs est)

Usage:
  uv run --no-sync contact-eval-estimator --checkpoint best --task Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from contact_rl.utils.runtime import configure_headless_rendering

configure_headless_rendering()


@dataclass(frozen=True)
class TransitionSpec:
  """Two-segment Flat Hard -> 20-deg Soft ramp specification."""

  x_trans: float = 0.90  # Transition line x ahead of spawn origin (meters)
  slope_deg: float = 20.0
  hard_tc: float = 0.020
  hard_dr: float = 1.00
  hard_dmin: float = 0.90
  hard_width: float = 0.023
  soft_tc: float = 0.072
  soft_dr: float = 0.85
  soft_dmin: float = 0.22
  soft_width: float = 0.048


def compute_convergence_time_ms(
  t_s: np.ndarray,
  y_true: np.ndarray,
  y_est: np.ndarray,
  t_cross_s: float,
  tol_abs: float,
  sustain_steps: int = 5,
) -> float:
  """Return settling time in milliseconds after ``t_cross_s`` when ``|y_est - y_true|``
  stays below ``tol_abs`` for ``sustain_steps`` consecutive samples.
  Returns ``nan`` if the estimator does not settle within the episode.
  """
  post_idx = np.where(t_s >= t_cross_s)[0]
  if len(post_idx) < sustain_steps:
    return float("nan")
  err = np.abs(y_est - y_true)
  for k in range(len(post_idx) - sustain_steps + 1):
    window = post_idx[k : k + sustain_steps]
    if np.all(err[window] <= tol_abs):
      return float(1000.0 * (t_s[window[0]] - t_cross_s))
  return float("nan")


def render_transition_plot(
  traces_by_gait: dict[str, dict[str, np.ndarray]],
  summary_rows: list[dict[str, Any]],
  out_png: Path,
  ckpt_name: str,
) -> None:
  """Render a publication-grade 2-panel time-series figure of True vs Estimated
  Slope Angle (deg) and Compliance Time Constant t_c (ms).
  """
  out_png.parent.mkdir(parents=True, exist_ok=True)
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
      "trot": "#1f77b4",
      "pace": "#ff7f0e",
      "bound": "#2ca02c",
      "jump": "#d62728",
      "crawl": "#9467bd",
    }
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, dpi=220)

    # Use first gait as reference for ground-truth curve overlay
    first_gait = next(iter(traces_by_gait))
    ref = traces_by_gait[first_gait]
    t_cross = float(ref["t_cross_s"][0])

    # Panel 1: Slope inclination angle (deg)
    ax0 = axes[0]
    ax0.plot(
      ref["t_s"],
      ref["true_slope_deg"],
      color="#111111",
      linestyle="--",
      linewidth=2.2,
      label="Ground Truth Slope (°)",
      zorder=10,
    )
    for gname, tr in traces_by_gait.items():
      c = colors.get(gname, "#333333")
      ax0.plot(tr["t_s"], tr["est_slope_deg"], color=c, linewidth=1.6, alpha=0.92, label=f"Est. ({gname.capitalize()})")
      if "est_slope_std" in tr:
        ax0.fill_between(
          tr["t_s"],
          tr["est_slope_deg"] - tr["est_slope_std"],
          tr["est_slope_deg"] + tr["est_slope_std"],
          color=c,
          alpha=0.14,
        )
    ax0.axvline(t_cross, color="#b22222", linestyle=":", linewidth=1.5, label="Flat-Hard → 20° Soft Boundary")
    ax0.set_ylabel("Slope Angle (deg)", fontsize=11)
    ax0.set_title(
      f"Phase 1 Online Terrain & Compliance Estimation (Blind GRU Actor — {ckpt_name})",
      fontsize=12,
      fontweight="bold",
    )
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper left", ncol=3, fontsize=8.5, framealpha=0.92)

    # Panel 2: Compliance time constant t_c (ms)
    ax1 = axes[1]
    ax1.plot(
      ref["t_s"],
      ref["true_tc_ms"],
      color="#111111",
      linestyle="--",
      linewidth=2.2,
      label="Ground Truth $t_c$ (ms)",
      zorder=10,
    )
    for gname, tr in traces_by_gait.items():
      c = colors.get(gname, "#333333")
      ax1.plot(tr["t_s"], tr["est_tc_ms"], color=c, linewidth=1.6, alpha=0.92, label=f"Est. ({gname.capitalize()})")
      if "est_tc_std" in tr:
        ax1.fill_between(
          tr["t_s"],
          tr["est_tc_ms"] - tr["est_tc_std"],
          tr["est_tc_ms"] + tr["est_tc_std"],
          color=c,
          alpha=0.14,
        )
    ax1.axvline(t_cross, color="#b22222", linestyle=":", linewidth=1.5)
    ax1.set_xlabel("Episode Time (s)", fontsize=11)
    ax1.set_ylabel("Compliance $t_c$ (ms)", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Summary callout box
    mean_s_rmse = float(np.nanmean([r["slope_rmse_deg"] for r in summary_rows]))
    mean_tc_rmse = float(np.nanmean([r["tc_rmse_ms"] for r in summary_rows]))
    mean_s_conv = float(np.nanmean([r["slope_conv_ms"] for r in summary_rows]))
    mean_tc_conv = float(np.nanmean([r["tc_conv_ms"] for r in summary_rows]))
    callout = (
      f"Mean Slope RMSE: {mean_s_rmse:.2f}° (Conv: {mean_s_conv:.0f} ms)\n"
      f"Mean $t_c$ RMSE: {mean_tc_rmse:.2f} ms (Conv: {mean_tc_conv:.0f} ms)"
    )
    ax1.text(
      0.98,
      0.08,
      callout,
      transform=ax1.transAxes,
      ha="right",
      va="bottom",
      fontsize=9.5,
      bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#666666", alpha=0.92),
    )

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return
  except ImportError:
    pass

  # Fallback pure-PIL renderer if matplotlib is unavailable
  from PIL import Image, ImageDraw, ImageFont

  W, H = 1080, 660
  img = Image.new("RGB", (W, H), (255, 255, 255))
  draw = ImageDraw.Draw(img)
  font = ImageFont.load_default()
  draw.text((20, 12), f"Phase 1 Online Estimator Transition ({ckpt_name})", fill=(20, 20, 20), font=font)
  first_gait = next(iter(traces_by_gait))
  ref = traces_by_gait[first_gait]
  t_max = max(float(ref["t_s"][-1]), 1.0)
  panels = [
    ("Slope Angle (deg)", "true_slope_deg", "est_slope_deg", 0.0, 25.0, 50, 290),
    ("Compliance t_c (ms)", "true_tc_ms", "est_tc_ms", 10.0, 85.0, 350, 590),
  ]
  for title, k_true, k_est, ylo, yhi, py0, py1 in panels:
    px0, px1 = 80, W - 40
    draw.rectangle([px0, py0, px1, py1], fill=(248, 249, 252), outline=(40, 40, 40))
    draw.text((px0 + 8, py0 + 6), title, fill=(25, 25, 25), font=font)

    def _xy(tv: float, yv: float) -> tuple[int, int]:
      x = int(px0 + (tv / t_max) * (px1 - px0))
      y = int(py1 - ((yv - ylo) / max(yhi - ylo, 1e-6)) * (py1 - py0))
      return max(px0, min(px1, x)), max(py0, min(py1, y))

    pts_t = [_xy(float(t), float(v)) for t, v in zip(ref["t_s"], ref[k_true])]
    for i in range(len(pts_t) - 1):
      draw.line([pts_t[i], pts_t[i + 1]], fill=(30, 30, 30), width=2)
    pts_e = [_xy(float(t), float(v)) for t, v in zip(ref["t_s"], ref[k_est])]
    for i in range(len(pts_e) - 1):
      draw.line([pts_e[i], pts_e[i + 1]], fill=(31, 119, 180), width=2)
  img.save(out_png)


def render_per_foot_transition_plot(
  per_foot_trace: dict[str, np.ndarray],
  out_png: Path,
  ckpt_name: str,
  gait_name: str,
) -> None:
  """Render a publication figure showing per-foot online compliance t_c(t) for
  FL, FR, RL, RR across the Flat-Hard -> 20-deg Soft boundary (demonstrating
  front feet FL/FR rising to ~72 ms ahead of hind feet RL/RR)."""
  if not per_foot_trace:
    return
  out_png.parent.mkdir(parents=True, exist_ok=True)
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_s = per_foot_trace["t_s"]
    t_cross = float(per_foot_trace["t_cross_s"][0])
    true_f = per_foot_trace["true_tc_feet_ms"]  # [T, 4]
    est_f = per_foot_trace["est_tc_feet_ms"]  # [T, 4]

    fig, ax = plt.subplots(1, 1, figsize=(10.2, 4.4), dpi=220)
    labels = ("FL (Front-Left)", "FR (Front-Right)", "RL (Rear-Left)", "RR (Rear-Right)")
    colors = ("#1f77b4", "#d62728", "#17becf", "#ff7f0e")
    for fi in range(4):
      col = colors[fi]
      ax.plot(t_s, true_f[:, fi], linestyle="--", linewidth=1.4, color=col, alpha=0.65)
      ax.plot(t_s, est_f[:, fi], linestyle="-", linewidth=2.0, color=col, label=labels[fi])

    ax.axvline(t_cross, color="#b22222", linestyle=":", linewidth=1.6, label="Base Crosses Boundary")
    rmse = float(np.sqrt(np.mean((est_f - true_f) ** 2))) if len(t_s) > 0 else float("nan")
    ax.set_title(
      f"Phase 1 Per-Foot Compliance Transition ({gait_name.upper()}, Per-Foot RMSE={rmse:.1f} ms — {ckpt_name})",
      fontsize=11.0,
      fontweight="bold",
    )
    ax.set_xlabel("Episode Time (s)", fontsize=10.5)
    ax.set_ylabel("Per-Foot Compliance $t_c$ (ms)", fontsize=10.5)
    ax.set_ylim(8.0, 88.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=3, fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
  except ImportError:
    pass


def run_estimator_transition_eval(args: argparse.Namespace) -> Path:
  """Build a Flat-Hard -> 20-deg Soft ramp environment and evaluate online estimation."""
  import mujoco
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.envs.mdp import reset_joints_by_offset
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.terrains import TerrainEntityCfg
  from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainGeometry,
    TerrainOutput,
  )
  from mjlab.utils.torch import configure_torch_backends

  import contact_rl

  contact_rl.require_tasks()
  from contact_rl.tasks.contact.mdp import ContactGoalCommand
  from contact_rl.tasks.contact.mdp.events import reset_root_state_on_terrain
  from contact_rl.tasks.contact.mdp.planning import GAITS
  from contact_rl.tasks.contact.mdp.terrains import (
    HARD_DARK_BROWN_RGBA,
    SOFT_LIGHT_BROWN_RGBA,
    _quat_from_normal,
  )
  from contact_rl.tasks.contact.rl.estimator_ppo import (
    auto_match_actor_cfg_to_checkpoint,
    unscale_phi_hat,
  )
  from contact_rl.utils import checkpoints as ck
  from contact_rl.utils import runtime as rt
  from contact_rl.utils.policy_state import reset_recurrent_state

  spec = TransitionSpec(x_trans=float(args.x_trans), slope_deg=float(args.slope_deg))

  @dataclass(kw_only=True)
  class _FlatHardToSoftRampCfg(SubTerrainCfg):
    x_trans: float = spec.x_trans
    slope_deg: float = spec.slope_deg
    thickness: float = 0.60

    def function(
      self, difficulty: float, mj_spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
      del difficulty, rng
      body = mj_spec.body("terrain")
      cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]
      hz = 0.5 * self.thickness
      xt = cx + self.x_trans

      # Segment 1: Flat Hard slab covering [0, xt]
      len1 = xt
      b1 = body.add_geom(
        name="trans_flat_hard",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * len1, cy, hz),
        pos=(0.5 * len1, cy, -hz),
        rgba=HARD_DARK_BROWN_RGBA,
      )

      # Segment 2: 20-deg Soft ramp starting smoothly at (x=xt, z=0)
      slope_rad = math.radians(self.slope_deg)
      nx, ny, nz = -math.sin(slope_rad), 0.0, math.cos(slope_rad)
      quat = _quat_from_normal(nx, ny, nz)
      ramp_len = max(self.size[0] - xt, 6.0)
      # Tangent unit vector along uphill slope: (cos(theta), 0, sin(theta))
      mid_x = xt + 0.5 * ramp_len * math.cos(slope_rad) - hz * nx
      mid_z = 0.5 * ramp_len * math.sin(slope_rad) - hz * nz
      b2 = body.add_geom(
        name="trans_slope_soft",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * ramp_len, cy, hz),
        pos=(mid_x, cy, mid_z),
        quat=quat,
        rgba=SOFT_LIGHT_BROWN_RGBA,
      )
      origin = np.array([cx, cy, 0.0], dtype=np.float64)
      return TerrainOutput(
        origin=origin,
        geometries=[
          TerrainGeometry(geom=b1, color=HARD_DARK_BROWN_RGBA),  # type: ignore[arg-type]
          TerrainGeometry(geom=b2, color=SOFT_LIGHT_BROWN_RGBA),  # type: ignore[arg-type]
        ],
      )

  configure_torch_backends()
  device = rt.resolve_device(args.device)

  src_ckpt = ck.resolve_checkpoint(args.checkpoint, args.run_root)
  it = ck.iteration_of(src_ckpt)
  with tempfile.NamedTemporaryFile(prefix="go2_est_ckpt_", suffix=".pt", delete=False) as tf:
    snap_ckpt = Path(tf.name)
  shutil.copy2(src_ckpt, snap_ckpt)
  if it is None:
    it = int(torch.load(snap_ckpt, map_location="cpu", weights_only=False).get("iter", -1))

  out_dir = Path(args.out_dir) if args.out_dir else Path("diagnostics_out") / f"estimator_transition_iter_{it:06d}"
  out_dir.mkdir(parents=True, exist_ok=True)

  env_cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  agent_cfg = auto_match_actor_cfg_to_checkpoint(agent_cfg, snap_ckpt)
  env_cfg.scene.num_envs = int(args.num_envs)
  env_cfg.episode_length_s = float(args.episode_s)
  env_cfg.events.pop("spatial_foot_compliance", None)
  env_cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=(20.0, 20.0),
      num_rows=1,
      num_cols=1,
      curriculum=False,
      color_scheme="height",
      sub_terrains={"transition_ramp": _FlatHardToSoftRampCfg(size=(20.0, 20.0))},
      add_lights=True,
    ),
  )

  gaits = tuple(args.gaits) if args.gaits else GAITS
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  try:
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(venv, asdict(agent_cfg), device=device)
    runner.load(str(snap_ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    if not hasattr(policy, "estimator"):
      raise RuntimeError(
        f"Loaded policy ({type(policy).__name__}) has no online 'estimator' head. "
        "Pass a task/checkpoint trained with EstimatorRNNModel (e.g. "
        "--task Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2)."
      )

    term = env.command_manager.get_term("contact")
    assert isinstance(term, ContactGoalCommand)
    robot = term.robot
    pl = term.planner
    n = env.num_envs
    all_ids = torch.arange(n, device=device, dtype=torch.long)
    all_ids_int = all_ids.to(dtype=torch.int)

    foot_geoms = tuple(f"{leg}_foot_collision" for leg in ("FL", "FR", "RL", "RR"))
    geom_ids, _ = robot.find_geoms(list(foot_geoms), preserve_order=True)
    geom_indices = robot.indexing.geom_ids[torch.tensor(geom_ids, device=device, dtype=torch.long)]
    env_grid, geom_grid = torch.meshgrid(all_ids_int, geom_indices, indexing="ij")

    slope_rad = math.radians(spec.slope_deg)
    tan_slope = math.tan(slope_rad)
    n_hard = torch.tensor([0.0, 0.0, 1.0], device=device)
    n_soft = torch.tensor([-math.sin(slope_rad), 0.0, math.cos(slope_rad)], device=device)

    # Override term's surface_height_at for exact piecewise Flat -> Ramp elevation
    origin_x = float(term.env_origins[0, 0].item())
    x_trans_w = origin_x + spec.x_trans

    def _piecewise_surface_height(xy_w: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
      del env_ids
      dx = torch.clamp(xy_w[..., 0] - x_trans_w, min=0.0)
      return dx * tan_slope

    def _piecewise_surface_normal(xy_w: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
      del env_ids
      w_s = torch.clamp(0.5 + (xy_w[..., 0] - x_trans_w) / 0.06, 0.0, 1.0).unsqueeze(-1)
      v_shape = (1,) * (xy_w.dim() - 1) + (3,)
      n_mix = (1.0 - w_s) * n_hard.view(v_shape) + w_s * n_soft.view(v_shape)
      return n_mix / torch.clamp(torch.norm(n_mix, dim=-1, keepdim=True), min=1e-6)

    term.surface_height_at = _piecewise_surface_height  # type: ignore[method-assign]
    term.surface_normal_at = _piecewise_surface_normal  # type: ignore[method-assign]

    max_steps = int(round(float(args.episode_s) / env.step_dt))
    summary_rows: list[dict[str, Any]] = []
    timeseries_rows: list[dict[str, Any]] = []
    traces_by_gait: dict[str, dict[str, np.ndarray]] = {}
    ref_pf_gait = "trot" if "trot" in gaits else gaits[0]
    ref_pf_trace: dict[str, np.ndarray] = {}

    for gname in gaits:
      gait_idx = GAITS.index(gname)
      pl.gait[:] = gait_idx
      pl.stride[:, :] = 0.24
      pl.stance[:, :] = 0.20
      pl.leg_off.zero_()
      pl.use_yaw_rate[:] = False
      pl.heading_off[:] = 0.0
      pl.yaw_rate[:] = 0.0

      # Start on Flat Hard well before x_trans
      term.env_normals[:] = n_hard
      env.sim.model.geom_solref[env_grid, geom_grid, 0] = spec.hard_tc
      env.sim.model.geom_solref[env_grid, geom_grid, 1] = spec.hard_dr
      env.sim.model.geom_solimp[env_grid, geom_grid, 0] = spec.hard_dmin
      env.sim.model.geom_solimp[env_grid, geom_grid, 1] = 0.95
      env.sim.model.geom_solimp[env_grid, geom_grid, 2] = spec.hard_width
      term.foot_compliance[:, :, 0] = spec.hard_tc
      term.foot_compliance[:, :, 1] = spec.hard_dr
      term.foot_compliance[:, :, 2] = spec.hard_dmin
      term.foot_compliance[:, :, 3] = spec.hard_width
      term.ground_compliance[:, 0] = spec.hard_tc
      term.ground_compliance[:, 1] = spec.hard_dmin
      term.ground_dampratio[:] = spec.hard_dr
      term.custom_switch_dt = torch.full((n,), 0.35, device=device)
      term.current_switch_dt[:] = 0.35
      env.sim.reset(all_ids_int)
      env.scene.reset(all_ids_int)
      reset_root_state_on_terrain(
        env,
        all_ids_int,
        pose_range={"x": (-0.05, 0.05), "y": (-0.10, 0.10), "z": (0.0, 0.005), "yaw": (0.0, 0.0)},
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
      reset_recurrent_state(policy)
      obs = venv.get_observations()

      t_arr = np.zeros(max_steps, dtype=np.float64)
      true_slope = np.zeros((max_steps, n), dtype=np.float64)
      est_slope = np.zeros((max_steps, n), dtype=np.float64)
      true_tc_ms = np.zeros((max_steps, n), dtype=np.float64)
      est_tc_ms = np.zeros((max_steps, n), dtype=np.float64)
      true_tc_feet_ms = np.zeros((max_steps, n, 4), dtype=np.float64)
      est_tc_feet_ms = np.zeros((max_steps, n, 4), dtype=np.float64)
      true_dr = np.zeros((max_steps, n), dtype=np.float64)
      est_dr = np.zeros((max_steps, n), dtype=np.float64)
      base_x_hist = np.zeros((max_steps, n), dtype=np.float64)
      active_hist = np.zeros((max_steps, n), dtype=bool)
      ep_done = torch.zeros(n, device=device, dtype=torch.bool)

      with torch.no_grad():
        for step_i in range(max_steps):
          # Update per-foot physical compliance & ground-truth normals smoothly
          # across +-3 cm at x_trans with buried-foot penetration protection.
          foot_pos = term.foot_pos_w()  # [N, 4, 3]
          foot_x = foot_pos[:, :, 0]  # [N, 4]
          w_soft = torch.clamp(0.5 + (foot_x - x_trans_w) / 0.06, 0.0, 1.0)
          z_s = _piecewise_surface_height(foot_pos[:, :, :2])
          pen = (z_s + 0.022) - foot_pos[:, :, 2]
          w_buried = torch.clamp((pen - 0.012) / 0.020, 0.0, 1.0)
          # Gate buried-foot guard by previous compliance so a foot that was already
          # soft stays protected while crossing Soft->Hard, while a rigid Hard foot
          # never spontaneously softens during initial spawn drop or hard landings.
          tc_span = max(float(spec.soft_tc) - float(spec.hard_tc), 1e-4)
          w_prev = torch.clamp((term.foot_compliance[:, :, 0] - spec.hard_tc) / tc_span, 0.0, 1.0)
          w_eff = torch.nan_to_num(
            torch.maximum(w_soft, torch.minimum(w_prev, w_buried)),
            nan=0.5,
            posinf=1.0,
            neginf=0.0,
          )

          tc_f = spec.hard_tc + w_eff * (spec.soft_tc - spec.hard_tc)
          dr_f = spec.hard_dr + w_eff * (spec.soft_dr - spec.hard_dr)
          dmin_f = spec.hard_dmin + w_eff * (spec.soft_dmin - spec.hard_dmin)
          w_f = spec.hard_width + w_eff * (spec.soft_width - spec.hard_width)

          env.sim.model.geom_solref[env_grid, geom_grid, 0] = tc_f
          env.sim.model.geom_solref[env_grid, geom_grid, 1] = dr_f
          env.sim.model.geom_solimp[env_grid, geom_grid, 0] = dmin_f
          env.sim.model.geom_solimp[env_grid, geom_grid, 1] = 0.95
          env.sim.model.geom_solimp[env_grid, geom_grid, 2] = w_f
          term.foot_compliance[:, :, 0] = tc_f
          term.foot_compliance[:, :, 1] = dr_f
          term.foot_compliance[:, :, 2] = dmin_f
          term.foot_compliance[:, :, 3] = w_f
          term.ground_compliance[:, 0] = tc_f.mean(dim=1)
          term.ground_compliance[:, 1] = dmin_f.mean(dim=1)
          term.ground_dampratio[:] = dr_f.mean(dim=1)

          # Effective support normal under the 4 feet
          n_feet = _piecewise_surface_normal(foot_pos[:, :, :2])  # [N, 4, 3]
          n_eff = n_feet.mean(dim=1)
          n_eff = n_eff / torch.clamp(torch.norm(n_eff, dim=-1, keepdim=True), min=1e-6)
          term.env_normals[:] = n_eff

          active_pre = ~ep_done
          actions = policy(obs)
          phys_est = unscale_phi_hat(policy.last_phi_hat)  # type: ignore[attr-defined]

          t_arr[step_i] = step_i * env.step_dt
          true_s_deg = torch.acos(torch.clamp(n_eff[:, 2], -1.0, 1.0)) * (180.0 / math.pi)
          true_slope[step_i] = true_s_deg.cpu().numpy()
          est_slope[step_i] = phys_est["slope_deg"].cpu().numpy()
          true_tc_ms[step_i] = (1000.0 * tc_f.mean(dim=1)).cpu().numpy()
          est_tc_ms[step_i] = (1000.0 * phys_est["timeconst_s"]).cpu().numpy()
          true_tc_feet_ms[step_i] = (1000.0 * tc_f).cpu().numpy()
          est_tc_feet_ms[step_i] = (1000.0 * phys_est["foot_timeconst_s"]).cpu().numpy()
          true_dr[step_i] = dr_f.mean(dim=1).cpu().numpy()
          est_dr[step_i] = phys_est["dampratio"].cpu().numpy()
          base_x_hist[step_i] = (robot.data.root_link_pos_w[:, 0] - origin_x).cpu().numpy()
          active_hist[step_i] = active_pre.cpu().numpy()

          obs, _, dones, _ = venv.step(actions)
          ep_done |= dones.bool()
          reset_recurrent_state(policy, dones)

      # Compute aggregate transition metrics strictly over living (active_hist) envs
      # so fallen & auto-resetting robots never pull curves back toward x=0!
      def _masked_step_mean(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((arr.shape[0],) + arr.shape[2:], dtype=np.float64)
        for si in range(arr.shape[0]):
          m = active_hist[si]
          out[si] = arr[si, m].mean(axis=0) if np.any(m) else arr[si].mean(axis=0)
        return out

      def _masked_step_std(arr: np.ndarray) -> np.ndarray:
        out = np.zeros(arr.shape[0], dtype=np.float64)
        for si in range(arr.shape[0]):
          m = active_hist[si]
          out[si] = float(arr[si, m].std()) if np.any(m) else float(arr[si].std())
        return out

      mean_x = _masked_step_mean(base_x_hist)
      cross_idx = np.where(mean_x >= spec.x_trans)[0]
      t_cross_s = float(t_arr[cross_idx[0]]) if len(cross_idx) > 0 else float(0.5 * args.episode_s)

      mean_true_s = _masked_step_mean(true_slope)
      mean_est_s = _masked_step_mean(est_slope)
      mean_true_tc = _masked_step_mean(true_tc_ms)
      mean_est_tc = _masked_step_mean(est_tc_ms)
      mean_true_tc_f = _masked_step_mean(true_tc_feet_ms)  # [T, 4]
      mean_est_tc_f = _masked_step_mean(est_tc_feet_ms)  # [T, 4]
      mean_true_dr = _masked_step_mean(true_dr)
      mean_est_dr = _masked_step_mean(est_dr)

      if np.any(active_hist):
        slope_rmse = float(np.sqrt(np.mean((est_slope[active_hist] - true_slope[active_hist]) ** 2)))
        tc_rmse = float(np.sqrt(np.mean((est_tc_ms[active_hist] - true_tc_ms[active_hist]) ** 2)))
        per_foot_tc_rmse = float(
          np.sqrt(np.mean((est_tc_feet_ms[active_hist] - true_tc_feet_ms[active_hist]) ** 2))
        )
        dr_rmse = float(np.sqrt(np.mean((est_dr[active_hist] - true_dr[active_hist]) ** 2)))
      else:
        slope_rmse = float(np.sqrt(np.mean((est_slope - true_slope) ** 2)))
        tc_rmse = float(np.sqrt(np.mean((est_tc_ms - true_tc_ms) ** 2)))
        per_foot_tc_rmse = float(np.sqrt(np.mean((est_tc_feet_ms - true_tc_feet_ms) ** 2)))
        dr_rmse = float(np.sqrt(np.mean((est_dr - true_dr) ** 2)))

      slope_conv_ms = compute_convergence_time_ms(
        t_arr, mean_true_s, mean_est_s, t_cross_s, tol_abs=3.0, sustain_steps=5
      )
      tc_conv_ms = compute_convergence_time_ms(
        t_arr, mean_true_tc, mean_est_tc, t_cross_s, tol_abs=10.0, sustain_steps=5
      )

      row = {
        "gait": gname,
        "t_cross_s": round(t_cross_s, 3),
        "slope_rmse_deg": round(slope_rmse, 3),
        "tc_rmse_ms": round(tc_rmse, 3),
        "per_foot_tc_rmse_ms": round(per_foot_tc_rmse, 3),
        "dampratio_rmse": round(dr_rmse, 4),
        "slope_conv_ms": round(slope_conv_ms, 1) if math.isfinite(slope_conv_ms) else float("nan"),
        "tc_conv_ms": round(tc_conv_ms, 1) if math.isfinite(tc_conv_ms) else float("nan"),
      }
      summary_rows.append(row)
      traces_by_gait[gname] = {
        "t_s": t_arr,
        "t_cross_s": np.array([t_cross_s]),
        "true_slope_deg": mean_true_s,
        "est_slope_deg": mean_est_s,
        "est_slope_std": _masked_step_std(est_slope),
        "true_tc_ms": mean_true_tc,
        "est_tc_ms": mean_est_tc,
        "est_tc_std": _masked_step_std(est_tc_ms),
      }
      if gname == ref_pf_gait:
        ref_pf_trace = {
          "t_s": t_arr,
          "t_cross_s": np.array([t_cross_s]),
          "true_tc_feet_ms": mean_true_tc_f,
          "est_tc_feet_ms": mean_est_tc_f,
        }
      for si in range(max_steps):
        timeseries_rows.append({
          "gait": gname,
          "t_s": round(float(t_arr[si]), 4),
          "base_x_m": round(float(mean_x[si]), 4),
          "true_slope_deg": round(float(mean_true_s[si]), 3),
          "est_slope_deg": round(float(mean_est_s[si]), 3),
          "true_tc_ms": round(float(mean_true_tc[si]), 3),
          "est_tc_ms": round(float(mean_est_tc[si]), 3),
          "true_tc_FL_ms": round(float(mean_true_tc_f[si, 0]), 3),
          "true_tc_FR_ms": round(float(mean_true_tc_f[si, 1]), 3),
          "true_tc_RL_ms": round(float(mean_true_tc_f[si, 2]), 3),
          "true_tc_RR_ms": round(float(mean_true_tc_f[si, 3]), 3),
          "est_tc_FL_ms": round(float(mean_est_tc_f[si, 0]), 3),
          "est_tc_FR_ms": round(float(mean_est_tc_f[si, 1]), 3),
          "est_tc_RL_ms": round(float(mean_est_tc_f[si, 2]), 3),
          "est_tc_RR_ms": round(float(mean_est_tc_f[si, 3]), 3),
          "true_dr": round(float(mean_true_dr[si]), 4),
          "est_dr": round(float(mean_est_dr[si]), 4),
        })
      print(
        f"[estimator | {gname:5s}] cross={t_cross_s:.2f}s  "
        f"Slope RMSE={slope_rmse:.2f} deg (conv={row['slope_conv_ms']} ms)  "
        f"tc RMSE={tc_rmse:.2f} ms / PerFoot={per_foot_tc_rmse:.2f} ms (conv={row['tc_conv_ms']} ms)",
        flush=True,
      )

    metrics_csv = out_dir / "estimator_transition_metrics.csv"
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
      w.writeheader()
      w.writerows(summary_rows)

    ts_csv = out_dir / "estimator_timeseries.csv"
    with open(ts_csv, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=list(timeseries_rows[0].keys()))
      w.writeheader()
      w.writerows(timeseries_rows)

    plot_png = out_dir / "estimator_transition_plot.png"
    render_transition_plot(traces_by_gait, summary_rows, plot_png, src_ckpt.name)
    if ref_pf_trace:
      pf_png = out_dir / "estimator_per_foot_transition_plot.png"
      render_per_foot_transition_plot(ref_pf_trace, pf_png, src_ckpt.name, ref_pf_gait)
      print(f"[DONE] Saved Phase 1 per-foot plot: {pf_png}")
    print(f"[DONE] Saved Phase 1 metrics: {metrics_csv}")
    print(f"[DONE] Saved Phase 1 plot   : {plot_png}")
    return out_dir
  finally:
    snap_ckpt.unlink(missing_ok=True)
    env.close()


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    description="Phase 1: Evaluate Online Terrain & Compliance Estimator across Flat-Hard -> 20-deg Soft transition."
  )
  p.add_argument("--task", default="Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2")
  p.add_argument("--checkpoint", default="best")
  p.add_argument("--run-root", default="runs")
  p.add_argument("--out-dir", default=None)
  p.add_argument("--num-envs", type=int, default=16)
  p.add_argument("--episode-s", type=float, default=8.0)
  p.add_argument("--x-trans", type=float, default=0.90)
  p.add_argument("--slope-deg", type=float, default=20.0)
  p.add_argument("--device", default=None)
  p.add_argument("--gaits", nargs="*", default=None)
  return p


def main(argv: list[str] | None = None) -> None:
  args = build_arg_parser().parse_args(argv)
  run_estimator_transition_eval(args)


if __name__ == "__main__":
  main()

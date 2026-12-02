#!/usr/bin/env python3
"""Phase 2 Evaluation & Video Suite: Non-Planar & Spatially Heterogeneous Terrains.

Evaluates any trained Go2 contact-explicit checkpoint across all 5 gaits
(trot, pace, bound, jump, crawl) on the 3 new Phase 2 non-planar / heterogeneous
terrain families (5 test regimes total):

  1. ``undulating_20deg_hard`` : Continuous sinusoidal hills/valleys (max 20°, Hard)
  2. ``undulating_20deg_soft`` : Continuous sinusoidal hills/valleys (max 20°, Soft Spongy)
  3. ``split_stiffness``       : Asymmetric dual-lane (Left feet Hard, Right feet Soft)
  4. ``step_change_hsh``       : Sudden step-change Hard -> Soft -> Hard along +X
  5. ``step_change_shs``       : Sudden step-change Soft -> Hard -> Soft along +X

Outputs (saved to ``--out-dir``):
  * ``heterogeneous_report.csv``  : full table of survival, track err, Hamming, CoT,
                                    peak torque, lateral drift, and estimator RMSE
  * ``heterogeneous_summary.png`` : heatmap comparison figure across all regimes & gaits
  * ``videos/<regime>_<gait>.mp4``: rendered video clips (when ``--render-videos True``)

Usage:
  uv run --no-sync contact-eval-hetero --task Mjlab-Contact-Hetero-Journal-Unitree-Go2 --checkpoint best
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from contact_rl.utils.runtime import configure_headless_rendering

configure_headless_rendering()


@dataclass(frozen=True)
class HeteroRegime:
  key: str
  title: str
  col: int
  is_spatial_compliance: bool
  timeconst: float = 0.020
  dampratio: float = 1.00
  dmin: float = 0.90
  width: float = 0.023


HETERO_REGIMES: tuple[HeteroRegime, ...] = (
  HeteroRegime(
    key="01_undulating_20deg_hard",
    title="Undulating Wave 20° (Hard)",
    col=0,
    is_spatial_compliance=False,
    timeconst=0.020,
    dampratio=1.00,
    dmin=0.90,
    width=0.023,
  ),
  HeteroRegime(
    key="02_undulating_20deg_soft",
    title="Undulating Wave 20° (Soft)",
    col=0,
    is_spatial_compliance=False,
    timeconst=0.072,
    dampratio=0.85,
    dmin=0.22,
    width=0.048,
  ),
  HeteroRegime(
    key="03_split_stiffness",
    title="Split-Stiffness (L:Hard / R:Soft)",
    col=1,
    is_spatial_compliance=True,
  ),
  HeteroRegime(
    key="04_step_change_hsh",
    title="Step-Change (Hard → Soft → Hard)",
    col=2,
    is_spatial_compliance=True,
  ),
  HeteroRegime(
    key="05_step_change_shs",
    title="Step-Change (Soft → Hard → Soft)",
    col=3,
    is_spatial_compliance=True,
  ),
)


def _draw_hetero_hud(
  frame: np.ndarray,
  regime: HeteroRegime,
  gait_name: str,
  trk_cm: float,
  ham: float,
  foot_tc_ms: list[float],
) -> np.ndarray:
  from PIL import Image, ImageDraw, ImageFont

  from contact_rl.utils.video import to_uint8_rgb

  img = Image.fromarray(to_uint8_rgb(frame))
  draw = ImageDraw.Draw(img, "RGBA")
  font = ImageFont.load_default()
  lines = [
    f"{regime.title}  |  Gait: {gait_name.upper()}",
    f"TrackErr: {trk_cm:5.1f} cm  |  Hamming: {ham:4.2f}",
    f"Foot tc(ms) FL:{foot_tc_ms[0]:.0f} FR:{foot_tc_ms[1]:.0f} RL:{foot_tc_ms[2]:.0f} RR:{foot_tc_ms[3]:.0f}",
  ]
  box_w = 14 + 6 * max(len(s) for s in lines)
  draw.rectangle([8, 8, 8 + box_w, 60], fill=(15, 20, 28, 190), outline=(95, 118, 150, 225))
  for idx, line in enumerate(lines):
    draw.text((14, 14 + idx * 14), line, fill=(255, 255, 255, 255), font=font)
  return np.asarray(img)


def render_hetero_summary_png(
  rows: list[dict[str, Any]],
  gaits: tuple[str, ...],
  out_png: Path,
  ckpt_name: str,
) -> None:
  out_png.parent.mkdir(parents=True, exist_ok=True)
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(r["condition_key"], r["gait"]): r for r in rows}
    regimes = [r for r in HETERO_REGIMES]
    metrics = [
      ("survival_rate_pct", "Survival Rate (%)", "YlGn", 50.0, 100.0, "{:.1f}%"),
      ("tracking_error_cm", "Tracking Error (cm)", "YlOrRd", 4.0, 18.0, "{:.1f}"),
      ("hamming_error", "Hamming Error", "PuRd", 0.3, 1.3, "{:.2f}"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)
    for ax, (mkey, mtitle, cmap, vmin, vmax, fmt) in zip(axes, metrics):
      mat = np.zeros((len(regimes), len(gaits)), dtype=np.float64)
      for ri, reg in enumerate(regimes):
        for gi, g in enumerate(gaits):
          mat[ri, gi] = float(lookup[(reg.key, g)][mkey])
      ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
      ax.set_xticks(range(len(gaits)))
      ax.set_xticklabels([g.capitalize() for g in gaits], fontsize=9)
      ax.set_yticks(range(len(regimes)))
      ax.set_yticklabels([reg.title for reg in regimes] if ax is axes[0] else [""] * len(regimes), fontsize=8.5)
      ax.set_title(mtitle, fontsize=10.5, fontweight="bold")
      for ri in range(len(regimes)):
        for gi in range(len(gaits)):
          ax.text(gi, ri, fmt.format(mat[ri, gi]), ha="center", va="center", color="#111111", fontsize=8.5)

    fig.suptitle(f"Phase 2 Heterogeneous Terrains Summary ({ckpt_name})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
  except ImportError:
    pass


def run_hetero_eval(args: argparse.Namespace) -> Path:
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.envs.mdp import reset_joints_by_offset
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.terrains import TerrainEntityCfg
  from mjlab.utils.torch import configure_torch_backends

  import contact_rl

  contact_rl.require_tasks()
  from contact_rl.tasks.contact.contact_env_cfg import (
    FEET_SENSOR_NAME,
    FOOT_ORDER,
    ILLEGAL_CONTACT_SENSOR_NAME,
  )
  from contact_rl.tasks.contact.mdp import ContactGoalCommand
  from contact_rl.tasks.contact.mdp.events import (
    reset_root_state_on_terrain,
    update_spatial_foot_compliance,
  )
  from contact_rl.tasks.contact.mdp.planning import GAITS, unit
  from contact_rl.tasks.contact.mdp.terrains import HETEROGENEOUS_EVAL_TERRAINS_CFG
  from contact_rl.tasks.contact.rl.estimator_ppo import unscale_phi_hat
  from contact_rl.utils import checkpoints as ck
  from contact_rl.utils import runtime as rt
  from contact_rl.utils.journal_metrics import JournalMetricsTracker
  from contact_rl.utils.policy_state import reset_recurrent_state
  from contact_rl.utils.video import StreamingVideoWriter

  configure_torch_backends()
  device = rt.resolve_device(args.device)

  src_ckpt = ck.resolve_checkpoint(args.checkpoint, args.run_root)
  it = ck.iteration_of(src_ckpt)
  with tempfile.NamedTemporaryFile(prefix="go2_hetero_ckpt_", suffix=".pt", delete=False) as tf:
    snap_ckpt = Path(tf.name)
  shutil.copy2(src_ckpt, snap_ckpt)
  if it is None:
    it = int(torch.load(snap_ckpt, map_location="cpu", weights_only=False).get("iter", -1))

  out_dir = Path(args.out_dir) if args.out_dir else Path("diagnostics_out") / f"heterogeneous_iter_{it:06d}"
  video_dir = out_dir / "videos"
  video_dir.mkdir(parents=True, exist_ok=True)

  num_envs = max(int(args.num_envs), 16)
  env_cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  from contact_rl.tasks.contact.rl.estimator_ppo import auto_match_actor_cfg_to_checkpoint
  agent_cfg = auto_match_actor_cfg_to_checkpoint(agent_cfg, snap_ckpt)
  env_cfg.scene.num_envs = num_envs
  env_cfg.episode_length_s = float(args.episode_s)
  env_cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(HETEROGENEOUS_EVAL_TERRAINS_CFG),
    max_init_terrain_level=None,
  )
  env_cfg.viewer.width = int(args.video_width)
  env_cfg.viewer.height = int(args.video_height)
  env_cfg.viewer.distance = 1.65
  env_cfg.viewer.elevation = -16.0
  env_cfg.viewer.azimuth = 90.0

  render_videos = bool(args.render_videos)
  gaits = tuple(args.gaits) if args.gaits else GAITS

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

    foot_geoms = tuple(f"{leg}_foot_collision" for leg in FOOT_ORDER)
    foot_asset_cfg = SceneEntityCfg("robot", geom_names=foot_geoms)
    foot_asset_cfg.resolve(env.scene)
    geom_indices = robot.indexing.geom_ids[
      torch.tensor(foot_asset_cfg.geom_ids, device=device, dtype=torch.long)
    ]

    all_ids = torch.arange(num_envs, device=device, dtype=torch.long)
    all_ids_int = all_ids.to(dtype=torch.int)
    env_grid, geom_grid = torch.meshgrid(all_ids_int, geom_indices, indexing="ij")

    fps = 1.0 / env.step_dt
    max_steps = int(round(float(args.episode_s) / env.step_dt))
    video_steps = min(max_steps, int(round(float(args.video_seconds) / env.step_dt)))
    has_estimator = hasattr(policy, "estimator")

    all_rows: list[dict[str, Any]] = []

    for regime in HETERO_REGIMES:
      for gname in gaits:
        terrain = env.scene.terrain
        assert terrain is not None and terrain.terrain_origins is not None
        c = min(regime.col, terrain.terrain_origins.shape[1] - 1)
        terrain.terrain_levels[:] = 0
        terrain.terrain_types[:] = c
        terrain.env_origins[:] = terrain.terrain_origins[0, c].unsqueeze(0).expand(num_envs, 3)
        term.refresh_env_origins(all_ids)

        if not regime.is_spatial_compliance:
          env.sim.model.geom_solref[env_grid, geom_grid, 0] = regime.timeconst
          env.sim.model.geom_solref[env_grid, geom_grid, 1] = regime.dampratio
          env.sim.model.geom_solimp[env_grid, geom_grid, 0] = regime.dmin
          env.sim.model.geom_solimp[env_grid, geom_grid, 1] = 0.95
          env.sim.model.geom_solimp[env_grid, geom_grid, 2] = regime.width
          term.foot_compliance[:, :, 0] = regime.timeconst
          term.foot_compliance[:, :, 1] = regime.dampratio
          term.foot_compliance[:, :, 2] = regime.dmin
          term.foot_compliance[:, :, 3] = regime.width
          term.ground_compliance[:, 0] = regime.timeconst
          term.ground_compliance[:, 1] = regime.dmin
          term.ground_dampratio[:] = regime.dampratio

        env.sim.model.geom_friction[env_grid, geom_grid, 0] = 0.85

        gait_idx = GAITS.index(gname)
        pl.gait[:] = gait_idx
        pl.stride[:, :] = 0.24
        pl.stance[:, :] = 0.20
        pl.leg_off.zero_()
        pl.use_yaw_rate[:] = False
        pl.heading_off[:] = 0.0
        pl.yaw_rate[:] = 0.0
        term.custom_switch_dt = torch.full((num_envs,), 0.35, device=device)
        term.current_switch_dt[:] = 0.35

        # Reset robot cleanly along corridor center (y ~ 0 so split-stiffness straddles left/right!)
        env.sim.reset(all_ids_int)
        env.scene.reset(all_ids_int)
        y_range = (-0.01, 0.01) if regime.key == "03_split_stiffness" else (-0.20, 0.20)
        reset_root_state_on_terrain(
          env,
          all_ids_int,
          pose_range={"x": (-0.05, 0.05), "y": y_range, "z": (0.0, 0.005), "yaw": (0.0, 0.0)},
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
        if regime.is_spatial_compliance:
          update_spatial_foot_compliance(env, None, asset_cfg=foot_asset_cfg, command_name="contact")
        env.sim.sense()
        env.action_manager.reset(all_ids_int)
        env.reward_manager.reset(all_ids_int)
        env.command_manager.reset(all_ids_int)
        term._update_command()
        env.termination_manager.reset(all_ids_int)
        env.observation_manager.reset(all_ids_int)
        env.episode_length_buf[:] = 0
        env.obs_buf = env.observation_manager.compute(update_history=True)

        journal_metrics.reset()
        reset_recurrent_state(policy)
        obs = venv.get_observations()

        ep_steps = torch.zeros(num_envs, device=device)
        ep_fell = torch.zeros(num_envs, device=device, dtype=torch.bool)
        ep_done = torch.zeros(num_envs, device=device, dtype=torch.bool)
        sum_track = torch.zeros(num_envs, device=device)
        sum_hamming = torch.zeros(num_envs, device=device)
        sum_loc_err = torch.zeros(num_envs, device=device)
        sum_loc_cnt = torch.zeros(num_envs, device=device)
        sum_illegal = torch.zeros(num_envs, device=device)
        est_slope_sq_sum = 0.0
        est_tc_sq_sum = 0.0
        est_steps = 0

        clip_name = f"{regime.key}_{gname}.mp4"
        writer = StreamingVideoWriter(video_dir / clip_name, fps=fps) if render_videos else None

        with torch.inference_mode():
          for step_i in range(max_steps):
            if regime.is_spatial_compliance:
              update_spatial_foot_compliance(env, None, asset_cfg=foot_asset_cfg, command_name="contact")

            i_con = term.current_contact_goal.clone()
            actions = policy(obs)

            if has_estimator and getattr(policy, "last_phi_hat", None) is not None:
              pred = unscale_phi_hat(policy.last_phi_hat)  # type: ignore[attr-defined]
              n_true = term.effective_support_normal_w()
              true_s_deg = torch.acos(torch.clamp(n_true[:, 2], -1.0, 1.0)) * (180.0 / math.pi)
              true_tc = term.foot_compliance[:, :, 0].mean(dim=1)
              est_slope_sq_sum += float(torch.mean((pred["slope_deg"] - true_s_deg) ** 2).item())
              est_tc_sq_sum += float(torch.mean((1000.0 * (pred["timeconst_s"] - true_tc)) ** 2).item())
              est_steps += 1

            obs, _, dones, _ = venv.step(actions)
            fell_now = (
              tm.get_term("fell_over")
              if "fell_over" in tm.active_terms
              else torch.zeros(num_envs, dtype=torch.bool, device=device)
            )
            active = ~ep_done
            ep_steps += active.float()
            ep_fell |= active & fell_now

            i_act = term.actual_contact()
            dist_3d = term.stance_adjusted_foot_dist(term.foot_pos_w())
            in_c = ((i_con > 0.5) & (i_act > 0.5)).float()

            sum_track += active.float() * dist_3d.mean(dim=1)
            sum_hamming += active.float() * (i_con - i_act).abs().sum(dim=1)
            sum_loc_err += active.float() * (dist_3d * in_c).sum(dim=1)
            sum_loc_cnt += active.float() * in_c.sum(dim=1)
            if illegal_sensor.data.found is not None:
              sum_illegal += active.float() * ((illegal_sensor.data.found > 0).any(dim=-1).float())

            journal_metrics.update(
              active_mask=active,
              i_con=i_con,
              i_act=i_act,
              foot_err_m=dist_3d,
              ref_xy=pl.ref_xy,
              travel_dir=unit(pl.ref_yaw + pl.heading_off),
            )

            ep_done |= dones.bool()
            reset_recurrent_state(policy, dones)

            if writer is not None and step_i < video_steps:
              raw = env.render()
              if raw is not None:
                trk0 = 100.0 * float((sum_track[0] / max(float(ep_steps[0]), 1.0)).item())
                ham0 = float((sum_hamming[0] / max(float(ep_steps[0]), 1.0)).item())
                ftc0 = [1000.0 * float(term.foot_compliance[0, f, 0].item()) for f in range(4)]
                writer.add(_draw_hetero_hud(raw, regime, gname, trk0, ham0, ftc0))

        if writer is not None:
          writer.close()

        denom = torch.clamp(ep_steps, min=1.0)
        mean_trk = sum_track / denom
        mean_ham = sum_hamming / denom
        mean_loc = sum_loc_err / torch.clamp(sum_loc_cnt, min=1.0)
        surv_mask = (~ep_fell) & (ep_steps >= 0.70 * max_steps)
        prom_mask = surv_mask & (mean_trk < 0.14) & (mean_ham < 1.15)
        jm = journal_metrics.summarize_slice(slice(0, num_envs))

        row = {
          "condition_key": regime.key,
          "condition_title": regime.title,
          "gait": gname,
          "promote_rate_pct": round(100.0 * float(prom_mask.float().mean().item()), 2),
          "survival_rate_pct": round(100.0 * float((~ep_fell).float().mean().item()), 2),
          "fall_rate_pct": round(100.0 * float(ep_fell.float().mean().item()), 2),
          "tracking_error_cm": round(100.0 * float(mean_trk.mean().item()), 2),
          "contact_location_error_cm": round(100.0 * float(mean_loc.mean().item()), 2),
          "hamming_error": round(float(mean_ham.mean().item()), 3),
          "illegal_contact_pct": round(100.0 * float((sum_illegal / denom).mean().item()), 2),
          **jm,
          "est_slope_rmse_deg": round(math.sqrt(est_slope_sq_sum / est_steps), 3) if est_steps > 0 else float("nan"),
          "est_tc_rmse_ms": round(math.sqrt(est_tc_sq_sum / est_steps), 3) if est_steps > 0 else float("nan"),
          "video_file": clip_name if render_videos else "",
        }
        all_rows.append(row)
        print(
          f"[hetero | {regime.title:33s} | {gname:5s}] "
          f"Surv={row['survival_rate_pct']:5.1f}%  Track={row['tracking_error_cm']:5.1f}cm  "
          f"Ham={row['hamming_error']:4.2f}  CoT={row['cot']:5.3f}",
          flush=True,
        )

    csv_path = out_dir / "heterogeneous_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
      w.writeheader()
      w.writerows(all_rows)

    png_path = out_dir / "heterogeneous_summary.png"
    render_hetero_summary_png(all_rows, gaits, png_path, src_ckpt.name)
    print(f"[DONE] Saved heterogeneous CSV : {csv_path.resolve()}")
    print(f"[DONE] Saved heterogeneous PNG : {png_path.resolve()}")
    return out_dir
  finally:
    snap_ckpt.unlink(missing_ok=True)
    env.close()


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    description="Phase 2: Evaluate & render Go2 on Undulating, Split-Stiffness, and Step-Change terrains."
  )
  p.add_argument("--task", default="Mjlab-Contact-Hetero-Journal-Unitree-Go2")
  p.add_argument("--checkpoint", default="best")
  p.add_argument("--run-root", default="runs")
  p.add_argument("--out-dir", default=None)
  p.add_argument("--num-envs", type=int, default=32)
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
  run_hetero_eval(args)


if __name__ == "__main__":
  main()

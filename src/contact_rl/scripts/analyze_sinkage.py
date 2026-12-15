#!/usr/bin/env python3
"""Phase 3 Analysis: Empirical Foot Sinkage & Normal Contact Force Across All 5 Gaits.

Directly measures real MuJoCo foot penetration depth ``z_surf(x,y) + r_foot - z_foot``
and normal reaction force ``F_z,i`` across all 5 gaits (trot, pace, bound, jump, crawl)
on ``Flat Soft``, ``Slope 20° Up Soft``, and ``Slope 20° Down Soft``, proving
quantitatively why high-impact gaits (especially ``Jump`` on 20° downhill soft mats)
exceed the fixed ``2.8 cm`` static sinkage cap and validating the dynamic
force-dependent formula:

    d_sink_dyn,i = clip(alpha * (t_c,i - 0.025) * (F_z,i / F_nom), 0, d_max)

Outputs (saved to ``--out-dir``):
  * ``sinkage_analysis.csv``         : mean/p95/max true sinkage, peak force, % > 2.8 cm, static vs dynamic coverage
  * ``sinkage_vs_force_by_gait.png`` : grouped bar & force-sinkage correlation figure

Usage:
  uv run --no-sync contact-analyze-sinkage --checkpoint best --task Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from contact_rl.utils.runtime import configure_headless_rendering

configure_headless_rendering()

FOOT_RADIUS_M = 0.022
STATIC_CAP_CM = 2.80


def render_sinkage_plot(rows: list[dict[str, Any]], out_png: Path, ckpt_name: str) -> None:
  """Render grouped bar chart comparing true p95/max foot sinkage vs static 2.8 cm cap
  and dynamic d_sink allowance across all 5 gaits on 20° Downhill Soft."""
  out_png.parent.mkdir(parents=True, exist_ok=True)
  down_rows = [r for r in rows if r["condition_key"] == "07_slope20_down_soft"] or rows
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gaits = [r["gait"].capitalize() for r in down_rows]
    x = np.arange(len(gaits))
    w = 0.25

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)

    ax0.bar(x - w, [r["true_sink_p95_cm"] for r in down_rows], width=w, color="#d95f02", label="True Sinkage p95 (cm)")
    ax0.bar(x, [r["true_sink_max_cm"] for r in down_rows], width=w, color="#b2182b", label="True Sinkage Max (cm)")
    ax0.bar(x + w, [r["dyn_sink_p95_cm"] for r in down_rows], width=w, color="#1b9e77", label="Dynamic $d_{\\mathrm{sink,dyn}}$ p95 (cm)")
    ax0.axhline(STATIC_CAP_CM, color="#222222", linestyle="--", linewidth=1.8, label="Legacy Static Cap (2.8 cm)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(gaits)
    ax0.set_ylabel("Foot Sinkage Depth (cm)")
    ax0.set_title("20° Downhill Soft: True Sinkage vs Static & Dynamic Caps")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8.2)

    ax1.bar(x - 0.16, [r["fz_mean_n"] for r in down_rows], width=0.32, color="#386cb0", label="Mean Stance $F_z$ (N)")
    ax1.bar(x + 0.16, [r["fz_p95_n"] for r in down_rows], width=0.32, color="#7570b3", label="Peak (p95) Impact $F_z$ (N)")
    ax1.axhline(55.0, color="#444444", linestyle=":", linewidth=1.5, label="$F_{\\mathrm{nom}} = 55\\,\\mathrm{N}$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(gaits)
    ax1.set_ylabel("Normal Contact Force $F_z$ (N)")
    ax1.set_title(f"Normal Contact Load by Gait ({ckpt_name})")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
  except ImportError:
    pass


def run_sinkage_analysis(args: argparse.Namespace) -> Path:
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.terrains import TerrainEntityCfg
  from mjlab.utils.torch import configure_torch_backends

  import contact_rl

  contact_rl.require_tasks()
  from contact_rl.scripts.diagnose import CONDITIONS, apply_diagnostic_batch
  from contact_rl.tasks.contact.contact_env_cfg import FEET_SENSOR_NAME
  from contact_rl.tasks.contact.mdp import ContactGoalCommand
  from contact_rl.tasks.contact.mdp.planning import GAITS
  from contact_rl.tasks.contact.mdp.terrains import SLOPE_SOFT_TERRAINS_CFG
  from contact_rl.utils import checkpoints as ck
  from contact_rl.utils import runtime as rt
  from contact_rl.utils.policy_state import reset_recurrent_state

  configure_torch_backends()
  device = rt.resolve_device(args.device)

  src_ckpt = ck.resolve_checkpoint(args.checkpoint, args.run_root)
  it = ck.iteration_of(src_ckpt)
  with tempfile.NamedTemporaryFile(prefix="go2_sink_ckpt_", suffix=".pt", delete=False) as tf:
    snap_ckpt = Path(tf.name)
  shutil.copy2(src_ckpt, snap_ckpt)
  if it is None:
    it = int(torch.load(snap_ckpt, map_location="cpu", weights_only=False).get("iter", -1))

  out_dir = Path(args.out_dir) if args.out_dir else Path("diagnostics_out") / f"sinkage_analysis_iter_{it:06d}"
  out_dir.mkdir(parents=True, exist_ok=True)

  target_keys = ("02_flat_soft", "06_slope20_up_soft", "07_slope20_down_soft")
  conds = [c for c in CONDITIONS if c.key in target_keys]
  gaits = tuple(args.gaits) if args.gaits else GAITS

  num_envs = max(int(args.num_envs), 16)
  env_cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  from contact_rl.tasks.contact.rl.estimator_ppo import auto_match_actor_cfg_to_checkpoint
  agent_cfg = auto_match_actor_cfg_to_checkpoint(agent_cfg, snap_ckpt)
  env_cfg.scene.num_envs = num_envs
  env_cfg.episode_length_s = float(args.episode_s)
  # Pin terrain strictly to 8-col SLOPE_SOFT_TERRAINS_CFG so CONDITIONS col indices
  # (0=flat, 2=+X uphill, 3=-X downhill) stay exact for any --task!
  env_cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(SLOPE_SOFT_TERRAINS_CFG),
    max_init_terrain_level=None,
  )
  env_cfg.events.pop("spatial_foot_compliance", None)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  try:
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(venv, asdict(agent_cfg), device=device)
    runner.load(str(snap_ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    term = env.command_manager.get_term("contact")
    assert isinstance(term, ContactGoalCommand)
    feet_sensor = env.scene[FEET_SENSOR_NAME]
    max_steps = int(round(float(args.episode_s) / env.step_dt))

    # Dummy vx_vy grid matching num_envs - 1
    vx_vy_pairs = np.zeros((max(num_envs - 1, 1), 2), dtype=np.float32)
    vx_vy_pairs[:, 0] = 0.25
    durations_per_env = np.full(num_envs, 0.35, dtype=np.float32)

    rows: list[dict[str, Any]] = []
    for cond in conds:
      for gname in gaits:
        apply_diagnostic_batch(env, term, cond, gname, vx_vy_pairs, durations_per_env)
        reset_recurrent_state(policy)
        obs = venv.get_observations()

        sink_samples: list[np.ndarray] = []
        fz_samples: list[np.ndarray] = []
        dyn_samples: list[np.ndarray] = []

        with torch.no_grad():
          for _ in range(max_steps):
            obs, _, dones, _ = venv.step(policy(obs))
            reset_recurrent_state(policy, dones)

            i_act = term.actual_contact() > 0.5  # [N, 4]
            if not torch.any(i_act):
              continue
            foot_w = term.foot_pos_w()  # [N, 4, 3]
            z_surf = term.surface_height_at(foot_w[:, :, :2])  # [N, 4]
            true_sink_cm = 100.0 * torch.clamp((z_surf + FOOT_RADIUS_M) - foot_w[:, :, 2], min=0.0)

            force_w = feet_sensor.data.force
            n_f = term.surface_normal_at(foot_w[:, :, :2])
            fz = (
              torch.abs(torch.sum(force_w * n_f, dim=-1))
              if force_w is not None
              else torch.zeros_like(true_sink_cm)
            )
            dyn_cm = 100.0 * torch.clamp(
              0.55 * max(cond.timeconst - 0.025, 0.0) * (fz / 55.0), min=0.0, max=0.052
            )

            sink_samples.append(true_sink_cm[i_act].cpu().numpy())
            fz_samples.append(fz[i_act].cpu().numpy())
            dyn_samples.append(dyn_cm[i_act].cpu().numpy())

        all_sink = np.concatenate(sink_samples) if sink_samples else np.array([0.0])
        all_fz = np.concatenate(fz_samples) if fz_samples else np.array([0.0])
        all_dyn = np.concatenate(dyn_samples) if dyn_samples else np.array([0.0])

        row = {
          "condition_key": cond.key,
          "condition_title": cond.title,
          "gait": gname,
          "true_sink_mean_cm": round(float(np.mean(all_sink)), 3),
          "true_sink_p95_cm": round(float(np.percentile(all_sink, 95)), 3),
          "true_sink_max_cm": round(float(np.max(all_sink)), 3),
          "pct_exceeding_static_2p8cm": round(100.0 * float(np.mean(all_sink > STATIC_CAP_CM)), 2),
          "fz_mean_n": round(float(np.mean(all_fz)), 2),
          "fz_p95_n": round(float(np.percentile(all_fz, 95)), 2),
          "fz_max_n": round(float(np.max(all_fz)), 2),
          "dyn_sink_mean_cm": round(float(np.mean(all_dyn)), 3),
          "dyn_sink_p95_cm": round(float(np.percentile(all_dyn, 95)), 3),
          "unforgiven_static_mean_cm": round(float(np.mean(np.maximum(all_sink - STATIC_CAP_CM, 0.0))), 3),
          "unforgiven_dynamic_mean_cm": round(float(np.mean(np.maximum(all_sink - all_dyn, 0.0))), 3),
        }
        rows.append(row)
        print(
          f"[sinkage | {cond.key:20s} | {gname:5s}] "
          f"true p95={row['true_sink_p95_cm']:.2f}cm (max={row['true_sink_max_cm']:.2f}cm, "
          f">2.8cm: {row['pct_exceeding_static_2p8cm']:.1f}%)  "
          f"Fz p95={row['fz_p95_n']:.1f}N  dyn p95={row['dyn_sink_p95_cm']:.2f}cm",
          flush=True,
        )

    csv_path = out_dir / "sinkage_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
      w.writeheader()
      w.writerows(rows)

    png_path = out_dir / "sinkage_vs_force_by_gait.png"
    render_sinkage_plot(rows, png_path, src_ckpt.name)
    print(f"[DONE] Saved sinkage CSV : {csv_path}")
    print(f"[DONE] Saved sinkage PNG : {png_path}")
    return out_dir
  finally:
    snap_ckpt.unlink(missing_ok=True)
    env.close()


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    description="Phase 3: Measure true MuJoCo foot sinkage and normal force across all 5 gaits."
  )
  p.add_argument("--task", default="Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2")
  p.add_argument("--checkpoint", default="best")
  p.add_argument("--run-root", default="runs")
  p.add_argument("--out-dir", default=None)
  p.add_argument("--num-envs", type=int, default=32)
  p.add_argument("--episode-s", type=float, default=6.0)
  p.add_argument("--device", default=None)
  p.add_argument("--gaits", nargs="*", default=None)
  return p


def main(argv: list[str] | None = None) -> None:
  args = build_arg_parser().parse_args(argv)
  run_sinkage_analysis(args)


if __name__ == "__main__":
  main()

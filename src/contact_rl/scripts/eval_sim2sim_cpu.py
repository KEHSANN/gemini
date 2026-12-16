#!/usr/bin/env python3
"""Phase 5: Zero-Shot Cross-Solver & Mechanical Spring-Damper Tile Sim-to-Sim Suite.

Validates that the blind GRU Actor trained on GPU ``mjlab`` (MuJoCo-Warp) transfers
**zero-shot (no fine-tuning)** to an independent standard C-MuJoCo CPU simulator
under radically different contact solvers, latencies, noise, and true mechanical
multi-body compliant surfaces:

  * **Suite 5.1 — Cross-Solver, Numerics, FIFO Delay & IMU Noise (20° Soft, 5 gaits):**
      1. ``newton_nominal``       : Newton solver, dt=5 ms, pyramidal cone, 0 ms delay
      2. ``cg_elliptic``          : CG solver, elliptic cone, impratio=2.5
      3. ``pgs_solimp_perturbed`` : PGS solver, altered solimp=(0.10, 0.99, 0.06), impratio=5.0
      4. ``pgs_delay10ms_noisy``  : PGS solver, 10 ms total round-trip FIFO delay + 2x IMU noise
      5. ``pgs_delay20ms_500hz``  : PGS solver, dt=2 ms (500 Hz), 20 ms total FIFO delay + 2x IMU noise
      (``delay_ms`` is the TOTAL sensor->actuator latency, split evenly between the
      sensor FIFO and the actuator FIFO at ``sim_dt`` substep resolution.)
  * **Suite 5.2 — True Mechanical Compliant Spring-Damper Tiles (Flat 0° & Slope 20°, 5 gaits):**
      Replaces MuJoCo ``solref`` contact softness with 360 independent rigid-top physical
      tiles (30 x 12 grid of 0.22 m x 0.22 m rigid ``MjsBody`` tiles, mass 0.35 kg,
      covering u in [-0.77, +5.83] m along the slope and y in [-1.32, +1.32] m),
      each attached via a 1-DOF prismatic ``mjJNT_SLIDE`` joint along the surface normal
      with Hookean spring ``k = 2200 N/m`` and viscous dashpot ``c = 85 N*s/m`` and
      strictly rigid contact ``solref = (0.018, 1.0)``!
  * **Suite 5.3 — Perturbation & Live 5-Gait Switching Stress Test (20° Soft):**
      * External torso push impulses: 30 N, 45 N, 60 N (0.15 s every 2.5 s)
      * Unmodeled payload mass added to ``base_link``: +0, +2.0, +3.5, +5.0 kg
      * Continuous 15 s live 5-gait switch: ``trot -> pace -> bound -> jump -> crawl``
        every 3.0 s without resetting robot state or GRU hidden state!

Supports loading either ``.pt`` checkpoints (v13 ``RNNModel`` or v14
``EstimatorRNNModel``) or exported ``policy.onnx`` files.

Usage:
  uv run --no-sync contact-sim2sim --checkpoint best --out-dir sim2sim_out
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from contact_rl.utils.runtime import configure_headless_rendering

configure_headless_rendering()

FOOT_ORDER: tuple[str, ...] = ("FL", "FR", "RL", "RR")
JOINT_ORDER: tuple[str, ...] = (
  "FL_hip_joint",
  "FL_thigh_joint",
  "FL_calf_joint",
  "FR_hip_joint",
  "FR_thigh_joint",
  "FR_calf_joint",
  "RL_hip_joint",
  "RL_thigh_joint",
  "RL_calf_joint",
  "RR_hip_joint",
  "RR_thigh_joint",
  "RR_calf_joint",
)
DEFAULT_Q = np.array(
  [0.0, 0.9, -1.8, 0.0, 0.9, -1.8, 0.0, 0.9, -1.8, 0.0, 0.9, -1.8], dtype=np.float64
)
ACTION_SCALE = 0.35
CONTROL_DT = 0.02  # 50 Hz


def _quat_from_normal(nx: float, ny: float, nz: float) -> tuple[float, float, float, float]:
  w = 1.0 + nz
  vx, vy, vz = -ny, nx, 0.0
  nrm = math.sqrt(w * w + vx * vx + vy * vy + vz * vz)
  if nrm < 1e-8:
    return (0.0, 1.0, 0.0, 0.0)
  return (w / nrm, vx / nrm, vy / nrm, vz / nrm)


def _quat_rotate_inv(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
  """Rotate 3-vector ``v`` by inverse of unit quaternion ``(w, x, y, z)``."""
  w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
  q_vec = np.array([-x, -y, -z], dtype=np.float64)
  t = 2.0 * np.cross(q_vec, v)
  return v + w * t + np.cross(q_vec, t)


def _yaw_from_quat(q_wxyz: np.ndarray) -> float:
  w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
  return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


# -----------------------------------------------------------------------------
# Zero-Shot Standalone Policy Wrapper (PyTorch .pt or ONNX)
# -----------------------------------------------------------------------------


class StandaloneActorPolicy:
  """Zero-dependency inference runner for v13 ``RNNModel``, v14 ``EstimatorRNNModel``,
  or exported ``policy.onnx`` (blind 87-dim Actor only, CPU deterministic mode)."""

  def __init__(self, path: Path) -> None:
    self.path = path
    self.mode = "onnx" if path.suffix.lower() == ".onnx" else "pt"
    self.has_estimator = False
    self.inject_estimate = False
    self.last_phi_hat: np.ndarray | None = None

    if self.mode == "onnx":
      import onnxruntime as ort

      self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
      self.in_names = [i.name for i in self.sess.get_inputs()]
      h_shape = self.sess.get_inputs()[1].shape
      self.h_shape = tuple(int(d) if isinstance(d, int) else 1 for d in h_shape)
      self.h = np.zeros(self.h_shape, dtype=np.float32)
    else:
      import torch
      import torch.nn as nn

      raw = torch.load(str(path), map_location="cpu", weights_only=False)
      sd = raw.get("actor_state_dict") or raw.get("model_state_dict") or raw
      if not isinstance(sd, dict):
        raise ValueError(f"Unrecognized checkpoint format at {path}")

      # Handle legacy key migration if needed
      clean_sd: dict[str, torch.Tensor] = {}
      for k, v in sd.items():
        if k.startswith("actor."):
          clean_sd[k.replace("actor.", "mlp.", 1)] = v
        elif k.startswith("actor_obs_normalizer."):
          clean_sd[k.replace("actor_obs_normalizer.", "obs_normalizer.", 1)] = v
        else:
          clean_sd[k] = v

      self._torch = torch
      # 1. EmpiricalNormalization (rsl-rl 5.0.1 exact formula: (x - _mean) / (_std + 1e-2))
      if "obs_normalizer._mean" in clean_sd and "obs_normalizer._std" in clean_sd:
        self._obs_mean = clean_sd["obs_normalizer._mean"].float().reshape(-1)
        self._obs_std = clean_sd["obs_normalizer._std"].float().reshape(-1)
        self._obs_eps = 1e-2
      else:
        self._obs_mean = None
        self._obs_std = None
        self._obs_eps = 1e-2

      # 2. GRU
      w_ih = clean_sd["rnn.rnn.weight_ih_l0"]
      obs_dim = int(w_ih.shape[1])
      hidden_dim = int(w_ih.shape[0] // 3)
      num_layers = sum(1 for k in clean_sd if k.startswith("rnn.rnn.weight_ih_l"))
      self.gru = nn.GRU(input_size=obs_dim, hidden_size=hidden_dim, num_layers=num_layers)
      gru_sd = {k[len("rnn.rnn.") :]: v for k, v in clean_sd.items() if k.startswith("rnn.rnn.")}
      self.gru.load_state_dict(gru_sd, strict=True)
      self.gru.eval()

      # 3. Optional Phase 1 Estimator head
      est_keys = sorted(
        [k for k in clean_sd if k.startswith("estimator.") and k.endswith(".weight")],
        key=lambda s: int(s.split(".")[1]),
      )
      if est_keys:
        self.has_estimator = True
        est_layers: list[nn.Module] = []
        for idx, wk in enumerate(est_keys):
          w = clean_sd[wk]
          est_layers.append(nn.Linear(int(w.shape[1]), int(w.shape[0])))
          if idx < len(est_keys) - 1:
            est_layers.append(nn.ELU())
        self.estimator = nn.Sequential(*est_layers)
        est_sd = {k[len("estimator.") :]: v for k, v in clean_sd.items() if k.startswith("estimator.")}
        self.estimator.load_state_dict(est_sd, strict=True)
        self.estimator.eval()
      else:
        self.estimator = None

      # 4. Action MLP
      mlp_keys = sorted(
        [k for k in clean_sd if k.startswith("mlp.") and k.endswith(".weight")],
        key=lambda s: int(s.split(".")[1]),
      )
      mlp_layers: list[nn.Module] = []
      for idx, wk in enumerate(mlp_keys):
        w = clean_sd[wk]
        mlp_layers.append(nn.Linear(int(w.shape[1]), int(w.shape[0])))
        if idx < len(mlp_keys) - 1:
          mlp_layers.append(nn.ELU())
      self.mlp = nn.Sequential(*mlp_layers)
      mlp_sd = {k[len("mlp.") :]: v for k, v in clean_sd.items() if k.startswith("mlp.")}
      self.mlp.load_state_dict(mlp_sd, strict=True)
      self.mlp.eval()

      w0_in = int(clean_sd[mlp_keys[0]].shape[1])
      self.inject_estimate = bool(self.has_estimator and w0_in > hidden_dim)
      self.hidden_dim = hidden_dim
      self.num_layers = num_layers
      self._h = torch.zeros(num_layers, 1, hidden_dim)

  def reset(self) -> None:
    self.last_phi_hat = None
    if self.mode == "onnx":
      self.h = np.zeros(self.h_shape, dtype=np.float32)
    else:
      self._h = self._torch.zeros(
        self.num_layers, 1, self.hidden_dim, dtype=self._h.dtype, device=self._h.device
      )

  def act(self, obs_87: np.ndarray) -> np.ndarray:
    x_np = np.asarray(obs_87, dtype=np.float32).reshape(1, -1)
    if self.mode == "onnx":
      feeds = {self.in_names[0]: x_np, self.in_names[1]: self.h}
      outs = self.sess.run(None, feeds)
      self.h = outs[1]
      return np.asarray(outs[0], dtype=np.float64).reshape(-1)

    torch = self._torch
    with torch.no_grad():
      x = torch.from_numpy(x_np)
      if self._obs_mean is not None and self._obs_std is not None:
        x = (x - self._obs_mean) / (self._obs_std + self._obs_eps)
      out, self._h = self.gru(x.unsqueeze(0), self._h)
      h_vec = out.squeeze(0)
      if self.estimator is not None:
        phi = self.estimator(h_vec)
        self.last_phi_hat = phi.squeeze(0).detach().cpu().numpy().copy()
        if self.inject_estimate:
          h_vec = torch.cat([h_vec, phi], dim=-1)
      act = self.mlp(h_vec).squeeze(0)
      return act.detach().cpu().numpy().astype(np.float64)


# -----------------------------------------------------------------------------
# Pure-NumPy Single-Env Contact Gait Planner (Bit-for-bit parity with planning.py)
# -----------------------------------------------------------------------------


GAITS = ("trot", "pace", "bound", "jump", "crawl")
GAIT_PATTERNS = {
  "trot": [[1, 0, 0, 1], [0, 1, 1, 0]],
  "pace": [[1, 0, 1, 0], [0, 1, 0, 1]],
  "bound": [[1, 1, 0, 0], [0, 0, 1, 1]],
  "jump": [[1, 1, 1, 1], [0, 0, 0, 0]],
  "crawl": [[0, 1, 1, 1], [1, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1]],
}
HIP_X = np.array([0.1934, 0.1934, -0.1934, -0.1934], dtype=np.float64)
SIDE = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)


class CpuGaitPlanner:
  """Pure-NumPy single-robot contact planner matching ``GaitPlanner`` exactly."""

  def __init__(
    self,
    gait_name: str = "trot",
    stride: float = 0.22,
    stance: float = 0.20,
    switch_dt: float = 0.35,
    foot_target_height: float = 0.02,
    max_ref_drift: float = 0.35,
  ) -> None:
    self.gait_name = gait_name
    self.stride = float(stride)
    self.stance = float(stance)
    self.switch_dt = float(switch_dt)
    self.foot_target_height = float(foot_target_height)
    self.max_ref_drift = float(max_ref_drift)
    self.ref_xy = np.zeros(2, dtype=np.float64)
    self.ref_yaw = 0.0
    self.switch = 0
    self.time_left = self.switch_dt
    self.foot_xy = np.zeros((4, 2), dtype=np.float64)
    self.next_xy = np.zeros((4, 2), dtype=np.float64)
    self.cur_contact = np.ones(4, dtype=np.float64)
    self.next_contact = np.ones(4, dtype=np.float64)

  def _pattern(self, sw: int) -> np.ndarray:
    pat = GAIT_PATTERNS[self.gait_name]
    return np.asarray(pat[sw % len(pat)], dtype=np.float64)

  def _period(self) -> float:
    return float(len(GAIT_PATTERNS[self.gait_name]))

  def _footholds(self, tau: float) -> np.ndarray:
    v = self.stride / self._period()
    c, s = math.cos(self.ref_yaw), math.sin(self.ref_yaw)
    ref_pred = self.ref_xy + (v * tau) * np.array([c, s], dtype=np.float64)
    lon = HIP_X
    lat = SIDE * 0.5 * self.stance
    rx = c * lon - s * lat
    ry = s * lon + c * lat
    return ref_pred[None, :] + np.stack([rx, ry], axis=-1)

  def _refresh(self, lifted: np.ndarray) -> None:
    cur = self._pattern(self.switch)
    nxt = self._pattern(self.switch + 1)
    tau_land = 1.0 + 0.5 * (self._period() - 1.0)
    land = self._footholds(tau_land)
    self.foot_xy = np.where(lifted[:, None], land, self.foot_xy)
    lifts_next = (cur > 0.5) & (nxt < 0.5)
    land_next = self._footholds(tau_land + 1.0)
    self.next_xy = np.where(lifts_next[:, None], land_next, self.foot_xy)
    self.cur_contact = cur
    self.next_contact = nxt

  def reset(self, base_xy: np.ndarray, base_yaw: float) -> None:
    self.ref_xy = np.asarray(base_xy, dtype=np.float64).copy()
    self.ref_yaw = float(base_yaw)
    self.switch = 0
    self.time_left = self.switch_dt
    self.foot_xy = self._footholds(0.0)
    cur = self._pattern(0)
    self._refresh(cur < 0.5)

  def set_gait_live(self, new_gait: str, base_xy: np.ndarray, base_yaw: float) -> None:
    """Switch gait mid-episode cleanly without resetting robot pose or GRU state."""
    if new_gait == self.gait_name:
      return
    prev = self.cur_contact.copy()
    self.gait_name = new_gait
    self.ref_xy = np.asarray(base_xy, dtype=np.float64).copy()
    self.ref_yaw = float(base_yaw)
    self.switch = 0
    cur = self._pattern(0)
    self._refresh((prev > 0.5) & (cur < 0.5))

  def step_clock(self, dt: float, base_xy: np.ndarray) -> None:
    self.time_left -= dt
    if self.time_left <= 1e-9:
      prev = self.cur_contact.copy()
      v = self.stride / self._period()
      tdir = np.array([math.cos(self.ref_yaw), math.sin(self.ref_yaw)], dtype=np.float64)
      self.ref_xy = self.ref_xy + v * tdir
      # Drift cap matching ContactGoalCommandCfg.max_ref_drift
      along = float(np.dot(self.ref_xy - base_xy, tdir))
      if along > self.max_ref_drift:
        self.ref_xy = self.ref_xy - (along - self.max_ref_drift) * tdir
      self.switch += 1
      self.time_left = self.switch_dt
      cur = self._pattern(self.switch)
      self._refresh((prev > 0.5) & (cur < 0.5))


# -----------------------------------------------------------------------------
# Standalone C-MuJoCo Scene Builders (Standard Ramp & Mechanical Spring Tiles)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sim2SimSpec:
  key: str
  title: str
  solver: str = "newton"  # "newton" | "cg" | "pgs"
  cone: str = "pyramidal"  # "pyramidal" | "elliptic"
  sim_dt: float = 0.005
  impratio: float = 1.0
  slope_deg: float = 20.0
  use_spring_tiles: bool = False
  split_spring_tiles: bool = False
  tile_stiffness: float = 2200.0
  tile_damping: float = 85.0
  tile_mass: float = 0.35
  solref: tuple[float, float] = (0.072, 0.85)
  solimp: tuple[float, float, float] = (0.22, 0.95, 0.048)
  delay_ms: float = 0.0
  imu_gyro_noise: float = 0.0
  imu_grav_noise: float = 0.0
  payload_kg: float = 0.0
  push_force_n: float = 0.0


CROSS_SOLVER_SPECS: tuple[Sim2SimSpec, ...] = (
  Sim2SimSpec(
    key="01_newton_nominal",
    title="C-MuJoCo Newton (Nominal Ref)",
    solver="newton",
    cone="pyramidal",
    sim_dt=0.005,
    impratio=1.0,
  ),
  Sim2SimSpec(
    key="02_cg_elliptic",
    title="C-MuJoCo CG + Elliptic + impratio=2.5",
    solver="cg",
    cone="elliptic",
    sim_dt=0.005,
    impratio=2.5,
  ),
  Sim2SimSpec(
    key="03_pgs_solimp_perturbed",
    title="C-MuJoCo PGS + Perturbed solimp + impratio=5",
    solver="pgs",
    cone="pyramidal",
    sim_dt=0.005,
    impratio=5.0,
    solimp=(0.10, 0.99, 0.060),
  ),
  Sim2SimSpec(
    key="04_pgs_delay10ms_noisy",
    title="C-MuJoCo PGS + 10ms Delay + IMU Noise",
    solver="pgs",
    cone="pyramidal",
    sim_dt=0.005,
    impratio=2.0,
    delay_ms=10.0,
    imu_gyro_noise=0.08,
    imu_grav_noise=0.03,
  ),
  Sim2SimSpec(
    key="05_pgs_delay20ms_500hz",
    title="C-MuJoCo PGS + 20ms Delay + 500Hz + IMU Noise",
    solver="pgs",
    cone="elliptic",
    sim_dt=0.002,
    impratio=2.5,
    delay_ms=20.0,
    imu_gyro_noise=0.08,
    imu_grav_noise=0.03,
  ),
)

SPRING_TILE_SPECS: tuple[Sim2SimSpec, ...] = (
  Sim2SimSpec(
    key="tile_01_flat_spring_tiles",
    title="Mechanical Spring-Damper Tiles 0° (k=2200, c=85)",
    solver="newton",
    cone="elliptic",
    sim_dt=0.005,
    slope_deg=0.0,
    use_spring_tiles=True,
    solref=(0.018, 1.0),
    solimp=(0.92, 0.96, 0.015),
  ),
  Sim2SimSpec(
    key="tile_02_slope20_spring_tiles",
    title="Mechanical Spring-Damper Tiles 20° (k=2200, c=85)",
    solver="newton",
    cone="elliptic",
    sim_dt=0.005,
    slope_deg=20.0,
    use_spring_tiles=True,
    solref=(0.018, 1.0),
    solimp=(0.92, 0.96, 0.015),
  ),
  Sim2SimSpec(
    key="tile_03_slope20_spring_tiles_pgs_20ms",
    title="Mechanical Tiles 20° + PGS + 20ms Delay",
    solver="pgs",
    cone="pyramidal",
    sim_dt=0.005,
    slope_deg=20.0,
    use_spring_tiles=True,
    solref=(0.018, 1.0),
    solimp=(0.92, 0.96, 0.015),
    delay_ms=20.0,
    imu_gyro_noise=0.05,
    imu_grav_noise=0.02,
  ),
  Sim2SimSpec(
    key="tile_04_split_stiffness_tiles",
    title="Split-Stiffness Mechanical Tiles 0° (L:Rigid / R:Spring k=2200)",
    solver="newton",
    cone="elliptic",
    sim_dt=0.005,
    slope_deg=0.0,
    use_spring_tiles=True,
    split_spring_tiles=True,
    solref=(0.018, 1.0),
    solimp=(0.92, 0.96, 0.015),
  ),
)


# Spring-damper tile bed geometry (30 x 12 = 360 tiles).
# Forward coverage: u in [-0.77, +5.83] m -> fits 8 s episodes of the fastest gait.
SPRING_TILE_NX = 30
SPRING_TILE_NY = 12
SPRING_TILE_SIZE = 0.22
SPRING_TILE_U_START = -0.66


def compute_delay_substeps(delay_ms: float, sim_dt: float) -> tuple[int, int]:
  """Split round-trip ``delay_ms`` evenly into ``(obs_sub_delay, act_sub_delay)``
  at ``sim_dt`` physics resolution so ``(obs_sub_delay + act_sub_delay) * sim_dt``
  equals ``delay_ms / 1000`` without double-counting."""
  if delay_ms <= 0.0:
    return 0, 0
  total_sub = max(int(round((delay_ms / 1000.0) / sim_dt)), 1)
  obs_sub = total_sub // 2
  act_sub = total_sub - obs_sub
  return obs_sub, act_sub


def build_cpu_mujoco_model(spec_cfg: Sim2SimSpec):
  """Compile a standalone C-MuJoCo ``MjModel`` for Go2 on a sloped ramp or
  360-body mechanical Compliant Spring-Damper Tile bed (zero ``mujoco_warp``)."""
  import mujoco

  from contact_rl.robots.go2 import (
    DAMPING_HIP,
    DAMPING_KNEE,
    GO2_XML,
    HIP_ACTUATOR,
    KNEE_ACTUATOR,
    STIFFNESS_HIP,
    STIFFNESS_KNEE,
    get_assets,
  )

  mjspec = mujoco.MjSpec.from_file(str(GO2_XML))
  mjspec.assets = get_assets(mjspec.meshdir)

  # Configure collision geoms identically to go2.py FULL_COLLISION
  foot_names = {f"{f}_foot_collision" for f in FOOT_ORDER}
  for g in mjspec.geoms:
    if g.name and g.name.endswith("_collision"):
      g.contype = 1
      g.conaffinity = 0
      if g.name in foot_names:
        g.condim = 3
        g.priority = 1
        g.friction = (0.85, 0.005, 0.0001)
        g.solref = spec_cfg.solref
        g.solimp = (*spec_cfg.solimp, 0.5, 2.0)
      else:
        g.condim = 1

  # Add Go2 PD position actuators + reflected inertia armature in exact JOINT_ORDER
  for j in mjspec.joints:
    if j.name in JOINT_ORDER:
      is_calf = "calf" in j.name
      j.armature = KNEE_ACTUATOR.reflected_inertia if is_calf else HIP_ACTUATOR.reflected_inertia

  for jname in JOINT_ORDER:
    is_calf = "calf" in jname
    kp = STIFFNESS_KNEE if is_calf else STIFFNESS_HIP
    kv = DAMPING_KNEE if is_calf else DAMPING_HIP
    lim = KNEE_ACTUATOR.effort_limit if is_calf else HIP_ACTUATOR.effort_limit
    act = mjspec.add_actuator(name=f"act_{jname}", target=jname)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.dyntype = mujoco.mjtDyn.mjDYN_NONE
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = kp
    act.biasprm[0] = 0.0
    act.biasprm[1] = -kp
    act.biasprm[2] = -kv
    act.forcelimited = True
    act.forcerange = (-lim, lim)

  # Add directional light
  mjspec.worldbody.add_light(pos=(0.0, 0.0, 6.0), dir=(0.0, 0.0, -1.0), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

  # Build sloped plane geometry (either static slab OR 360 physical spring-damper tiles!)
  slope_rad = math.radians(spec_cfg.slope_deg)
  nx, ny, nz = -math.sin(slope_rad), 0.0, math.cos(slope_rad)
  quat = _quat_from_normal(nx, ny, nz)

  if not spec_cfg.use_spring_tiles:
    tb = mjspec.worldbody.add_body(name="terrain", pos=(0.0, 0.0, 0.0))
    hz = 0.30
    tb.add_geom(
      name="terrain_slab",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(15.0, 15.0, hz),
      pos=(-hz * nx, -hz * ny, -hz * nz),
      quat=quat,
      contype=1,
      conaffinity=1,
      condim=3,
      friction=(0.85, 0.005, 0.0001),
      rgba=(0.88, 0.75, 0.58, 1.0),
    )
  else:
    # Tilted parent frame aligned with the slope normal so each tile slides purely along +Z_local (= normal!)
    frame = mjspec.worldbody.add_body(name="tile_bed_frame", pos=(0.0, 0.0, 0.0), quat=quat)
    # Rigid sub-floor safety plate 8 cm below surface
    frame.add_geom(
      name="subfloor_rigid",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(15.0, 15.0, 0.10),
      pos=(0.0, 0.0, -0.18),
      contype=1,
      conaffinity=1,
      rgba=(0.30, 0.18, 0.09, 1.0),
    )
    # 30 x 12 grid of independent spring-damper rigid-top tiles (0.22 m x 0.22 m)
    # covering u in [-0.77, +5.83] m along slope and y in [-1.32, +1.32] m laterally
    tile_sz = SPRING_TILE_SIZE
    tile_hz = 0.02
    nx_tiles, ny_tiles = SPRING_TILE_NX, SPRING_TILE_NY
    u_start = SPRING_TILE_U_START
    y_start = -0.5 * (ny_tiles - 1) * tile_sz
    for ix in range(nx_tiles):
      for iy in range(ny_tiles):
        ux = u_start + ix * tile_sz
        uy = y_start + iy * tile_sz
        is_rigid_lane = bool(spec_cfg.split_spring_tiles and uy >= 0.0)
        tb = frame.add_body(
          name=f"spring_tile_{ix}_{iy}",
          pos=(ux, uy, -tile_hz),
        )
        tb.mass = spec_cfg.tile_mass
        tb.inertia = (0.002, 0.002, 0.003)
        if not is_rigid_lane:
          j = tb.add_joint(
            name=f"tile_jnt_{ix}_{iy}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=(0.0, 0.0, 1.0),
            stiffness=spec_cfg.tile_stiffness,
            damping=spec_cfg.tile_damping,
            limited=True,
            range=(-0.060, 0.005),
          )
          j.springref = 0.0
        shade = 0.84 if (ix + iy) % 2 == 0 else 0.78
        tile_rgba = (
          (0.42 * shade / 0.84, 0.28 * shade / 0.84, 0.16 * shade / 0.84, 1.0)
          if is_rigid_lane
          else (shade, shade * 0.85, shade * 0.66, 1.0)
        )
        tb.add_geom(
          name=f"tile_geom_{ix}_{iy}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(0.5 * tile_sz - 0.002, 0.5 * tile_sz - 0.002, tile_hz),
          contype=1,
          conaffinity=1,
          condim=3,
          friction=(0.85, 0.005, 0.0001),
          solref=spec_cfg.solref,
          solimp=(*spec_cfg.solimp, 0.5, 2.0),
          rgba=tile_rgba,
        )

  model = mjspec.compile()

  # Apply solver, cone, timestep, impratio, and optional trunk payload mass
  solver_map = {
    "newton": mujoco.mjtSolver.mjSOL_NEWTON,
    "cg": mujoco.mjtSolver.mjSOL_CG,
    "pgs": mujoco.mjtSolver.mjSOL_PGS,
  }
  cone_map = {
    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
    "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
  }
  model.opt.solver = solver_map[spec_cfg.solver]
  model.opt.cone = cone_map[spec_cfg.cone]
  model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  model.opt.timestep = spec_cfg.sim_dt
  model.opt.impratio = spec_cfg.impratio
  model.opt.iterations = 40 if spec_cfg.solver == "pgs" else 20
  model.opt.ls_iterations = 20

  if spec_cfg.payload_kg > 0.0:
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    model.body_mass[base_bid] += float(spec_cfg.payload_kg)
    mujoco.mj_setConst(model, mujoco.MjData(model))

  return model


# -----------------------------------------------------------------------------
# Single-Episode C-MuJoCo Rollout Engine
# -----------------------------------------------------------------------------


def run_cpu_episode(
  policy: StandaloneActorPolicy,
  spec_cfg: Sim2SimSpec,
  gait_name: str,
  episode_s: float = 8.0,
  seed: int = 42,
  live_gait_schedule: list[tuple[float, str]] | None = None,
  model: Any = None,
  spawn_jitter: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
  """Execute one standalone C-MuJoCo CPU rollout and return summary metrics + trace."""
  import mujoco

  rng = np.random.default_rng(seed)
  if model is None:
    model = build_cpu_mujoco_model(spec_cfg)
  data = mujoco.MjData(model)

  # Resolve exact indices by name (safe with 360 extra spring-tile slide DOFs!)
  root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
  root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
  root_qadr = int(model.jnt_qposadr[root_jid])
  root_vadr = int(model.jnt_dofadr[root_jid])

  jnt_qadr = np.array(
    [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_ORDER],
    dtype=np.int32,
  )
  jnt_vadr = np.array(
    [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_ORDER],
    dtype=np.int32,
  )
  foot_sids = np.array(
    [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f) for f in FOOT_ORDER],
    dtype=np.int32,
  )
  foot_gids = {
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{f}_foot_collision"): idx
    for idx, f in enumerate(FOOT_ORDER)
  }

  slope_rad = math.radians(spec_cfg.slope_deg)
  nx, ny, nz = -math.sin(slope_rad), 0.0, math.cos(slope_rad)
  tan_s = math.tan(slope_rad)
  quat_slope = np.array(_quat_from_normal(nx, ny, nz), dtype=np.float64)

  def z_surf(xy: np.ndarray) -> np.ndarray:
    return xy[..., 0] * tan_s

  # Spawn cleanly aligned with the slope normal (with small jitter for multi-episode trials)
  mujoco.mj_resetData(model, data)
  dx_init, dy_init = (0.0, 0.0)
  dq_init = np.zeros(12, dtype=np.float64)
  if spawn_jitter:
    dx_init, dy_init = rng.uniform(-0.01, 0.01, size=2).tolist()
    dq_init = rng.uniform(-0.02, 0.02, size=12)
  z_init = float(z_surf(np.array([dx_init, dy_init], dtype=np.float64))) + 0.305 / max(nz, 0.75)
  data.qpos[root_qadr : root_qadr + 3] = np.array([dx_init, dy_init, z_init], dtype=np.float64)
  data.qpos[root_qadr + 3 : root_qadr + 7] = quat_slope
  data.qpos[jnt_qadr] = DEFAULT_Q + dq_init
  data.ctrl[:] = DEFAULT_Q + dq_init
  mujoco.mj_forward(model, data)

  planner = CpuGaitPlanner(gait_name=gait_name, stride=0.22, stance=0.20, switch_dt=0.35)
  planner.reset(data.qpos[root_qadr : root_qadr + 2], _yaw_from_quat(data.qpos[root_qadr + 3 : root_qadr + 7]))
  policy.reset()

  decimation = max(int(round(CONTROL_DT / spec_cfg.sim_dt)), 1)
  n_steps = int(round(episode_s / CONTROL_DT))
  robot_weight_n = float(model.body_subtreemass[root_bid]) * 9.81

  # Substep-accurate FIFO delay: TOTAL round-trip ``delay_ms`` is split evenly
  # between the sensor FIFO and the actuator FIFO (no double counting).
  obs_sub_delay, act_sub_delay = compute_delay_substeps(spec_cfg.delay_ms, spec_cfg.sim_dt)
  init_sens = (data.qpos.copy(), data.qvel.copy(), data.site_xpos.copy())
  obs_sub_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(
    [init_sens] * (obs_sub_delay + 1), maxlen=obs_sub_delay + 1
  )
  act_sub_queue: deque[np.ndarray] = deque(
    [(DEFAULT_Q + dq_init).copy()] * (act_sub_delay + 1), maxlen=act_sub_delay + 1
  )

  last_action = np.zeros(12, dtype=np.float64)
  start_xy = data.qpos[root_qadr : root_qadr + 2].copy()

  fell = False
  steps_alive = 0
  sum_track = 0.0
  sum_ham = 0.0
  sum_loc_err = 0.0
  sum_loc_cnt = 0.0
  mech_energy_j = 0.0
  peak_tau = 0.0
  max_tile_sink_cm = 0.0
  est_tc_left_samples: list[float] = []
  est_tc_right_samples: list[float] = []
  trace: list[dict[str, Any]] = []

  tile_qadrs = np.array(
    [
      model.jnt_qposadr[j]
      for j in range(model.njnt)
      if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("tile_jnt_")
    ],
    dtype=np.int32,
  )

  def _build_obs(sens_qpos: np.ndarray, sens_qvel: np.ndarray, sens_site_xpos: np.ndarray) -> np.ndarray:
    base_pos = sens_qpos[root_qadr : root_qadr + 3]
    base_quat = sens_qpos[root_qadr + 3 : root_qadr + 7]
    yaw = _yaw_from_quat(base_quat)
    c, s = math.cos(yaw), math.sin(yaw)

    j_pos_rel = sens_qpos[jnt_qadr] - DEFAULT_Q
    j_vel_rel = sens_qvel[jnt_vadr]

    # Goals [4, 2, 3] in world frame
    goal_w = np.zeros((4, 2, 3), dtype=np.float64)
    goal_w[:, 0, :2] = planner.foot_xy
    goal_w[:, 1, :2] = planner.next_xy
    goal_w[:, 0, 2] = z_surf(planner.foot_xy) + planner.foot_target_height
    goal_w[:, 1, 2] = z_surf(planner.next_xy) + planner.foot_target_height

    rel = goal_w - base_pos[None, None, :]
    z_g_surf = z_surf(goal_w[..., :2])
    z_b_surf = float(z_surf(base_pos[:2]))
    rel_z = rel[..., 2] - (z_g_surf - z_b_surf)
    goal_b = np.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1], rel_z], axis=-1)
    goal_con = np.stack([planner.cur_contact, planner.next_contact], axis=-1)
    contact_goal = np.concatenate([goal_b.reshape(24), goal_con.reshape(8), [max(planner.time_left, 0.0)]])

    foot_w = sens_site_xpos[foot_sids]  # [4, 3]
    f_rel = goal_w[:, 0, :] - foot_w
    feet_to_goal = np.stack(
      [c * f_rel[:, 0] + s * f_rel[:, 1], -s * f_rel[:, 0] + c * f_rel[:, 1], f_rel[:, 2]],
      axis=-1,
    ).reshape(12)

    ang_vel_b = sens_qvel[root_vadr + 3 : root_vadr + 6].copy()
    proj_grav = _quat_rotate_inv(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float64))
    if spec_cfg.imu_gyro_noise > 0.0:
      ang_vel_b += rng.normal(0.0, spec_cfg.imu_gyro_noise, size=3)
    if spec_cfg.imu_grav_noise > 0.0:
      proj_grav += rng.normal(0.0, spec_cfg.imu_grav_noise, size=3)

    return np.concatenate([j_pos_rel, j_vel_rel, last_action, contact_goal, feet_to_goal, ang_vel_b, proj_grav])

  def _foot_contacts() -> np.ndarray:
    c_act = np.zeros(4, dtype=np.float64)
    for ci in range(data.ncon):
      con = data.contact[ci]
      if con.geom1 in foot_gids:
        c_act[foot_gids[con.geom1]] = 1.0
      elif con.geom2 in foot_gids:
        c_act[foot_gids[con.geom2]] = 1.0
    return c_act

  for step_i in range(n_steps):
    t_now = step_i * CONTROL_DT
    if live_gait_schedule is not None:
      for t_sw, g_sw in live_gait_schedule:
        if abs(t_now - t_sw) < 0.5 * CONTROL_DT:
          planner.set_gait_live(
            g_sw,
            data.qpos[root_qadr : root_qadr + 2],
            _yaw_from_quat(data.qpos[root_qadr + 3 : root_qadr + 7]),
          )

    sens_qpos, sens_qvel, sens_site_xpos = obs_sub_queue[0]
    obs_in = _build_obs(sens_qpos, sens_qvel, sens_site_xpos)

    raw_action = policy.act(obs_in)
    if t_now >= 0.5 and policy.last_phi_hat is not None:
      phi = np.asarray(policy.last_phi_hat, dtype=np.float64).reshape(-1)
      if phi.size >= 8:
        tc_f_ms = np.clip(phi[3:7] * 80.0, 5.0, 150.0)
        est_tc_left_samples.append(0.5 * float(tc_f_ms[0] + tc_f_ms[2]))
        est_tc_right_samples.append(0.5 * float(tc_f_ms[1] + tc_f_ms[3]))
      elif phi.size >= 5:
        m_ms = float(np.clip(phi[3] * 80.0, 5.0, 150.0))
        est_tc_left_samples.append(m_ms)
        est_tc_right_samples.append(m_ms)
    last_action = raw_action.copy()
    q_target = DEFAULT_Q + ACTION_SCALE * raw_action

    # Apply optional periodic lateral/diagonal external push impulse (0.15 s every 2.5 s)
    data.xfrc_applied[:] = 0.0
    if spec_cfg.push_force_n > 0.0:
      phase_push = t_now % 2.5
      if 1.2 <= phase_push < 1.35:
        sign = 1.0 if int(t_now / 2.5) % 2 == 0 else -1.0
        data.xfrc_applied[root_bid, 0] = 0.35 * spec_cfg.push_force_n * sign
        data.xfrc_applied[root_bid, 1] = 0.94 * spec_cfg.push_force_n * sign

    i_con_before = planner.cur_contact.copy()
    for _ in range(decimation):
      act_sub_queue.append(q_target)
      data.ctrl[:] = act_sub_queue[0]
      mujoco.mj_step(model, data)
      obs_sub_queue.append((data.qpos.copy(), data.qvel.copy(), data.site_xpos.copy()))

    # Check termination (base tilt > 80 deg relative to world gravity)
    proj_g = _quat_rotate_inv(data.qpos[root_qadr + 3 : root_qadr + 7], np.array([0.0, 0.0, -1.0]))
    tilt_rad = math.acos(max(-1.0, min(1.0, float(-proj_g[2]))))
    if tilt_rad > math.radians(80.0) or not np.all(np.isfinite(data.qpos)):
      fell = True
      break

    steps_alive += 1
    foot_w = data.site_xpos[foot_sids]
    goal_cur = np.column_stack([planner.foot_xy, z_surf(planner.foot_xy) + planner.foot_target_height])
    diff = goal_cur - foot_w
    # Physical sink allowance (0 cm rigid, 3.2 cm spring/soft; split per-lane on split tiles)
    if spec_cfg.split_spring_tiles:
      d_allow: Any = np.array([0.0, 0.032, 0.0, 0.032], dtype=np.float64)
    else:
      d_allow = 0.032 if (spec_cfg.use_spring_tiles or spec_cfg.solref[0] > 0.03) else 0.0
    dz = np.where(diff[:, 2] > 0.0, np.maximum(diff[:, 2] - d_allow, 0.0), diff[:, 2])
    dist_3d = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + dz ** 2)

    i_act = _foot_contacts()
    sum_track += float(dist_3d.mean())
    sum_ham += float(np.abs(i_con_before - i_act).sum())
    in_c = (i_con_before > 0.5) & (i_act > 0.5)
    if np.any(in_c):
      sum_loc_err += float(dist_3d[in_c].sum())
      sum_loc_cnt += float(in_c.sum())

    tau = np.asarray(data.actuator_force[:12], dtype=np.float64)
    qd = np.asarray(data.qvel[jnt_vadr], dtype=np.float64)
    mech_energy_j += float(np.maximum(tau * qd, 0.0).sum()) * CONTROL_DT
    peak_tau = max(peak_tau, float(np.max(np.abs(tau))))

    if len(tile_qadrs) > 0:
      sink_now = float(np.max(np.maximum(-data.qpos[tile_qadrs], 0.0))) * 100.0
      max_tile_sink_cm = max(max_tile_sink_cm, sink_now)

    if live_gait_schedule is not None:
      trace.append({
        "t_s": round(t_now, 3),
        "gait": planner.gait_name,
        "track_err_cm": round(100.0 * float(dist_3d.mean()), 2),
        "hamming": round(float(np.abs(i_con_before - i_act).sum()), 2),
        "base_x_m": round(float(data.qpos[root_qadr]), 3),
        "base_z_m": round(float(data.qpos[root_qadr + 2]), 3),
        "peak_tau_nm": round(float(np.max(np.abs(tau))), 2),
      })

    planner.step_clock(CONTROL_DT, data.qpos[root_qadr : root_qadr + 2])

  denom = max(steps_alive, 1)
  dist_xy = float(np.linalg.norm(data.qpos[root_qadr : root_qadr + 2] - start_xy))
  cot = mech_energy_j / (robot_weight_n * max(dist_xy, 0.05))
  est_left = float(np.mean(est_tc_left_samples)) if est_tc_left_samples else float("nan")
  est_right = float(np.mean(est_tc_right_samples)) if est_tc_right_samples else float("nan")
  est_diff = (est_right - est_left) if (math.isfinite(est_left) and math.isfinite(est_right)) else float("nan")
  summary = {
    "spec_key": spec_cfg.key,
    "spec_title": spec_cfg.title,
    "gait": gait_name,
    "survived": int(not fell and steps_alive >= int(0.70 * n_steps)),
    "survival_time_s": round(steps_alive * CONTROL_DT, 2),
    "tracking_error_cm": round(100.0 * sum_track / denom, 2),
    "contact_location_error_cm": round(100.0 * sum_loc_err / max(sum_loc_cnt, 1.0), 2),
    "hamming_error": round(sum_ham / denom, 3),
    "cot": round(cot, 3),
    "peak_torque_nm": round(peak_tau, 2),
    "dist_walked_m": round(dist_xy, 2),
    "max_tile_sink_cm": round(max_tile_sink_cm, 2),
    "est_tc_left_ms": round(est_left, 2) if math.isfinite(est_left) else float("nan"),
    "est_tc_right_ms": round(est_right, 2) if math.isfinite(est_right) else float("nan"),
    "est_tc_right_minus_left_ms": round(est_diff, 2) if math.isfinite(est_diff) else float("nan"),
  }
  return summary, trace


def run_cpu_spec_multi_episode(
  policy: StandaloneActorPolicy,
  spec_cfg: Sim2SimSpec,
  gait_name: str,
  episode_s: float = 8.0,
  num_episodes: int = 5,
  base_seed: int = 42,
  model: Any = None,
) -> dict[str, Any]:
  """Run ``num_episodes`` trials on a shared compiled C-MuJoCo ``MjModel`` and
  aggregate survival fraction, tracking error (mean & std), and zero-shot
  per-foot compliance estimates."""
  n_ep = max(int(num_episodes), 1)
  if model is None:
    model = build_cpu_mujoco_model(spec_cfg)
  ep_rows: list[dict[str, Any]] = []
  for ep_i in range(n_ep):
    row, _ = run_cpu_episode(
      policy,
      spec_cfg,
      gait_name,
      episode_s=episode_s,
      seed=base_seed + ep_i,
      model=model,
      spawn_jitter=(ep_i > 0),
    )
    ep_rows.append(row)

  def _nanmean(key: str) -> float:
    vals = [float(r[key]) for r in ep_rows if math.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else float("nan")

  surv_frac = float(np.mean([r["survived"] for r in ep_rows]))
  trk_vals = [float(r["tracking_error_cm"]) for r in ep_rows]
  trk_std = float(np.std(trk_vals, ddof=1)) if len(trk_vals) > 1 else 0.0
  est_l = _nanmean("est_tc_left_ms")
  est_r = _nanmean("est_tc_right_ms")
  est_d = _nanmean("est_tc_right_minus_left_ms")

  return {
    "spec_key": spec_cfg.key,
    "spec_title": spec_cfg.title,
    "gait": gait_name,
    "num_episodes": n_ep,
    "survived": round(surv_frac, 4),
    "survival_rate_pct": round(100.0 * surv_frac, 2),
    "survival_time_s": round(float(np.mean([r["survival_time_s"] for r in ep_rows])), 2),
    "tracking_error_cm": round(float(np.mean(trk_vals)), 2),
    "tracking_error_std_cm": round(trk_std, 2),
    "contact_location_error_cm": round(float(np.mean([r["contact_location_error_cm"] for r in ep_rows])), 2),
    "hamming_error": round(float(np.mean([r["hamming_error"] for r in ep_rows])), 3),
    "cot": round(float(np.mean([r["cot"] for r in ep_rows])), 3),
    "peak_torque_nm": round(float(np.mean([r["peak_torque_nm"] for r in ep_rows])), 2),
    "dist_walked_m": round(float(np.mean([r["dist_walked_m"] for r in ep_rows])), 2),
    "max_tile_sink_cm": round(float(np.max([r["max_tile_sink_cm"] for r in ep_rows])), 2),
    "est_tc_left_ms": round(est_l, 2) if math.isfinite(est_l) else float("nan"),
    "est_tc_right_ms": round(est_r, 2) if math.isfinite(est_r) else float("nan"),
    "est_tc_right_minus_left_ms": round(est_d, 2) if math.isfinite(est_d) else float("nan"),
  }


def render_sim2sim_plots(
  cross_rows: list[dict[str, Any]],
  tile_rows: list[dict[str, Any]],
  pert_rows: list[dict[str, Any]],
  switch_trace: list[dict[str, Any]],
  out_dir: Path,
  ckpt_name: str,
) -> None:
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Cross-solver + Spring-Damper Tiles + Perturbations bar summary
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=200)

    for ax, rows, title in [
      (axes[0], cross_rows, "5.1 Cross-Solver & Latency (20° Soft)"),
      (axes[1], tile_rows, "5.2 Mechanical Spring-Damper Tiles"),
      (axes[2], pert_rows, "5.3 Pushes (30–60 N) & Payload (+2..5 kg)"),
    ]:
      keys = list(dict.fromkeys(r["spec_key"] for r in rows))
      surv = [100.0 * float(np.mean([r["survived"] for r in rows if r["spec_key"] == k])) for k in keys]
      trk = [float(np.mean([r["tracking_error_cm"] for r in rows if r["spec_key"] == k])) for k in keys]
      x = np.arange(len(keys))
      ax.bar(x - 0.18, surv, width=0.35, color="#2b8cbe", label="Survival (%)")
      ax_r = ax.twinx()
      ax_r.bar(x + 0.18, trk, width=0.35, color="#e34a33", alpha=0.85, label="TrackErr (cm)")
      ax.set_ylim(0, 110)
      ax_r.set_ylim(0, max(max(trk, default=10.0) * 1.25, 16.0))
      ax.set_xticks(x)
      ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=7)
      ax.set_ylabel("Survival (%)")
      ax_r.set_ylabel("TrackErr (cm)")
      ax.set_title(title, fontsize=10, fontweight="bold")
      ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(f"Phase 5 Zero-Shot C-MuJoCo Sim-to-Sim Validation ({ckpt_name})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "sim2sim_summary_plot.png")
    plt.close(fig)

    # Figure 2: Live 5-gait switching trace
    if switch_trace:
      fig2, (ax0, ax1) = plt.subplots(2, 1, figsize=(10.5, 5.5), sharex=True, dpi=200)
      ts = [r["t_s"] for r in switch_trace]
      ax0.plot(ts, [r["track_err_cm"] for r in switch_trace], color="#1f77b4", linewidth=1.6)
      ax0.set_ylabel("Tracking Error (cm)")
      ax0.set_title(f"Live 5-Gait Switching on 20° Soft (Zero-Shot C-MuJoCo — {ckpt_name})")
      ax1.plot(ts, [r["hamming"] for r in switch_trace], color="#d62728", linewidth=1.4)
      ax1.set_ylabel("Instantaneous Hamming")
      ax1.set_xlabel("Time (s)")
      for t_b, g_lbl in [(0.0, "Trot"), (3.0, "Pace"), (6.0, "Bound"), (9.0, "Jump"), (12.0, "Crawl")]:
        ax0.axvline(t_b, color="#555555", linestyle=":", linewidth=1.2)
        ax1.axvline(t_b, color="#555555", linestyle=":", linewidth=1.2)
        ax0.text(t_b + 0.15, ax0.get_ylim()[1] * 0.88, g_lbl, fontsize=9, fontweight="bold")
      ax0.grid(True, linestyle="--", alpha=0.3)
      ax1.grid(True, linestyle="--", alpha=0.3)
      fig2.tight_layout()
      fig2.savefig(out_dir / "live_gait_switch_plot.png")
      plt.close(fig2)
  except ImportError:
    pass


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
  if not rows:
    return
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)


def run_sim2sim(args: argparse.Namespace) -> Path:
  from contact_rl.utils import checkpoints as ck

  ckpt_arg = Path(args.checkpoint)
  if ckpt_arg.exists():
    src_path = ckpt_arg.resolve()
  else:
    src_path = ck.resolve_checkpoint(args.checkpoint, args.run_root)

  out_dir = Path(args.out_dir) if args.out_dir else Path("sim2sim_out") / src_path.stem
  out_dir.mkdir(parents=True, exist_ok=True)
  gaits = tuple(args.gaits) if args.gaits else GAITS

  num_episodes = max(int(getattr(args, "num_episodes", 5)), 1)
  policy = StandaloneActorPolicy(src_path)
  print("=" * 84)
  print(f"[sim2sim] Loaded Actor ({policy.mode.upper()}): {src_path}")
  print(f"[sim2sim] Online Estimator Head : {policy.has_estimator} (inject={policy.inject_estimate})")
  print(f"[sim2sim] Episodes / Condition  : {num_episodes}")
  print(f"[sim2sim] Output Directory      : {out_dir.resolve()}")
  print("=" * 84, flush=True)

  # Suite 5.1: Cross-solver, contact numerics, FIFO latency & IMU noise
  cross_rows: list[dict[str, Any]] = []
  for spec in CROSS_SOLVER_SPECS:
    shared_model = build_cpu_mujoco_model(spec)
    for g in gaits:
      row = run_cpu_spec_multi_episode(
        policy, spec, g, episode_s=float(args.episode_s), num_episodes=num_episodes, model=shared_model
      )
      cross_rows.append(row)
      print(
        f"[5.1 {spec.key:22s} | {g:5s}] Surv={row['survival_rate_pct']:5.1f}%  "
        f"Track={row['tracking_error_cm']:5.1f}±{row['tracking_error_std_cm']:4.1f}cm  "
        f"Ham={row['hamming_error']:4.2f}  CoT={row['cot']:5.3f}",
        flush=True,
      )
  _write_csv(out_dir / "sim2sim_cross_solver.csv", cross_rows)

  # Suite 5.2: True Mechanical Compliant Spring-Damper Tiles (360 physical bodies!)
  tile_rows: list[dict[str, Any]] = []
  for spec in SPRING_TILE_SPECS:
    shared_model = build_cpu_mujoco_model(spec)
    for g in gaits:
      row = run_cpu_spec_multi_episode(
        policy, spec, g, episode_s=float(args.episode_s), num_episodes=num_episodes, model=shared_model
      )
      tile_rows.append(row)
      est_info = (
        f"  estL/R={row['est_tc_left_ms']:.1f}/{row['est_tc_right_ms']:.1f}ms (d={row['est_tc_right_minus_left_ms']:+.1f})"
        if math.isfinite(row["est_tc_left_ms"])
        else ""
      )
      print(
        f"[5.2 {spec.key:35s} | {g:5s}] Surv={row['survival_rate_pct']:5.1f}%  "
        f"Track={row['tracking_error_cm']:5.1f}cm  TileSink={row['max_tile_sink_cm']:4.1f}cm{est_info}",
        flush=True,
      )
  _write_csv(out_dir / "sim2sim_spring_tiles.csv", tile_rows)

  # Suite 5.3: External pushes (30-60 N), payload (+2..+5 kg), and live 5-gait switching
  pert_specs = (
    Sim2SimSpec(key="push_30N", title="20° Soft + 30 N Push", push_force_n=30.0),
    Sim2SimSpec(key="push_45N", title="20° Soft + 45 N Push", push_force_n=45.0),
    Sim2SimSpec(key="push_60N", title="20° Soft + 60 N Push", push_force_n=60.0),
    Sim2SimSpec(key="payload_2kg", title="20° Soft + 2.0 kg Payload", payload_kg=2.0),
    Sim2SimSpec(key="payload_3p5kg", title="20° Soft + 3.5 kg Payload", payload_kg=3.5),
    Sim2SimSpec(key="payload_5kg", title="20° Soft + 5.0 kg Payload", payload_kg=5.0),
  )
  pert_rows: list[dict[str, Any]] = []
  for spec in pert_specs:
    shared_model = build_cpu_mujoco_model(spec)
    for g in gaits:
      row = run_cpu_spec_multi_episode(
        policy, spec, g, episode_s=float(args.episode_s), num_episodes=num_episodes, model=shared_model
      )
      pert_rows.append(row)
      print(
        f"[5.3 {spec.key:14s} | {g:5s}] Surv={row['survival_rate_pct']:5.1f}%  "
        f"Track={row['tracking_error_cm']:5.1f}cm  PeakTau={row['peak_torque_nm']:5.1f}Nm",
        flush=True,
      )
  _write_csv(out_dir / "sim2sim_perturbations.csv", pert_rows)

  # Live 5-gait switching on 20° Soft (15 s continuous)
  schedule = [(0.0, "trot"), (3.0, "pace"), (6.0, "bound"), (9.0, "jump"), (12.0, "crawl")]
  sw_spec = Sim2SimSpec(key="live_gait_switch_20deg_soft", title="Live 5-Gait Switch (20° Soft)")
  sw_summary, sw_trace = run_cpu_episode(
    policy, sw_spec, "trot", episode_s=15.0, seed=42, live_gait_schedule=schedule
  )
  _write_csv(out_dir / "sim2sim_live_gait_switch.csv", sw_trace)
  print(
    f"[5.3 LIVE 5-GAIT SWITCH] Surv={sw_summary['survived']*100:3d}%  "
    f"Time={sw_summary['survival_time_s']:.1f}/15.0s  "
    f"Track={sw_summary['tracking_error_cm']:.1f}cm  Ham={sw_summary['hamming_error']:.2f}",
    flush=True,
  )

  render_sim2sim_plots(cross_rows, tile_rows, pert_rows, sw_trace, out_dir, src_path.name)
  print(f"[DONE] Phase 5 Sim-to-Sim outputs saved in: {out_dir.resolve()}")
  return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    description="Phase 5: Zero-shot C-MuJoCo Cross-Solver, Mechanical Spring-Damper Tiles, & Perturbation Suite."
  )
  p.add_argument("--checkpoint", default="best", help="Checkpoint (.pt or .onnx) or selector ('best', 'latest').")
  p.add_argument("--run-root", default="runs")
  p.add_argument("--out-dir", default=None)
  p.add_argument("--episode-s", type=float, default=8.0)
  p.add_argument("--num-episodes", type=int, default=5, help="Episodes averaged per (spec, gait) condition.")
  p.add_argument("--gaits", nargs="*", default=None)
  return p


def main(argv: list[str] | None = None) -> None:
  args = build_arg_parser().parse_args(argv)
  run_sim2sim(args)


if __name__ == "__main__":
  main()

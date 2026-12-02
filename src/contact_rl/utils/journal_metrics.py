"""Phase 4 Journal Metrics Tracker (CoT, Peak Torque, Impact Force, Lateral Drift,
and Foot-Pulling Instability).

Carefully resolves 1-to-1 joint-to-actuator ordering via
``robot.find_joints([".*"], preserve_order=True)`` and
``robot.find_actuators(joint_names, preserve_order=True)`` because Go2 registers
hip/thigh actuators separately from calf actuators (see ``mjlab``'s
``electrical_power_cost``).
"""

from __future__ import annotations

from typing import Any

import torch


class JournalMetricsTracker:
  """GPU-vectorized episode accumulator for publication-grade biomechanical metrics."""

  def __init__(
    self,
    env: Any,
    robot: Any,
    feet_sensor: Any,
    step_dt: float,
    gravity: float = 9.81,
  ) -> None:
    self.device = env.device
    self.num_envs = env.num_envs
    self.step_dt = float(step_dt)
    self.robot = robot
    self.feet_sensor = feet_sensor

    # 1-to-1 actuator <-> joint alignment so tau_j * qd_j is always exact.
    joint_ids, joint_names = robot.find_joints([".*"], preserve_order=True)
    actuator_ids, _ = robot.find_actuators(joint_names, preserve_order=True)
    self.joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self.actuator_ids = torch.tensor(actuator_ids, device=self.device, dtype=torch.long)

    # Robot total mass from compiled MuJoCo model (automatically includes payload changes).
    root_bid = int(robot.indexing.root_body_id)
    self.robot_mass_kg = float(env.sim.mj_model.body_subtreemass[root_bid])
    self.robot_weight_n = max(self.robot_mass_kg * gravity, 1.0)

    self.reset()

  def reset(self) -> None:
    n, dev = self.num_envs, self.device
    self.mech_energy_j = torch.zeros(n, device=dev)
    self.peak_torque_nm = torch.zeros(n, device=dev)
    self.landing_impact_sum_n = torch.zeros(n, device=dev)
    self.landing_impact_cnt = torch.zeros(n, device=dev)
    self.peak_impact_n = torch.zeros(n, device=dev)
    self.lat_drift_sq_sum = torch.zeros(n, device=dev)
    self.lat_drift_steps = torch.zeros(n, device=dev)

    # Foot-Pulling Instability (Baseline 2): force fluctuation & chatter in commanded stance
    self.force_osc_sq_sum = torch.zeros(n, device=dev)
    self.force_osc_cnt = torch.zeros(n, device=dev)
    self.stance_chatter_cnt = torch.zeros(n, device=dev)
    self.stance_steps_sum = torch.zeros(n, device=dev)
    self.hold_err_sum = torch.zeros(n, device=dev)
    self.hold_err_cnt = torch.zeros(n, device=dev)

    self._prev_contact = torch.zeros((n, 4), device=dev, dtype=torch.bool)
    self._prev_fz = torch.zeros((n, 4), device=dev)
    self._has_prev = False
    self._start_xy = self.robot.data.root_link_pos_w[:, :2].clone()

  def update(
    self,
    active_mask: torch.Tensor,
    i_con: torch.Tensor,
    i_act: torch.Tensor,
    foot_err_m: torch.Tensor,
    ref_xy: torch.Tensor,
    travel_dir: torch.Tensor,
  ) -> None:
    """Accumulate one control step of biomechanical metrics for active envs."""
    a = active_mask.float()  # [N]

    # 1. Mechanical power & Cost of Transport (positive mechanical work)
    tau = self.robot.data.actuator_force[:, self.actuator_ids]  # [N, 12]
    qd = self.robot.data.joint_vel[:, self.joint_ids]  # [N, 12]
    power_pos = torch.clamp(tau * qd, min=0.0).sum(dim=-1)  # [N] Watts
    self.mech_energy_j += a * power_pos * self.step_dt

    # 2. Peak absolute joint torque (Nm)
    step_peak_tau = torch.abs(tau).max(dim=-1).values
    self.peak_torque_nm = torch.where(
      active_mask, torch.maximum(self.peak_torque_nm, step_peak_tau), self.peak_torque_nm
    )

    # 3. Contact forces: landing impact force & foot-pulling force oscillation
    force = getattr(self.feet_sensor.data, "force", None)
    if force is not None:
      f_mag = torch.norm(force, dim=-1)  # [N, 4]
      f_z = torch.abs(force[..., 2])  # [N, 4]
    else:
      f_mag = torch.zeros((self.num_envs, 4), device=self.device)
      f_z = torch.zeros((self.num_envs, 4), device=self.device)

    in_contact_bool = i_act > 0.5
    cmd_stance = i_con > 0.5

    if self._has_prev:
      touchdown = in_contact_bool & (~self._prev_contact)  # [N, 4] 0 -> 1
      td_f = touchdown.float()
      self.landing_impact_sum_n += a * (f_mag * td_f).sum(dim=-1)
      self.landing_impact_cnt += a * td_f.sum(dim=-1)
      step_td_peak = (f_mag * td_f).max(dim=-1).values
      self.peak_impact_n = torch.where(
        active_mask, torch.maximum(self.peak_impact_n, step_td_peak), self.peak_impact_n
      )

      # Foot-Pulling Instability during commanded stance:
      # RMS step-to-step vertical force oscillation & unexpected 1 -> 0 breaks
      dfz_sq = torch.square(f_z - self._prev_fz)
      st_f = cmd_stance.float()
      self.force_osc_sq_sum += a * (dfz_sq * st_f).sum(dim=-1)
      self.force_osc_cnt += a * st_f.sum(dim=-1)

      chatter = cmd_stance & self._prev_contact & (~in_contact_bool)
      self.stance_chatter_cnt += a * chatter.float().sum(dim=-1)
      self.stance_steps_sum += a * st_f.sum(dim=-1)

    # Hold spatial error during commanded stance & actual contact
    hold_mask = (cmd_stance & in_contact_bool).float()
    self.hold_err_sum += a * (foot_err_m * hold_mask).sum(dim=-1)
    self.hold_err_cnt += a * hold_mask.sum(dim=-1)

    self._prev_contact = in_contact_bool.clone()
    self._prev_fz = f_z.clone()
    self._has_prev = True

    # 4. Lateral cross-track drift relative to planner reference trajectory
    normal_dir = torch.stack([-travel_dir[:, 1], travel_dir[:, 0]], dim=-1)  # [N, 2]
    rel_xy = self.robot.data.root_link_pos_w[:, :2] - ref_xy
    lat_err = torch.sum(rel_xy * normal_dir, dim=-1)
    self.lat_drift_sq_sum += a * torch.square(lat_err)
    self.lat_drift_steps += a

  def summarize_slice(self, sl: slice) -> dict[str, float]:
    """Return pooled mean biomechanical metrics for environment slice ``sl``."""
    dist_xy = torch.norm(
      self.robot.data.root_link_pos_w[sl, :2] - self._start_xy[sl], dim=-1
    )
    cot_vec = self.mech_energy_j[sl] / (self.robot_weight_n * torch.clamp(dist_xy, min=0.05))
    peak_tau = self.peak_torque_nm[sl]

    td_cnt = self.landing_impact_cnt[sl]
    mean_impact = torch.where(
      td_cnt > 0,
      self.landing_impact_sum_n[sl] / torch.clamp(td_cnt, min=1.0),
      self.peak_impact_n[sl],
    )
    lat_rms_cm = 100.0 * torch.sqrt(
      self.lat_drift_sq_sum[sl] / torch.clamp(self.lat_drift_steps[sl], min=1.0)
    )
    force_osc_n = torch.sqrt(
      self.force_osc_sq_sum[sl] / torch.clamp(self.force_osc_cnt[sl], min=1.0)
    )
    stance_time_s = torch.clamp(self.stance_steps_sum[sl] * self.step_dt, min=1e-4)
    chatter_hz = self.stance_chatter_cnt[sl] / stance_time_s
    hold_err_cm = 100.0 * self.hold_err_sum[sl] / torch.clamp(self.hold_err_cnt[sl], min=1.0)

    return {
      "cot": round(float(cot_vec.mean().item()), 3),
      "peak_torque_nm": round(float(peak_tau.mean().item()), 2),
      "landing_impact_force_n": round(float(mean_impact.mean().item()), 2),
      "peak_impact_force_n": round(float(self.peak_impact_n[sl].mean().item()), 2),
      "lateral_drift_cm": round(float(lat_rms_cm.mean().item()), 2),
      "foot_pulling_force_osc_n": round(float(force_osc_n.mean().item()), 2),
      "stance_chatter_hz": round(float(chatter_hz.mean().item()), 3),
      "hold_error_cm": round(float(hold_err_cm.mean().item()), 2),
    }

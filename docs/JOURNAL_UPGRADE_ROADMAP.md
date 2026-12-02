# Journal Upgrade Roadmap (`v14-journal-suite`)

This document captures the complete mathematical, physical, and software engineering design for upgrading the `v13` (`model_28100`) Contact-Explicit Multi-Gait RL system on Unitree Go2 (`mjlab` / MuJoCo-Warp + `rsl-rl-lib==5.0.1`) to top-tier simulation-based robotics journal standards (*RAS*, *Autonomous Robots*, *JIRS*).

## Phase 1 — Online Terrain & Compliance Estimator (`EstimatorRNNModel` + `EstimatorPPO`)

### Architecture
* **Blind Actor Input (87 dims, unchanged):** joint pos/vel rel, last actions, 33-dim contact goal, 12-dim feet-to-goal vector, 6-dim IMU (`base_ang_vel`, `projected_gravity`). **Zero privileged inputs at inference.**
* **GRU Backbone:** 1-layer GRU (`87 -> 256`), identical to `model_7800` / `model_28100`.
* **Auxiliary Estimator Head:** 2-layer MLP `256 -> 64 (ELU) -> 5` predicting
  $$\hat{\phi}_t = \left(\hat{n}_{x,b},\; \hat{n}_{y,b},\; \hat{n}_{z,b},\; \frac{\hat{t}_c}{0.08},\; \hat{d}_r\right)$$
  in the yaw-aligned base frame. Scaling $t_c / 0.08 \in [0.225, 1.0]$ aligns all 5 targets to $\mathcal{O}(1)$ so MSE balances slope normal and compliance impedance.
* **Concurrent State-Estimation Feedback (Ji et al., IEEE RA-L 2022):** When `inject_estimate_into_actor=True`, the action MLP receives $[h_t, \operatorname{stopgrad}(\hat{\phi}_t)] \in \mathbb{R}^{261}$. Stopping gradients at $\hat{\phi}_t$ into the policy MLP keeps $\hat{\phi}_t$ strictly physically calibrated by $\mathcal{L}_{\text{est}}$ while $\mathcal{L}_{\text{est}}$ backpropagates through `estimator` and `rnn`!
* **Loss Function:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO}} + c_v \mathcal{L}_{\text{value}} - c_e \mathcal{H}(\pi) + \lambda_{\text{est}}\,\|\hat{\phi}_t - \phi_{\text{true},t}\|_2^2, \qquad \lambda_{\text{est}} = 0.75$$
* **Zero-Shock Transfer from `model_7800.pt` / `model_28100.pt`:** `adapt_legacy_actor_state_dict` copies pretrained `(512, 256)` weights into `mlp.0.weight[:, :256]` and zero-initializes `mlp.0.weight[:, 256:261] = 0`. During the 40-iteration Critic warmup, the GRU/action-MLP stay frozen while `actor.estimator` warms up on detached $h_t$.

## Phase 2 — Non-Planar & Spatially Heterogeneous Terrains

* **Independent Per-Foot Queries:** `ContactGoalCommand.surface_height_at(xy_w)` and `surface_normal_at(xy_w)` evaluate height and exact local surface normal independently under each foot $(x_i, y_i)$, $i \in \{\text{FL}, \text{FR}, \text{RL}, \text{RR}\}$.
* **Three New Terrains (`terrains.py`):**
  1. `HfUndulatingSinusoidalTerrainCfg`: $z(u) = A\sin(ku)$, $\lambda = 4.0\text{ m}$, $A = \tan(\theta_{\max})/k$ up to $\theta_{\max} = 20^\circ$ ($A_{\max} = 0.2317\text{ m}$), exact MuJoCo C heightfield indexing (columns = X, rows = Y) with brown elevation texture.
  2. `SplitStiffnessTerrainCfg`: dual-lane geometry (`y_local >= 0` Hard Dark Brown, `y_local < 0` Soft Light Brown), left feet on rigid surface, right feet on spongy mat.
  3. `StepChangeStiffnessTerrainCfg`: sequential Hard → Soft → Hard (and Soft → Hard → Soft) zones along $+X$ with mid-stride transitions at `x_local = +0.60 m` and `+2.10 m`.
* **Live Per-Foot Contact Compliance (`events.py`):** `update_spatial_foot_compliance` (`mode="step"`, `@requires_model_fields("geom_solref", "geom_solimp")`) updates each foot's `geom_solref` and `geom_solimp` in-place on GPU at 50 Hz (CUDA-graph safe!).

## Phase 3 — Dynamic $d_{\text{sink,dyn},i}$ & Command-Duration Curriculum $S \in [0.25, 0.55]$

* **Dynamic Force-Dependent Sinkage Forgiveness:**
  $$d_{\text{sink,dyn},i} = \operatorname{clip}\!\left(\alpha\,(t_{c,i} - 0.025)\,\frac{F_{z,i}}{F_{\text{nom}}},\; 0,\; d_{\max}\right)$$
  with Go2 mass $M = 15.21\text{ kg}$ ($Mg = 149.2\text{ N}$), $\alpha = 0.55$, $F_{\text{nom}} = 55.0\text{ N}$, $d_{\max} = 0.052\text{ m}$. Eliminates false holding/height penalties during `Jump` on `20° Downhill + Soft` where landing impact forces reach $120\text{–}160\text{ N}$.
* **Eliminating `0.6s–0.9s` Fig. 6 Error Spike:** Fixes all 5 hardcoded `pl.switch_dt = 0.35` assumptions across `rewards.py`, `contact_command.py`, `planning.py`, and `curriculums.py` using per-env `current_switch_dt`, and expands training command duration $S$ via curriculum from `[0.34, 0.36]` at Level 0 to `[0.25, 0.55]` at Level 7.

## Phase 4 — Controlled Non-Obvious Baselines & Journal Metrics (`mean ± std`, 3 seeds)

1. `Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2` (`ablation/paper-rewards-slopesoft`): Exact L4DC-2026 Eq. 1–3 rewards on our identical `SlopeSoft` terrain, curriculum, and 99-dim Critic.
2. `Mjlab-Contact-Ablation-NoSinkForgive-Unitree-Go2` (`ablation/no-sink-forgiveness`): $d_{\text{sink}} = 0$ + `calf2` penalized, logging Foot-Pulling Instability (vertical force oscillation & stance contact chatter).
3. `Mjlab-Contact-Ablation-NoEstimator-Unitree-Go2` (`ablation/no-online-estimator`): Full Phase 2+3 pipeline without the online estimator head or $\mathcal{L}_{\text{est}}$.
* **Additional Biomechanical Metrics:** Cost of Transport ($\text{CoT}$ with properly aligned `actuator_ids` vs `joint_ids`), Peak Joint Torque ($\text{Nm}$), Landing Impact Force ($\text{N}$), Lateral Cross-Track Drift ($\text{cm}$), Foot-Pulling Force Oscillation ($\text{N}$).

## Phase 5 — Zero-Shot Cross-Solver & Mechanical Spring-Damper Tile Validation (`contact-sim2sim`)

Standalone standard C-MuJoCo (`mujoco.MjModel` / `mujoco.MjData`) evaluation with zero fine-tuning:
1. Cross-solver matrix: `Newton`, `CG`, `PGS`; `elliptic` vs `pyramidal`; `impratio` `{1.0, 2.5, 5.0}`; perturbed `solimp`; `10–20 ms` observation/action FIFO delay; 2× IMU noise; `dt = 2 ms` substeps.
2. Mechanical **Compliant Spring-Damper Tiles**: 360 rigid-top (30 x 12 grid, 5.8 m forward coverage) `MjsBody` tiles ($0.22 \times 0.22\text{ m}$, $m = 0.35\text{ kg}$) on 1-DOF normal prismatic joints ($k = 2200\text{ N/m}$, $c = 85\text{ N}\cdot\text{s/m}$) with strictly rigid `solref=(0.018, 1.0)`.
3. Perturbations & live gait switching: `30–60 N` external pushes, `+2..+5 kg` trunk payloads, and continuous 15 s `trot → pace → bound → jump → crawl` switching on `20° Soft`.

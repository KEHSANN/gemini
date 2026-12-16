# AI & Researcher Handoff Guide — Journal Upgrade (`v14-journal-suite`)

> **Repository:** `https://github.com/KEHSANN/gemini`
> **Base Snapshot (preserved untouched):** branch `v13` (`model_28100`: 99.61% promote, 99.97% survive, 8.39 cm TrackErr, 4.47 cm LocErr, 0.521 Hamming across 40 regimes)
> **Master Journal Branch:** `v14-journal-suite`
> **Target Venues:** *Robotics and Autonomous Systems (RAS)*, *Autonomous Robots (AuRo)*, or *Journal of Intelligent & Robotic Systems (JIRS)* (simulation-only high-rigor standard, no real hardware required).

---

## 1. Implementation Status — ALL 5 PHASES COMPLETE (Code Ready for GPU VPS Execution)

| Phase | Scope | Code Status | Branch(es) |
| --- | --- | --- | --- |
| **Phase 1** | Online Terrain & Per-Foot Compliance Estimator ($\hat{\phi}_t = (\hat{n}_x, \hat{n}_y, \hat{n}_z, \hat{t}_{c,\text{FL..RR}}/0.08, \hat{d}_r)$, 8D) + weighted supervised PPO loss ($\lambda=0.75$, `t_c` weight `2.0x`) + detached feedback injection + zero-shock `0D -> 8D` (`256 -> 264`) and `5D -> 8D` (`261 -> 264`) migration + Adam shape validation + Flat-Hard → 20° Soft transition evaluator (`contact-eval-estimator`) | `[DONE]` | `v14-journal-suite`, `exp/phase1-online-estimator` |
| **Phase 2** | Independent per-foot `surface_height_at` / `surface_normal_at` / `effective_support_normal_w` + 3 new terrains (`HfUndulatingSinusoidalTerrainCfg`, `SplitStiffnessTerrainCfg`, `StepChangeStiffnessTerrainCfg`) + 50 Hz CUDA-graph-safe `update_spatial_foot_compliance` + evaluator/videos (`contact-eval-hetero`) | `[DONE]` | `v14-journal-suite`, `exp/phase2-3-heterogeneous-dynsink` |
| **Phase 3** | Force-dependent dynamic $d_{\text{sink,dyn},i} = \text{clip}(0.55(t_{c,i}-0.025)(F_{z,i}/55), 0, 0.052)$, fixed all 5 constant-`0.35s` `switch_dt` bugs, curriculum command duration expansion $S: [0.34, 0.36] \to [0.25, 0.55]$, empirical sinkage analyzer (`contact-analyze-sinkage`) | `[DONE]` | `v14-journal-suite`, `exp/phase2-3-heterogeneous-dynsink` |
| **Phase 4** | Controlled Non-Obvious Baselines (1: Paper Rewards on our Curriculum+Critic, 2: w/o Sink Forgiveness + Foot-Pulling Instability, 3: w/o Online Estimator) + Biomechanical Metrics (`CoT`, Peak Torque, Landing Impact Force, Lateral Drift, Foot-Pulling Force Osc, Stance Chatter) + 3-seed `mean ± std` CSV/MD/LaTeX aggregator (`contact-aggregate-ablations`) | `[DONE]` | `v14-journal-suite`, `ablation/paper-rewards-slopesoft`, `ablation/no-sink-forgiveness`, `ablation/no-online-estimator` |
| **Phase 5** | Zero-shot standalone C-MuJoCo CPU Cross-Solver (`Newton`/`CG`/`PGS`), altered `solimp`/`impratio`, `10–20 ms` FIFO delay + 2× IMU noise + `500 Hz`, 360-body physical `Compliant Spring-Damper Tiles` (`k=2200, c=85`, rigid `solref`), `30–60 N` pushes, `+2..+5 kg` payload, and 15 s live 5-gait switching (`contact-sim2sim`) | `[DONE]` | `v14-journal-suite`, `exp/phase5-sim2sim-cross-solver` |

*(Note: All code was verified via `python -m compileall` and pure-Python/NumPy math tests `tests/test_journal_upgrades.py` on a GPU-free laptop. No GPU training or MuJoCo simulation was executed locally; run the scripts in `scripts/journal/` on your CUDA GPU server.)*

---

## 2. GitHub Branch Topology

| Branch | Purpose | Default `Mjlab-Contact-SlopeSoft-Unitree-Go2` Behavior |
| --- | --- | --- |
| `v13` | Original `model_28100` snapshot (**untouched**) | Original v13 SlopeSoft |
| **`v14-journal-suite`** | **Master unified branch (ALL 5 phases + ALL task IDs + ALL scripts)** | Preserves v13 task ID; exposes all 5 new journal/ablation task IDs below |
| `exp/phase1-online-estimator` | Standalone Phase 1 branch | Runs Phase 1 Online Terrain/Compliance Estimator on SlopeSoft |
| `exp/phase2-3-heterogeneous-dynsink` | Standalone Phase 1+2+3 branch | Runs Heterogeneous Terrains + Dynamic $d_{\text{sink}}$ + $S \in [0.25, 0.55]$ + Estimator |
| `ablation/paper-rewards-slopesoft` | Phase 4 — Baseline 1 | Runs exact L4DC-2026 Paper Rewards on our SlopeSoft curriculum + 99-dim Critic |
| `ablation/no-sink-forgiveness` | Phase 4 — Baseline 2 | Runs $d_{\text{sink}}=0$ + `calf2` penalized (measures Foot-Pulling Instability) |
| `ablation/no-online-estimator` | Phase 4 — Baseline 3 | Runs Phase 2+3 Heterogeneous environment without Online Estimator |
| `exp/phase5-sim2sim-cross-solver` | Phase 5 — Sim-to-Sim | Dedicated branch highlighting standalone C-MuJoCo Cross-Solver & 360-Tile Spring-Damper validation |

---

## 3. Registered Task IDs on `v14-journal-suite`

| Task ID | Description |
| --- | --- |
| `Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2` | Phases 1 + 3 (Online Estimator + Dynamic $d_{\text{sink,dyn},i}$ + $S \in [0.25, 0.55]$ on 8-regime SlopeSoft) |
| `Mjlab-Contact-Hetero-Journal-Unitree-Go2` | Full Phases 1 + 2 + 3 (Planar + Undulating 20° + Split-Stiffness + Step-Change + Estimator + Dynamic $d_{\text{sink}}$) |
| `Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2` | Phase 4 Baseline 1: Pure L4DC-2026 Eq. 1–3 rewards + unified 12-col `Hetero-Journal` terrain, curriculum & 99-dim Critic |
| `Mjlab-Contact-Ablation-NoSinkForgive-Unitree-Go2` | Phase 4 Baseline 2: `Ours w/o Sink Forgiveness` ($d_{\text{sink}} = 0$, `calf2` penalized) on the same 12-col `Hetero-Journal` terrain |
| `Mjlab-Contact-Ablation-NoEstimator-Unitree-Go2` | Phase 4 Baseline 3: Heterogeneous + Dynamic $d_{\text{sink}}$ w/o Online Estimator |
| `Mjlab-Contact-Ablation-5DEstimator-Unitree-Go2` | Phase 4 Baseline 4: Heterogeneous + Dynamic $d_{\text{sink}}$ w/ 5D scalar-mean Estimator (vs 8D per-foot) |

---

## 4. New CLI Commands & Key Files

| Command | Script | Purpose |
| --- | --- | --- |
| `contact-eval-estimator` | `src/contact_rl/scripts/eval_estimator_transition.py` | Phase 1: Flat-Hard → 20° Soft step-response plot, convergence ms, RMSE |
| `contact-analyze-sinkage` | `src/contact_rl/scripts/analyze_sinkage.py` | Phase 3: Empirical foot sinkage vs $F_z$ across all 5 gaits (`Jump` > 2.8 cm proof) |
| `contact-eval-hetero` | `src/contact_rl/scripts/eval_heterogeneous_terrains.py` | Phase 2: Tables, plots & MP4 videos across Undulating, Split-Stiffness, Step-Change |
| `contact-aggregate-ablations` | `src/contact_rl/scripts/aggregate_ablations.py` | Phase 4: 3-seed `mean ± std` CSV, Markdown & LaTeX (`booktabs`) tables |
| `contact-sim2sim` | `src/contact_rl/scripts/eval_sim2sim_cpu.py` | Phase 5: Zero-shot C-MuJoCo Cross-Solver, 360 Spring-Damper Tiles, pushes, payloads, live 5-gait switch |
| `contact-diagnose` | `src/contact_rl/scripts/diagnose.py` | Updated with `JournalMetricsTracker` (CoT, Peak Torque, Impact Force, Lateral Drift, Foot-Pulling Osc, Stance Chatter) + checkpoint architecture auto-detection |

---

## 5. How to Run on Your GPU VPS (Priority Order)

See `scripts/journal/README.md` for full details:
```bash
git clone --branch v14-journal-suite https://github.com/KEHSANN/gemini.git
cd gemini
uv sync --extra cu128 --python 3.12 --frozen
export UV_NO_SYNC=1
uv run --no-sync python scripts/patches/patch_mujoco_warp_sensor.py

# Step 1 (Highest scientific impact): Phase 1 + Baseline 1 (3 seeds from model_7800.pt)
BASE_CKPT=/path/to/model_7800.pt bash scripts/journal/step1_estimator_and_ablations.sh

# Step 2 (Fix Fig. 6 & Jump Downhill + Non-planar/Heterogeneous + Baselines 2-3)
BASE_CKPT=/path/to/model_7800.pt bash scripts/journal/step2_dynsink_and_hetero.sh

# Step 3 (Replace real hardware with C-MuJoCo Cross-Solver & 360 Mechanical Spring-Damper Tiles)
CKPT=/path/to/best.pt bash scripts/journal/step3_sim2sim_validation.sh
```

---

## 6. Current Experimental Status (Kaggle `seed=42`, Dec 2026)

* **5D (`iter 34700`) → 8D (`iter 37100`) → 8D+2500 (`iter 39250`)** trained cleanly on Kaggle T4 (0 NaNs).
* **Phase 2 `contact-eval-hetero` (`n=128`, 3,200 rollouts = 25 combos × 128):**
  * `best_37100.pt` (champion): **`96.06%`** mean survival, `20/25` combos at `100%`, `126/640` falls on `Undulating 20° Soft`, `est_tc_rmse = 10.82 ms`, mean illegal contact `3.34%` on `Undulating 20° Soft`.
  * `best_39250.pt`: `95.50%` mean survival, `20/25` combos at `100%`, `144/640` falls on `Undulating 20° Soft`, `est_tc_rmse = 10.41 ms`, mean illegal contact `5.57%` on `Undulating 20° Soft` (rejected by pre-registered rule; `37100` stays champion).
* **Important scientific finding:** Mean `t_c` RMSE is strong (`6–12 ms`), and Phase 1 transition tracks Flat-Hard → 20° Soft (`3.16–4.70°` slope RMSE, `8.53–12.21 ms` `t_c` RMSE, `160–220 ms` trot convergence). However, the 4 per-foot `t_c` outputs remain collapsed to the scalar mean (`~26.5 ms` per-foot RMSE on `Split-Stiffness`, matching the `|72-20|/2 = 26.0 ms` scalar-mean lower bound) because `>96%` of training steps have symmetric per-foot compliance. Do **not** claim per-foot separation in the manuscript unless differential per-foot training exposure is added; alternatively, report the honest observability analysis (mean collapse + roll-tilt vs slope ambiguity `~7.5°` on flat `Split-Stiffness`).
* **Step 2 per-foot separation upgrade (implemented):** Added `split_straddle_prob=0.70` (50% `+X` / 50% `-X` seam-straddling spawn on `Split-Stiffness`), `independent_foot_soft_prob=0.35` (all 14 non-constant 4-bit soft/hard masks on planar `ptype == 0` columns, zero dilution of `Undulating 20° Soft`, training only), `w_prev` buried-foot guard gated by `episode_length_buf == 0` in `events.py`, centered inter-foot differential loss `estimator_tc_diff_loss_weight=3.0` + `estimator_tc_spread_ms` TensorBoard logging in `EstimatorPPO`, `tc_wrong` negative-control arm in `contact-eval-hetero`, and the controlled `Mjlab-Contact-Ablation-5DEstimator-Unitree-Go2` task.
* **Next runs:** (1) **Step 1:** Run `contact-eval-hetero` 4-arm causal check (`none`, `tc_only`, `tc_wrong`, `full`, `n=128`), `contact-sim2sim` on CPU-only (0 GPU quota), and unified Phase 1/3/40-regime evals on `best_37100.pt`. (2) **Step 2 probe (~3.2 h / 1k iters on T4):** Run a 1,000-iter test from `best_37100.pt` to confirm `est_per_foot_tc_rmse_ms` drops below `18 ms` on `Split-Stiffness` while keeping `Split-Stiffness` survival at `100%` and mean `t_c` RMSE / `Undulating 20° Soft` survival intact. (3) **Phase 4 (after Step 1 & 2):** Run a 1-run pilot from `model_7800.pt` first to verify curriculum budget before committing to the full 3-seed matrix (~`3.2 h / 1k iters` per single-T4 run; e.g., 15 runs × 8–10k iters = ~384–480 GPU-hours). Frame equal-budget Phase 4 `Ours` explicitly as component ablation separate from the longer-trained hero checkpoint.

---

## 7. Continuation Prompt for Any Future AI Assistant

If you hand this GitHub URL (`https://github.com/KEHSANN/gemini/tree/v14-journal-suite`) to another AI assistant (for example, on your GPU server to run experiments, tune hyperparameters after seeing GPU curves, or draft the journal manuscript):

> Inspect `HANDOFF_FOR_AI.md`, `docs/JOURNAL_UPGRADE_ROADMAP.md`, and `scripts/journal/README.md` on branch `v14-journal-suite` of `https://github.com/KEHSANN/gemini`. All 5 journal upgrade phases and 3 controlled ablation baselines are implemented and verified statically across dedicated branches (`exp/phase1-online-estimator`, `exp/phase2-3-heterogeneous-dynsink`, `exp/phase5-sim2sim-cross-solver`, `ablation/paper-rewards-slopesoft`, `ablation/no-sink-forgiveness`, `ablation/no-online-estimator`). Preserve `uv.lock` (`export UV_NO_SYNC=1`), run the scripts under `scripts/journal/` in priority order (Steps 1 → 2 → 3), inspect the resulting CSVs/PNGs/TensorBoard metrics, and report/iterate on any runtime findings.

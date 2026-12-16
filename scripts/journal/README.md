# GPU VPS Execution Guide — Journal Upgrade (`v14-journal-suite`)

All code for Phases 1–5 and Controlled Baselines 1–3 is ready to run on your Linux CUDA GPU server.
Do **NOT** run these on a GPU-less laptop; run them on your GPU VPS where `uv sync --extra cu128 --python 3.12 --frozen` and `scripts/patches/patch_mujoco_warp_sensor.py` are installed.

## One-Time Setup on GPU VPS
```bash
git fetch --all
git checkout v14-journal-suite
export UV_NO_SYNC=1
```

## Recommended Execution Order (Matches Scientific Priority)

### Priority Step 1 — Phase 1 (Online Estimator) + Phase 4 Baseline 1 (Paper Rewards on Our Curriculum & Critic)
```bash
BASE_CKPT=/path/to/model_7800.pt bash scripts/journal/step1_estimator_and_ablations.sh
```
* Trains `Ours (Unified 12-Col Hetero-Journal)` (`Mjlab-Contact-Hetero-Journal-Unitree-Go2`) and `Baseline 1 (Paper Rewards)` (`Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2`) from `model_7800.pt` across 3 seeds (`42, 43, 44`) with identical iteration budgets.
* Runs `contact-eval-estimator` (Flat-Hard → 20° Soft step-response plot, convergence ms, RMSE).
* Runs `contact-diagnose` (with CoT, Peak Torque, Landing Impact, Lateral Drift, Force Osc) and `contact-aggregate-ablations` (`mean ± std` CSV, Markdown, and LaTeX `ablation_table.tex`).

### Priority Step 2 — Phase 3 (Sinkage Analysis & Fig. 6 Fix) + Phase 2 (Heterogeneous Terrains) + Baselines 2 & 3
```bash
BASE_CKPT=/path/to/model_7800.pt bash scripts/journal/step2_dynsink_and_hetero.sh
```
* Measures empirical sinkage depth vs normal force across all 5 gaits (`contact-analyze-sinkage`).
* Reuses the `Ours` (`journal_ours_s${SEED}`) checkpoints from Step 1 automatically when `REUSE_OURS=1` (default) to avoid retraining the same model twice; trains `Baseline 2 (NoSinkForgive)` and `Baseline 3 (NoEstimator)` across seeds `42, 43, 44`.
* Generates updated Figure 6 curves (`S in [0.20, 0.90] s`), Jump `20° Down Soft` table, and Phase 2 Heterogeneous Terrain tables & videos (`contact-eval-hetero`).

### Priority Step 3 — Phase 5 (Zero-Shot C-MuJoCo Cross-Solver & 360-Tile Mechanical Spring-Damper Validation)
```bash
CKPT=/path/to/best.pt bash scripts/journal/step3_sim2sim_validation.sh
```
* Runs `contact-sim2sim` (zero fine-tuning on standard C-MuJoCo CPU):
  - Suite 5.1: `Newton`, `CG`, `PGS`, altered `solimp`/`impratio`, `10–20 ms` FIFO delay, 2× IMU noise, `500 Hz`.
  - Suite 5.2: 360-body physical `Compliant Spring-Damper Tiles` (`k=2200 N/m`, `c=85 N*s/m`, rigid `solref`).
  - Suite 5.3: `30–60 N` external pushes, `+2..+5 kg` trunk payloads, and 15 s live 5-gait switching on `20° Soft`.

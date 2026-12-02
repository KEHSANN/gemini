# Branch: `exp/phase5-sim2sim-cross-solver`

Dedicated **Phase 5** branch: **Zero-Shot Cross-Solver & 360-Tile Mechanical Spring-Damper Sim-to-Sim Validation** (replaces real-hardware deployment for simulation-oriented robotics journals).

## What `contact-sim2sim` Validates (Zero Fine-Tuning, Standard C-MuJoCo CPU)
1. **Suite 5.1 — Cross-Solver, Contact Numerics, Latency & IMU Noise (`20° Soft`, 5 gaits):**
   `Newton` vs `CG` (elliptic, `impratio=2.5`) vs `PGS` (perturbed `solimp=(0.10, 0.99, 0.06)`, `impratio=5.0`) + `10 ms` & `20 ms` FIFO delay + 2× IMU noise + `dt = 2 ms` (`500 Hz`).
2. **Suite 5.2 — True Mechanical Compliant Spring-Damper Tiles (`0° Flat` & `20° Slope`, 5 gaits):**
   360 physical rigid-top `MjsBody` tiles ($30 \times 12$, 5.8 m forward coverage, $0.22 \times 0.22\text{ m}$, $m=0.35\text{ kg}$) on 1-DOF prismatic `mjJNT_SLIDE` joints ($k=2200\text{ N/m}$, $c=85\text{ N}\cdot\text{s/m}$) with strictly rigid `solref=(0.018, 1.0)`.
3. **Suite 5.3 — Perturbation & Live 5-Gait Continuous Switching (`20° Soft`):**
   `30 / 45 / 60 N` external pushes, `+2.0 / +3.5 / +5.0 kg` unmodeled payload mass, and continuous 15 s `trot → pace → bound → jump → crawl` switching.

## Quick Command (Supports `.pt` or `.onnx`)
```bash
export UV_NO_SYNC=1
uv run --no-sync contact-sim2sim --checkpoint <path/to/best.pt_or_policy.onnx> --out-dir sim2sim_out
```

# AI & Researcher Handoff Guide — Journal Upgrade (`v14-journal-suite`)

> **Repository:** `https://github.com/KEHSANN/gemini`
> **Base Snapshot (preserved untouched):** branch `v13` (`model_28100`: 99.61% promote, 99.97% survive, 8.39 cm TrackErr, 4.47 cm LocErr, 0.521 Hamming across 40 regimes)
> **Master Journal Branch:** `v14-journal-suite`
> **Target Venues:** *Robotics and Autonomous Systems (RAS)*, *Autonomous Robots (AuRo)*, or *Journal of Intelligent & Robotic Systems (JIRS)* (simulation-only high-rigor standard, no real hardware required).

---

## 1. Live Implementation Status

| Phase | Scope | Code Status | Branch(es) |
| --- | --- | --- | --- |
| **Phase 1** | Online Terrain & Compliance Estimator ($\hat{\phi}_t = (\hat{n}_x, \hat{n}_y, \hat{n}_z, \hat{t}_c, \hat{d}_r)$) + supervised PPO loss + Flat-Hard → 20° Soft transition evaluation | `[DONE]` | `v14-journal-suite`, `exp/phase1-online-estimator` |
| **Phase 2** | Per-foot independent height/normal queries + Undulating Sinusoidal, Split-Stiffness, and Step-Change Stiffness terrains + evaluation/videos | `[PENDING]` | `v14-journal-suite`, `exp/phase2-3-heterogeneous-dynsink` |
| **Phase 3** | Dynamic force-dependent $d_{\text{sink,dyn},i}$, fix constant `0.35s` switch-dt bugs, curriculum expansion $S \in [0.25, 0.55]$, sinkage analyzer | `[PENDING]` | `v14-journal-suite`, `exp/phase2-3-heterogeneous-dynsink` |
| **Phase 4** | Controlled Non-Obvious Baselines (1: Paper Rewards on our Curriculum+Critic, 2: w/o Sink Forgiveness + Foot-Pulling Instability, 3: w/o Online Estimator) + CoT, Peak Torque, Landing Impact, Lateral Drift + 3-seed `mean ± std` LaTeX aggregator | `[PARTIAL: Baseline 1 + Metrics + Aggregator DONE; Baselines 2-3 PENDING]` | `v14-journal-suite`, `ablation/paper-rewards-slopesoft`, `ablation/no-sink-forgiveness`, `ablation/no-online-estimator` |
| **Phase 5** | Zero-shot C-MuJoCo CPU Cross-Solver (`Newton`/`CG`/`PGS`), `10–20 ms` delay + IMU noise, 160-tile Mechanical Compliant Spring-Damper Tiles, `30–60 N` pushes, `+2..+5 kg` payload, Live 5-Gait switching | `[PENDING]` | `v14-journal-suite`, `exp/phase5-sim2sim-cross-solver` |

---

## 2. Branch Map (Why Multiple Branches Exist)

* `v13` — Exact pre-upgrade baseline (`model_28100`). **Do not modify.**
* `v14-journal-suite` — **Master unified branch** containing ALL 5 phases, ALL registered task IDs, ALL evaluation scripts, and VPS runner scripts (`scripts/journal/`).
* `exp/phase1-online-estimator` — Isolated Phase 1 branch (`Mjlab-Contact-SlopeSoft-Unitree-Go2` defaults to EstimatorRNNModel + EstimatorPPO).
* `exp/phase2-3-heterogeneous-dynsink` — Isolated Phase 1+2+3 branch (Heterogeneous terrains + Dynamic $d_{\text{sink}}$ + $S \in [0.25, 0.55]$ curriculum).
* `ablation/paper-rewards-slopesoft` — Dedicated Baseline 1 comparison branch (exact L4DC-2026 raw rewards on our `SlopeSoft` curriculum + 99-dim Critic).
* `ablation/no-sink-forgiveness` — Dedicated Baseline 2 comparison branch ($d_{\text{sink}} = 0$, `calf2` penalized, Foot-Pulling Instability logging).
* `ablation/no-online-estimator` — Dedicated Baseline 3 comparison branch (Phase 2+3 environment without the online estimator head/loss).
* `exp/phase5-sim2sim-cross-solver` — Dedicated Phase 5 Cross-Solver & Mechanical Spring-Damper Tile Sim-to-Sim branch.

---

## 3. Instructions for Continuing with Another AI Assistant

If a session reaches its limit, hand the next AI assistant this single prompt:

> Read `HANDOFF_FOR_AI.md` and `docs/JOURNAL_UPGRADE_ROADMAP.md` on branch `v14-journal-suite` of `https://github.com/KEHSANN/gemini`. Check the Live Implementation Status table in `HANDOFF_FOR_AI.md` and continue from the first `[IN PROGRESS]` or `[PENDING]` phase without running GPU simulation locally. Do not alter `uv.lock` or `dependencies` in `pyproject.toml`, keep `v13` untouched, and push updated code + `HANDOFF_FOR_AI.md` to GitHub after each milestone.

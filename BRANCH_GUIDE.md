# Branch: `ablation/no-online-estimator`

**Phase 4 — Controlled Baseline 3:** *Ours w/o Online Estimator* on Heterogeneous Non-Planar & Step-Change Stiffness Terrains.

Running default `Mjlab-Contact-SlopeSoft-Unitree-Go2` on this branch runs the exact Phase 2+3 heterogeneous terrain environment (`Undulating 20°`, `Split-Stiffness`, `Step-Change Stiffness`, dynamic $d_{\text{sink,dyn},i}$, duration curriculum $S \in [0.25, 0.55]$) using a plain GRU `RNNModel` + standard `PPO` **without** the Phase 1 online terrain/compliance estimator head or supervised `L_est` loss.

## Quick GPU VPS Commands (3 seeds from `model_7800.pt`)
```bash
export UV_NO_SYNC=1
for SEED in 42 43 44; do
  uv run --no-sync contact-train Mjlab-Contact-SlopeSoft-Unitree-Go2 \
    --resume-from <path/to/model_7800.pt> --agent.seed $SEED
done
uv run --no-sync contact-eval-hetero --task Mjlab-Contact-SlopeSoft-Unitree-Go2 --checkpoint best
```

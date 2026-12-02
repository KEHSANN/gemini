# Branch: `ablation/no-sink-forgiveness`

**Phase 4 — Controlled Baseline 2:** *Ours w/o Sink Forgiveness* ($d_{\text{sink}} = 0$ and `calf2_collision` penalized).

Running default `Mjlab-Contact-SlopeSoft-Unitree-Go2` on this branch disables only $d_{\text{sink}}$ and the `calf2` lower-ankle exemption while keeping all other rewards, curriculum, critic, and estimator identical. `contact-diagnose` automatically records **Foot-Pulling Instability** (`foot_pulling_force_osc_n`, `stance_chatter_hz`) and `hold_error_cm` on soft spongy ground.

## Quick GPU VPS Commands (3 seeds from `model_7800.pt`)
```bash
export UV_NO_SYNC=1
for SEED in 42 43 44; do
  uv run --no-sync contact-train Mjlab-Contact-SlopeSoft-Unitree-Go2 \
    --resume-from <path/to/model_7800.pt> --agent.seed $SEED
done
uv run --no-sync contact-diagnose --task Mjlab-Contact-SlopeSoft-Unitree-Go2 --checkpoint best
```

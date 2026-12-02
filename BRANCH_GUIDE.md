# Branch: `ablation/paper-rewards-slopesoft`

**Phase 4 — Controlled Baseline 1:** *Exact L4DC-2026 Paper Rewards + Our Curriculum & 99-dim Asymmetric Critic*.

Running default `Mjlab-Contact-SlopeSoft-Unitree-Go2` on this branch runs raw Omar & Khadiv (L4DC 2026) Eq. 1–3 rewards (no 3D cycloidal swing arch, no in-air gate, no `premature_contact`, no `foot_clearance`, no $d_{\text{sink}}$, no `calf2` exemption) on the **exact same `SlopeSoft` terrain generator, curriculum, ground compliance randomization, and 99-dim Asymmetric Critic** as Ours.

## Quick GPU VPS Commands (3 seeds from `model_7800.pt`)
```bash
export UV_NO_SYNC=1
for SEED in 42 43 44; do
  uv run --no-sync contact-train Mjlab-Contact-SlopeSoft-Unitree-Go2 \
    --resume-from <path/to/model_7800.pt> --agent.seed $SEED
done
uv run --no-sync contact-diagnose --task Mjlab-Contact-SlopeSoft-Unitree-Go2 --checkpoint best
```

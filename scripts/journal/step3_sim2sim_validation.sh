#!/usr/bin/env bash
# Priority Step 3: Phase 5 Zero-Shot Cross-Solver & Mechanical Spring-Damper Tile Validation
set -euo pipefail

export UV_NO_SYNC=1
CKPT="${CKPT:?Set CKPT=/path/to/best.pt (or exported/policy.onnx)}"
OUT_DIR="${OUT_DIR:-journal_results/step3_sim2sim}"

echo "=== [Step 3] Running Phase 5 Zero-Shot C-MuJoCo Sim-to-Sim Suite ==="
uv run --no-sync contact-sim2sim \
  --checkpoint "$CKPT" \
  --episode-s 8.0 \
  --out-dir "$OUT_DIR"

echo "[DONE] Phase 5 Sim-to-Sim tables & plots saved under $OUT_DIR"

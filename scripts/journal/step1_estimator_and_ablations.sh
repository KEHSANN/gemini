#!/usr/bin/env bash
# Priority Step 1: Phase 1 (Online Estimator) + Phase 4 Baseline 1 (Paper Rewards on our Curriculum/Critic)
set -euo pipefail

export UV_NO_SYNC=1
BASE_CKPT="${BASE_CKPT:?Set BASE_CKPT=/path/to/model_7800.pt}"
ITERS="${ITERS:-10000}"
SEEDS=(42 43 44)
OUT_ROOT="${OUT_ROOT:-journal_results/step1}"
mkdir -p "$OUT_ROOT"

OURS_CSVS=()
PAPER_CSVS=()

for SEED in "${SEEDS[@]}"; do
  echo "=== [Step 1] Training Ours (Phases 1+3) | seed=$SEED ==="
  uv run --no-sync contact-train Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2 \
    --resume-from "$BASE_CKPT" \
    --agent.seed "$SEED" \
    --agent.max-iterations "$ITERS" \
    --agent.run-name "journal_ours_s${SEED}"

  OURS_DIR="$OUT_ROOT/diag_ours_s${SEED}"
  uv run --no-sync contact-diagnose \
    --task Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2 \
    --checkpoint best \
    --run-root runs/go2_contact_journal \
    --out-dir "$OURS_DIR" \
    --render-videos "$([ "$SEED" = "42" ] && echo True || echo False)"
  OURS_CSVS+=("$OURS_DIR/diagnostic_report.csv")

  if [ "$SEED" = "42" ]; then
    uv run --no-sync contact-eval-estimator \
      --task Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2 \
      --checkpoint best \
      --run-root runs/go2_contact_journal \
      --out-dir "$OUT_ROOT/estimator_transition_s42"
  fi

  echo "=== [Step 1] Training Baseline 1 (Paper Rewards + Our Curriculum & Critic) | seed=$SEED ==="
  uv run --no-sync contact-train Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2 \
    --resume-from "$BASE_CKPT" \
    --agent.seed "$SEED" \
    --agent.max-iterations "$ITERS" \
    --agent.run-name "ablation_paper_s${SEED}"

  PAPER_DIR="$OUT_ROOT/diag_paper_s${SEED}"
  uv run --no-sync contact-diagnose \
    --task Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2 \
    --checkpoint best \
    --run-root runs/go2_ablation_paper_rewards \
    --out-dir "$PAPER_DIR" \
    --render-videos False
  PAPER_CSVS+=("$PAPER_DIR/diagnostic_report.csv")
done

IFS=','; OURS_STR="${OURS_CSVS[*]}"; PAPER_STR="${PAPER_CSVS[*]}"; unset IFS
uv run --no-sync contact-aggregate-ablations \
  --method "Ours (Estimator + DynSink)=$OURS_STR" \
  --method "Paper Rewards + Our Curr/Critic=$PAPER_STR" \
  --out-dir "$OUT_ROOT/tables_step1"

echo "[DONE] Step 1 results saved under $OUT_ROOT"

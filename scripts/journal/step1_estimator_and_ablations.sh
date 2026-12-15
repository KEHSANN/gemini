#!/usr/bin/env bash
# Priority Step 1: Phase 1 (Online Estimator) + Phase 4 Baseline 1 (Paper Rewards on our Curriculum/Critic)
set -euo pipefail

export UV_NO_SYNC=1
BASE_CKPT="${BASE_CKPT:?Set BASE_CKPT=/path/to/model_7800.pt}"
ITERS="${ITERS:-10000}"
SEEDS=(42 43 44)
OUT_ROOT="${OUT_ROOT:-journal_results/step1}"
mkdir -p "$OUT_ROOT"

resolve_seed_run() {
  local exp_root="$1"
  local run_tag="$2"
  local match
  match=$(ls -dt "${exp_root}"/*_"${run_tag}" "${exp_root}"/*_"${run_tag}"-* 2>/dev/null | head -n 1 || true)
  if [ -z "$match" ]; then
    echo "[ERROR] Could not find run directory matching ${exp_root}/*_${run_tag}" >&2
    exit 1
  fi
  printf '%s\n' "$match"
}

OURS_CSVS=()
PAPER_CSVS=()

for SEED in "${SEEDS[@]}"; do
  echo "=== [Step 1] Training Ours (Unified 12-Col Hetero-Journal) | seed=$SEED ==="
  uv run --no-sync contact-train Mjlab-Contact-Hetero-Journal-Unitree-Go2 \
    --resume-from "$BASE_CKPT" \
    --agent.seed "$SEED" \
    --agent.max-iterations "$ITERS" \
    --agent.run-name "journal_ours_s${SEED}"

  OURS_RUN=$(resolve_seed_run "runs/go2_contact_hetero_journal" "journal_ours_s${SEED}")
  OURS_DIR="$OUT_ROOT/diag_ours_s${SEED}"
  uv run --no-sync contact-diagnose \
    --task Mjlab-Contact-Hetero-Journal-Unitree-Go2 \
    --checkpoint "${OURS_RUN}:best" \
    --out-dir "$OURS_DIR" \
    --render-videos "$([ "$SEED" = "42" ] && echo True || echo False)"
  OURS_CSVS+=("$OURS_DIR/diagnostic_report.csv")

  if [ "$SEED" = "42" ]; then
    uv run --no-sync contact-eval-estimator \
      --task Mjlab-Contact-Hetero-Journal-Unitree-Go2 \
      --checkpoint "${OURS_RUN}:best" \
      --out-dir "$OUT_ROOT/estimator_transition_s42"
  fi

  echo "=== [Step 1] Training Baseline 1 (Paper Rewards + Our Curriculum & Critic) | seed=$SEED ==="
  uv run --no-sync contact-train Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2 \
    --resume-from "$BASE_CKPT" \
    --agent.seed "$SEED" \
    --agent.max-iterations "$ITERS" \
    --agent.run-name "ablation_paper_s${SEED}"

  PAPER_RUN=$(resolve_seed_run "runs/go2_ablation_paper_rewards" "ablation_paper_s${SEED}")
  PAPER_DIR="$OUT_ROOT/diag_paper_s${SEED}"
  uv run --no-sync contact-diagnose \
    --task Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2 \
    --checkpoint "${PAPER_RUN}:best" \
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

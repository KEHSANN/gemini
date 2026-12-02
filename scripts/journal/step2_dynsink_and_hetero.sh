#!/usr/bin/env bash
# Priority Step 2: Phase 3 (Sinkage Analysis & Fig. 6 Fix) + Phase 2 (Heterogeneous Terrains) + Baselines 2 & 3
set -euo pipefail

export UV_NO_SYNC=1
BASE_CKPT="${BASE_CKPT:?Set BASE_CKPT=/path/to/model_7800.pt}"
ITERS="${ITERS:-10000}"
SEEDS=(42 43 44)
OUT_ROOT="${OUT_ROOT:-journal_results/step2}"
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

HETERO_CSVS=()
NOEST_CSVS=()
NOSINK_CSVS=()

for SEED in "${SEEDS[@]}"; do
  echo "=== [Step 2] Training Full Heterogeneous Journal Model (Phases 1+2+3) | seed=$SEED ==="
  uv run --no-sync contact-train Mjlab-Contact-Hetero-Journal-Unitree-Go2 \
    --resume-from "$BASE_CKPT" \
    --agent.seed "$SEED" \
    --agent.max-iterations "$ITERS" \
    --agent.run-name "hetero_full_s${SEED}"

  HETERO_RUN=$(resolve_seed_run "runs/go2_contact_hetero_journal" "hetero_full_s${SEED}")
  H_DIR="$OUT_ROOT/hetero_full_s${SEED}"
  uv run --no-sync contact-eval-hetero \
    --task Mjlab-Contact-Hetero-Journal-Unitree-Go2 \
    --checkpoint "${HETERO_RUN}:best" \
    --out-dir "$H_DIR" \
    --render-videos "$([ "$SEED" = "42" ] && echo True || echo False)"
  HETERO_CSVS+=("$H_DIR/heterogeneous_report.csv")

  if [ "$SEED" = "42" ]; then
    uv run --no-sync contact-analyze-sinkage \
      --task Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2 \
      --checkpoint "${HETERO_RUN}:best" \
      --out-dir "$OUT_ROOT/sinkage_analysis_s42"

    uv run --no-sync contact-diagnose \
      --task Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2 \
      --checkpoint "${HETERO_RUN}:best" \
      --out-dir "$OUT_ROOT/fig6_and_40regimes_s42" \
      --render-videos True
  fi

  echo "=== [Step 2] Training Baseline 2 (Ours w/o Sink Forgiveness) | seed=$SEED ==="
  uv run --no-sync contact-train Mjlab-Contact-Ablation-NoSinkForgive-Unitree-Go2 \
    --resume-from "$BASE_CKPT" \
    --agent.seed "$SEED" \
    --agent.max-iterations "$ITERS" \
    --agent.run-name "ablation_nosink_s${SEED}"

  NOSINK_RUN=$(resolve_seed_run "runs/go2_ablation_no_sink_forgive" "ablation_nosink_s${SEED}")
  NS_DIR="$OUT_ROOT/diag_nosink_s${SEED}"
  uv run --no-sync contact-diagnose \
    --task Mjlab-Contact-Ablation-NoSinkForgive-Unitree-Go2 \
    --checkpoint "${NOSINK_RUN}:best" \
    --out-dir "$NS_DIR" \
    --render-videos False
  NOSINK_CSVS+=("$NS_DIR/diagnostic_report.csv")

  echo "=== [Step 2] Training Baseline 3 (Heterogeneous w/o Online Estimator) | seed=$SEED ==="
  uv run --no-sync contact-train Mjlab-Contact-Ablation-NoEstimator-Unitree-Go2 \
    --resume-from "$BASE_CKPT" \
    --agent.seed "$SEED" \
    --agent.max-iterations "$ITERS" \
    --agent.run-name "ablation_noest_s${SEED}"

  NOEST_RUN=$(resolve_seed_run "runs/go2_ablation_no_estimator" "ablation_noest_s${SEED}")
  NE_DIR="$OUT_ROOT/hetero_noest_s${SEED}"
  uv run --no-sync contact-eval-hetero \
    --task Mjlab-Contact-Ablation-NoEstimator-Unitree-Go2 \
    --checkpoint "${NOEST_RUN}:best" \
    --out-dir "$NE_DIR" \
    --render-videos False
  NOEST_CSVS+=("$NE_DIR/heterogeneous_report.csv")
done

IFS=','; H_STR="${HETERO_CSVS[*]}"; NE_STR="${NOEST_CSVS[*]}"; NS_STR="${NOSINK_CSVS[*]}"; unset IFS
uv run --no-sync contact-aggregate-ablations \
  --method "Ours Full (w/ Online Estimator)=$H_STR" \
  --method "Ours w/o Online Estimator=$NE_STR" \
  --out-dir "$OUT_ROOT/tables_hetero_estimator_ablation"

uv run --no-sync contact-aggregate-ablations \
  --method "Ours w/o Sink Forgiveness (d_sink=0)=$NS_STR" \
  --out-dir "$OUT_ROOT/tables_nosink_instability"

echo "[DONE] Step 2 results saved under $OUT_ROOT"

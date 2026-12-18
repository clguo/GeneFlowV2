#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 SHARD_INDEX" >&2
  exit 2
fi

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
GENERATOR=${GENERATOR:-$PROJECT/HEST1K/generate_geneflowv4_full_validation_shard.py}
HES_ROOT=$PROJECT/HEST1K/paired_377_fullsamples_v2
CHECKPOINT=$PROJECT/HEST1K/geneflowv4_fullsamples_training/checkpoints/checkpoint_epoch_12.pt
OUTPUT_ROOT=$PROJECT/HEST1K/geneflowv4_epoch12_full_validation_cfg2_seed1000_euler50_20shards
SUBMITTER=$PROJECT/HEST1K/submit_geneflowv4_epoch12_validation_shard.sh
SHARD_INDEX=$1
SHARD_COUNT=20
LOG_ROOT=$OUTPUT_ROOT/logs

if ! [[ "$SHARD_INDEX" =~ ^[0-9]+$ ]] || (( SHARD_INDEX < 0 || SHARD_INDEX >= SHARD_COUNT )); then
  echo "SHARD_INDEX must be between 0 and 19" >&2
  exit 2
fi

mkdir -p "$LOG_ROOT"
cd "$PROJECT"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')
case "$GPU_NAME" in
  *H100*) BATCH_SIZE=${BATCH_SIZE:-8} ;;
  *A100*) BATCH_SIZE=${BATCH_SIZE:-6} ;;
  *L40S*) BATCH_SIZE=${BATCH_SIZE:-4} ;;
  *A40*)  BATCH_SIZE=${BATCH_SIZE:-4} ;;
  *V100*) BATCH_SIZE=${BATCH_SIZE:-2} ;;
  *)      BATCH_SIZE=${BATCH_SIZE:-2} ;;
esac
MAX_HOURS=${MAX_HOURS:-23.3}

echo "Starting shard $SHARD_INDEX on ${HOSTNAME} / ${GPU_NAME}; batch=${BATCH_SIZE}"
set +e
"$PYTHON" -B "$GENERATOR" \
  --hest-root "$HES_ROOT" \
  --checkpoint "$CHECKPOINT" \
  --output-root "$OUTPUT_ROOT" \
  --shard-index "$SHARD_INDEX" \
  --shard-count "$SHARD_COUNT" \
  --generation-seed 1000 \
  --guidance-scale 2 \
  --steps 50 \
  --batch-size "$BATCH_SIZE" \
  --num-workers 2 \
  --max-hours "$MAX_HOURS"
status=$?
set -e

if [[ "$status" -eq 75 ]]; then
  if [[ -n "${LSB_JOBID:-}" ]]; then
    echo "Shard $SHARD_INDEX reached its time limit; submitting a continuation to $LSB_QUEUE."
    "$SUBMITTER" "$SHARD_INDEX" "$LSB_QUEUE" | tee -a "$OUTPUT_ROOT/continuations.log"
  else
    echo "Shard $SHARD_INDEX is resumable but interactive sessions are not auto-resubmitted."
  fi
elif [[ "$status" -ne 0 ]]; then
  echo "Shard $SHARD_INDEX failed with status $status; no continuation submitted." >&2
  exit "$status"
fi

#!/bin/bash
#BSUB -q c02516
#BSUB -m n-62-18-13
#BSUB -J p1_mb_newcf_gf
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process:mig=1/1"
#BSUB -W 24:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/p1_mb_newcf_gf_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/p1_mb_newcf_gf_%J.err

set -Euo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
SUITE=$PROJECT/eval/finaleval/p1/newcf
PANEL=$SUITE/results_multiblock/panel
RUN_ROOT=$SUITE/results_multiblock/runs
SELF=$PROJECT/eval/finaleval/p1/submit_multiblock_newcf_a100_bsub.sh
LOG_ROOT=$PROJECT/eval/finaleval/p1/logs/p1_mb_newcf_gf_${LSB_JOBID:-manual}
STATUS=$LOG_ROOT/status.tsv
START_SECONDS=$SECONDS
MAX_SECONDS=84000

mkdir -p "$LOG_ROOT"
cd "$PROJECT"
export PERTURBFLOW_P1_EXPERIMENT_VARIANT=multiblock_20261007
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

record() {
  printf '%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$1" "$2" | tee -a "$STATUS"
}

continue_job() {
  record CONTINUE "submitting_next_slice"
  bsub < "$SELF" | tee -a "$RUN_ROOT/continuations.log"
  exit 0
}

record RUN_BEGIN "host=$(hostname) device=${CUDA_VISIBLE_DEVICES:-unset} variant=$PERTURBFLOW_P1_EXPERIMENT_VARIANT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$STATUS"

test -s "$PANEL/pair_protocol.json"
test -s "$PANEL/pair_manifest.csv"

for shard in {0..11}; do
  printf -v shard_name '%02d' "$shard"
  run=$RUN_ROOT/geneflow_cfg1/shard_$shard_name
  if [[ -s "$run/generation_complete.json" ]]; then
    record SKIP "shard_$shard_name complete"
    continue
  fi
  remaining=$((MAX_SECONDS - (SECONDS - START_SECONDS)))
  if (( remaining < 1800 )); then
    continue_job
  fi
  extra=()
  if [[ -d "$run" ]]; then
    extra=(--overwrite)
  fi
  record START "shard_$shard_name"
  set +e
  timeout --signal=TERM --kill-after=60s "${remaining}s" \
    "$PYTHON" -B "$SUITE/generate.py" \
      --condition geneflow_cfg1 \
      --shard-index "$shard" \
      --shard-count 12 \
      --panel-dir "$PANEL" \
      --output-root "$RUN_ROOT" \
      --steps 50 \
      --batch-size 1 \
      --device cuda \
      "${extra[@]}" \
      >"$LOG_ROOT/shard_${shard_name}.log" 2>&1
  status=$?
  set -e
  if [[ "$status" -eq 124 ]]; then
    continue_job
  elif [[ "$status" -ne 0 ]]; then
    record "FAILED($status)" "shard_$shard_name"
    tail -100 "$LOG_ROOT/shard_${shard_name}.log" || true
    exit "$status"
  fi
  test -s "$run/generation_complete.json"
  record DONE "shard_$shard_name"
done

record RUN_COMPLETE "all_12_shards"


#!/bin/bash

set -euo pipefail

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
EXPERIMENT_DIR="$PROJECT_DIR/eval/finaleval/c1/withintypecontrol"
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
LOG="$EXPERIMENT_DIR/logs/evaluate_h100sh_${LSB_JOBID:-manual}.out"

cd "$PROJECT_DIR"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec > >(tee -a "$LOG") 2>&1

echo "host=$(hostname) job=${LSB_JOBID:-manual}; evaluating all 24 generated runs sequentially"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader

if ! jq -e '.passed == true' \
  "$EXPERIMENT_DIR/results/evaluator_audit/claim_gate.json" >/dev/null
then
  echo "Refusing to evaluate generated images: the frozen real-image evaluator audit did not pass." >&2
  exit 1
fi

for condition in geneflow_cfg1 geneflowv4_cfg1 geneflowv4_cfg2; do
  for generation_seed in 1000 2000 3000 4000 5000 6000 7000 8000; do
    echo "starting condition=$condition seed=$generation_seed"
    "$PYTHON" -B "$EXPERIMENT_DIR/evaluate.py" \
      --mode generated \
      --condition "$condition" \
      --generation-seed "$generation_seed" \
      --batch-size 32 \
      --num-workers 8 \
      --device cuda
  done
done

echo "Completed all 24 generated within-type RNA evaluations."

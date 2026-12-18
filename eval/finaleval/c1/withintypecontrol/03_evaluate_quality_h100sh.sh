#!/bin/bash

set -euo pipefail

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
EXPERIMENT_DIR="$PROJECT_DIR/eval/finaleval/c1/withintypecontrol"
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
LOG="$EXPERIMENT_DIR/logs/quality_h100sh_${LSB_JOBID:-manual}.out"

cd "$PROJECT_DIR"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec > >(tee -a "$LOG") 2>&1

echo "host=$(hostname) job=${LSB_JOBID:-manual}; running full-patch UNI2-h quality evaluation"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader

"$PYTHON" -B "$EXPERIMENT_DIR/evaluate_quality.py" \
  --device cuda \
  --batch-size 32 \
  --num-workers 8 \
  --fid-resamples 100 \
  --kid-subsets 100

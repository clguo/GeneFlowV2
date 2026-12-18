#!/usr/bin/env bash
# Run the GeneFlowV2 (epoch 12) HEST-1k nine-metric evaluation inside an
# interactive GPU session (a100sh / voltash / sxm2sh share their GPUs).
# Picks the visible GPU with the least memory in use, then runs all stages.
# Launch from a login node, e.g.:
#   tmux new -d -s gfv2_hest9 'bsub -q gpua100i -app amperesh -gpu "num=2:mode=shared" -n 8 \
#     -R "span[hosts=1] rusage[mem=6GB]" -Is -J gfv2_hest9 bash <this script>'
set -Eeuo pipefail
PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
OUT=$PROJECT/eval/finaleval/hest1k/results/geneflowv2_fullsamples_epoch12
LOG=$OUT/interactive_$(date +%Y%m%d_%H%M%S)_${HOSTNAME}.log
mkdir -p "$OUT"
cd "$PROJECT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$GPU
GPU_NAME=$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader)
case "$GPU_NAME" in
  *A100*|*H100*) BATCH=${BATCH:-32} ;;
  *)             BATCH=${BATCH:-16} ;;
esac
{
  echo "host=${HOSTNAME} gpu=${GPU} (${GPU_NAME}) batch=${BATCH} start=$(date -Is)"
  nvidia-smi -i "$GPU" --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
} | tee -a "$LOG"
"$PYTHON" -B eval/finaleval/hest1k/evaluate_geneflowv2_fullsamples_9metrics.py \
  --stage all --device cuda --image-batch-size "$BATCH" --num-workers 6 2>&1 | tee -a "$LOG"
echo "finished=$(date -Is)" | tee -a "$LOG"

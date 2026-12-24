#!/usr/bin/env bash
# Generate the TENX125 zero-shot panel on one interactive multi-GPU session.
# Uses the least-loaded visible GPUs: GeneFlowV2 shards 0..2 on three GPUs and
# GeneFlow on a fourth. Both generators are resumable (existing PNGs are kept),
# so rerunning this script continues where it stopped.
# Launch from a login node, e.g. (sxm2sh node, 4x V100 32GB):
#   tmux new -d -s tenx125_gen 'bsub -q gpuvoltasxm2i -app voltash -gpu "num=4:mode=shared" -n 12 \
#     -R "span[hosts=1] rusage[mem=4GB]" -Is -J tenx125_gen bash <this script>'
set -Euo pipefail
PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
R=$PROJECT/HEST1K/tenx125_zeroshot_v1
LOGS=$R/logs; mkdir -p "$LOGS"
STAMP=$(date +%Y%m%d_%H%M%S)
cd "$PROJECT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
MAX_HOURS=${MAX_HOURS:-22}

mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | cut -d, -f1 | tr -d ' ')
echo "host=${HOSTNAME} gpus(least used first)=${GPUS[*]} start=$(date -Is)" | tee "$LOGS/launch_${STAMP}.log"
if (( ${#GPUS[@]} < 4 )); then echo "need 4 GPUs, found ${#GPUS[@]}" >&2; exit 1; fi

pids=()
for shard in 0 1 2; do
  CUDA_VISIBLE_DEVICES=${GPUS[$shard]} "$PYTHON" -B "$R/generate_geneflowv2_tenx125.py" \
    --hest-root "$R" \
    --checkpoint "$PROJECT/HEST1K/geneflowv2_fullsamples_training/checkpoints/checkpoint_epoch_12.pt" \
    --output-root "$R/generated_geneflowv2_e12_cfg2_seed1000_euler50" \
    --shard-index "$shard" --shard-count 3 --generation-seed 1000 --guidance-scale 2 --steps 50 \
    --batch-size 4 --num-workers 2 --max-hours "$MAX_HOURS" \
    > "$LOGS/geneflowv2_shard${shard}_${STAMP}.log" 2>&1 &
  pids+=($!)
done
CUDA_VISIBLE_DEVICES=${GPUS[3]} "$PYTHON" -B "$R/generate_geneflow_tenx125.py" \
  --hest-root "$R" \
  --training-root "$PROJECT/HEST1K/geneflow_fullsamples_training" \
  --output-dir "$R/generated_geneflow_cfg2_seed1000_euler50" \
  --generation-seed 1000 --guidance-scale 2 --steps 50 --batch-size 8 --num-workers 2 --max-hours "$MAX_HOURS" \
  > "$LOGS/geneflow_${STAMP}.log" 2>&1 &
pids+=($!)

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
echo "all generators finished status=${status} end=$(date -Is)" | tee -a "$LOGS/launch_${STAMP}.log"
exit "$status"

#!/bin/bash
# Generate the guarded validation images for C1, C2 or P1 with the settings used on our cluster:
# rectified/geneflowv4_evaluate_image_quality.py --stage generate, EMA weights, generation seed 1000,
# selection seed 42, per-sample adaptive DOPRI5 (50 nominal steps, initial dt 0.01, rtol 1e-3,
# atol 1e-4), classifier-free guidance 2.0. These are the arguments of eval/CFG2/run_stage.sh (C1),
# eval/finaleval/c2/generate_geneflowv4_cfg2.py (C2) and
# eval/finaleval/p1/run_generate_geneflowv4_k128_multiblock_shard_a100.sh (P1).
#
# Usage:
#   bash scripts/generate_xenium.sh DATASET CHECKPOINT ADATA IMAGE_PATHS SPLIT OUTPUT_DIR
#   DATASET is C1, C2 or P1. Optional environment variables:
#     GUIDANCE_SCALE (default 2.0; the paper also reports 1.0)
#     MAX_SAMPLES    (default -1 = the whole validation split)
set -euo pipefail
if [ "$#" -ne 6 ]; then
  sed -n '2,16p' "$0"; exit 2
fi
DATASET=$1 CHECKPOINT=$2 ADATA=$3 IMAGE_PATHS=$4 SPLIT=$5 OUTPUT=$6
case "$DATASET" in
  C1|C2) BATCH=4 ;;
  P1) BATCH=8 ;;
  *) echo "DATASET must be C1, C2 or P1" >&2; exit 2 ;;
esac
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
python rectified/geneflowv4_evaluate_image_quality.py \
  --model_path "$CHECKPOINT" \
  --adata "$ADATA" \
  --image_paths "$IMAGE_PATHS" \
  --split_manifest "$SPLIT" \
  --output_dir "$OUTPUT" \
  --stage generate \
  --max_samples "${MAX_SAMPLES:--1}" \
  --selection_seed 42 \
  --generation_seeds 1000 \
  --solver dopri5 \
  --gen_steps 50 \
  --dopri5_initial_dt 0.01 \
  --dopri5_rtol 0.001 \
  --dopri5_atol 0.0001 \
  --guidance_scale "${GUIDANCE_SCALE:-2.0}" \
  --batch_size "$BATCH" \
  --metric_batch_size "$BATCH" \
  --num_workers 4 \
  --device cuda \
  --skip_inception \
  --skip_lpips \
  --skip_uni2h

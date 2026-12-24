#!/bin/bash
set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
ROOT=$PROJECT/eval/finaleval/p1
EVALUATOR=$ROOT/evaluate_geneflowv2_k128_multiblock_9metrics.py
SOURCE=$ROOT/results/geneflowv2_k128_multiblock_best_epoch16_splitseed424242/seed_1000_dopri5_cfg2_bs8_parallel2
OUTPUT=$ROOT/results/geneflowv2_k128_multiblock_best_epoch16_splitseed424242/seed_1000_dopri5_cfg2_bs8_parallel2_9metrics_fullpatch
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
IMAGE_BATCH_SIZE=${IMAGE_BATCH_SIZE:-8}
RNA_BATCH_SIZE=${RNA_BATCH_SIZE:-8}
NUM_WORKERS=${NUM_WORKERS:-8}

mkdir -p "$ROOT/logs" "$OUTPUT"
cd "$PROJECT"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
ulimit -c 0

for required in \
  "$EVALUATOR" \
  "$ROOT/evaluate_geneflow_multiblock_9metrics.py" \
  "$PROJECT/eval/finaleval/c1/finaleval_core.py" \
  "$PROJECT/pretrained/UNI2-h/pytorch_model.bin" \
  "$PROJECT/processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad" \
  "$PROJECT/processed_data/derived/p1_singlecell/cell_image_paths.json" \
  "$ROOT/he2rna/splits/p1_he2rna_outer_multiblock_stratified_80_20_seed424242.json" \
  "$ROOT/he2rna/splits/p1_he2rna_inner_multiblock_stratified_90_10_seed31416.json" \
  "$ROOT/he2rna/results/uni2h_last2_full_patch_multiblock_stratified_v1_seed1701/best_he2rna_validator.pt" \
  "$ROOT/he2rna/results/uni2h_last2_full_patch_multiblock_stratified_v1_seed1701/training_protocol.json" \
  "$ROOT/he2rna/results/uni2h_last2_full_patch_multiblock_stratified_v1_seed1701/training_complete.json" \
  "$SOURCE/generation_complete.json" \
  "$SOURCE/generation_protocol.json" \
  "$SOURCE/pairs_manifest.csv"
do
  if [[ ! -s "$required" ]]; then
    echo "Missing or empty required file: $required" >&2
    exit 1
  fi
done

"$PYTHON" -c "import anndata, cv2, lpips, numpy, scipy, skimage, timm, torch, torchvision, tqdm; from PIL import Image"
"$PYTHON" -m py_compile "$EVALUATOR" "$ROOT/evaluate_geneflow_multiblock_9metrics.py"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"$PYTHON" -B "$EVALUATOR" \
  --source-run "$SOURCE" --output-dir "$OUTPUT" \
  --validate-only --device cuda

if [[ ! -s "$OUTPUT/image_metrics_complete.json" ]]; then
  "$PYTHON" -B "$EVALUATOR" \
    --source-run "$SOURCE" --output-dir "$OUTPUT" \
    --stage image --device cuda \
    --image-batch-size "$IMAGE_BATCH_SIZE" --num-workers "$NUM_WORKERS"
else
  echo "Reusing completed P1 GeneFlowV2 image metrics: $OUTPUT/image_metrics_complete.json"
fi

if [[ ! -s "$OUTPUT/rna_metrics_complete.json" ]]; then
  "$PYTHON" -B "$EVALUATOR" \
    --source-run "$SOURCE" --output-dir "$OUTPUT" \
    --stage rna --device cuda \
    --rna-batch-size "$RNA_BATCH_SIZE" --num-workers "$NUM_WORKERS" --use-amp
else
  echo "Reusing completed P1 GeneFlowV2 RNA metrics: $OUTPUT/rna_metrics_complete.json"
fi

"$PYTHON" -B "$EVALUATOR" \
  --source-run "$SOURCE" --output-dir "$OUTPUT" \
  --stage finalize --device cuda

for artifact in \
  evaluation_complete.json \
  evaluation_protocol.json \
  final_metrics.csv \
  final_metrics.json \
  final_metrics_row.tex \
  image_metrics_complete.json \
  rna_metrics_complete.json
do
  if [[ ! -s "$OUTPUT/$artifact" ]]; then
    echo "Missing or empty final-evaluation artifact: $OUTPUT/$artifact" >&2
    exit 1
  fi
done

echo "P1 latest-split GeneFlowV2 nine-metric evaluation complete: $OUTPUT"

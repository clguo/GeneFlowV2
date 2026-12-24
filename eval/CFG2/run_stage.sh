#!/bin/bash
set -Eeo pipefail
set +u
if [ "$#" -ne 1 ] || { [ "$1" != "generate" ] && [ "$1" != "metrics" ]; }; then
  echo "Usage: bash run_stage.sh {generate|metrics}" >&2
  exit 2
fi
STAGE=$1
CFG_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CFG_NAME=$(basename "$CFG_DIR")
CFG_NUMBER=${CFG_NAME#CFG}
if [[ ! "$CFG_NUMBER" =~ ^[234]$ ]]; then
  echo "This runner must remain under eval/CFG2, eval/CFG3, or eval/CFG4." >&2
  exit 2
fi

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
BASE=$PROJECT_DIR/processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE
INPUT=$BASE/cell_patch_256_aux/input
ADATA=$BASE/adata.h5ad
IMAGE_PATHS=$INPUT/cell_image_paths.json
SPLIT=$PROJECT_DIR/h100_results/splits/c1_spatial_80_20_seed42.json
TRAIN_ROOT=$PROJECT_DIR/h100_results/geneflowv2_expression_routed_spatial_80_20
MODEL=$TRAIN_ROOT/checkpoints/best_checkpoint.pt
LATEST=$TRAIN_ROOT/checkpoints/latest_checkpoint.pt
RUN_CONFIG=$TRAIN_ROOT/geneflowv2_config.json
UNI2H_MODEL_PATH=$PROJECT_DIR/pretrained/UNI2-h
EVALUATOR=$CFG_DIR/evaluate_image_quality.py
GENERATION_SEED=1000
OUTPUT=$CFG_DIR/results/seed_1000_dopri5_cfg${CFG_NUMBER}
GUIDANCE_SCALE=${CFG_NUMBER}.0

mkdir -p "$CFG_DIR/logs" "$CFG_DIR/results" "$CFG_DIR/run_records"
source ~/.bashrc || true
conda activate geneflow || exit 1
cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg

for required_file in "$MODEL" "$LATEST" "$RUN_CONFIG" "$ADATA" "$IMAGE_PATHS" "$SPLIT" "$UNI2H_MODEL_PATH/pytorch_model.bin" "$EVALUATOR"; do
  if [ ! -f "$required_file" ]; then
    echo "Missing required file: $required_file" >&2
    exit 1
  fi
done
if [ "$STAGE" = "metrics" ]; then
  test -f "$OUTPUT/generation_complete.json"
fi

python -c "import anndata, cv2, lpips, numpy, scipy, skimage, sklearn, tifffile, timm, torch, torchvision, tqdm; from PIL import Image"
python -m py_compile "$EVALUATOR" "$PROJECT_DIR/rectified/geneflowv2_evaluate_image_quality.py" "$PROJECT_DIR/eval/validate_model_checkpoint.py"
echo "Full GeneFlowV2 | stage=$STAGE | CFG=$GUIDANCE_SCALE | seed=$GENERATION_SEED | output=$OUTPUT"

python "$EVALUATOR" \
  --expected_variant full_v2 --model_path "$MODEL" --adata "$ADATA" \
  --image_paths "$IMAGE_PATHS" --split_manifest "$SPLIT" --output_dir "$OUTPUT" \
  --stage "$STAGE" --max_samples -1 --selection_seed 42 \
  --generation_seeds "$GENERATION_SEED" --solver dopri5 --gen_steps 50 \
  --dopri5_initial_dt 0.01 --dopri5_rtol 0.001 --dopri5_atol 0.0001 \
  --guidance_scale "$GUIDANCE_SCALE" --batch_size 4 --metric_batch_size 4 \
  --num_workers 4 --lpips_net alex --kid_subset_size 1000 \
  --kid_num_subsets 50 --kid_seed 42 --uni2h_model_path "$UNI2H_MODEL_PATH" \
  --device cuda

if [ "$STAGE" = "generate" ]; then
  test -f "$OUTPUT/generation_complete.json"
else
  test -f "$OUTPUT/metrics_complete.json"
  test -f "$OUTPUT/evaluation_summary.json"
  python -m json.tool "$OUTPUT/evaluation_summary.json"
fi

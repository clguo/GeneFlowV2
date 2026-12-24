#!/bin/bash
#BSUB -q gpuh100
#BSUB -J gf_split_audit
#BSUB -n 4
#BSUB -W 04:00
#BSUB -R "rusage[mem=48GB]"
#BSUB -B
#BSUB -N
#BSUB -o official_geneflow_split_audit_%J.out
#BSUB -e official_geneflow_split_audit_%J.err

# This is a CPU audit; no GPU is requested.
# Submit:
#   bsub < audit_official_geneflow_spatial_leakage_bsub.sh

source ~/.bashrc
conda activate geneflow

PROJECT_DIR="${PROJECT_DIR:-/work3/chagu/extraspace/iclr2027/PerturbFlow}"
BASE="${BASE:-$PROJECT_DIR/processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE}"
INPUT="${INPUT:-$BASE/cell_patch_256_aux/input}"
V2_ROOT="${V2_ROOT:-$PROJECT_DIR/h100_results/geneflowv2_expression_routed_spatial_80_20}"
V2_SPLIT="${V2_SPLIT:-$PROJECT_DIR/h100_results/splits/c1_spatial_80_20_seed42.json}"
OFFICIAL_DIR="${OFFICIAL_DIR:-$PROJECT_DIR/pretrained/wangmengbo_GeneFlow}"
OFFICIAL_PATH_FILE="${OFFICIAL_PATH_FILE:-$OFFICIAL_DIR/official_c1_single_checkpoint_path.txt}"
OUTPUT="${OUTPUT:-$V2_ROOT/audits/official_geneflow_spatial_leakage}"

cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1

if [ -z "${OFFICIAL_CHECKPOINT:-}" ]; then
  if [ ! -f "$OFFICIAL_PATH_FILE" ]; then
    echo "Missing official checkpoint path file: $OFFICIAL_PATH_FILE" >&2
    echo "Run: bash download_official_geneflow_c1_single.sh" >&2
    exit 1
  fi
  read -r OFFICIAL_CHECKPOINT < "$OFFICIAL_PATH_FILE"
fi

for required_file in \
  "$OFFICIAL_CHECKPOINT" \
  "$BASE/adata.h5ad" \
  "$INPUT/cell_image_paths.json" \
  "$V2_SPLIT"
do
  if [ ! -f "$required_file" ]; then
    echo "Missing required file: $required_file" >&2
    exit 1
  fi
done

echo "Official checkpoint: $OFFICIAL_CHECKPOINT"
echo "GeneFlowV2 leakage-free split: $V2_SPLIT"
echo "Audit output: $OUTPUT"

python rectified/audit_official_geneflow_spatial_leakage.py \
  --adata "$BASE/adata.h5ad" \
  --image_paths "$INPUT/cell_image_paths.json" \
  --official_checkpoint "$OFFICIAL_CHECKPOINT" \
  --v2_split_manifest "$V2_SPLIT" \
  --output_dir "$OUTPUT" \
  --spatial_key spatial \
  --patch_size 256 \
  --train_fraction 0.8 \
  --public_seed 42 \
  --monte_carlo_trials 20 \
  --trial_seed_start 0 \
  --max_pair_rows 2000

echo "Audit completed."
python -m json.tool "$OUTPUT/spatial_leakage_audit_summary.json"

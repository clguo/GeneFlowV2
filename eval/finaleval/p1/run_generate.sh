#!/bin/bash
set -euo pipefail

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
P1_DIR=$PROJECT_DIR/eval/finaleval/p1
TRAIN_ROOT=$PROJECT_DIR/h100_results/geneflow_official_arch_v2_hparams_p1_spatial_80_20_seed42
MODEL=$TRAIN_ROOT/checkpoints/best_checkpoint.pt
ADATA=$PROJECT_DIR/processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad
IMAGE_PATHS=$PROJECT_DIR/processed_data/derived/p1_singlecell/cell_image_paths.json
SPLIT=$PROJECT_DIR/processed_data/derived/p1_singlecell/split_manifest_seed42.json
DATASET_MANIFEST=$PROJECT_DIR/processed_data/derived/p1_singlecell/dataset_manifest.json
DRIVER=$P1_DIR/generate_images.py
OUTPUT=$P1_DIR/results/geneflow_official_arch_v2_hparams/seed_1000_dopri5_conditional

mkdir -p "$P1_DIR/logs" "$OUTPUT"
source /work3/chagu/miniconda3/etc/profile.d/conda.sh
conda activate geneflow
cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

for required_file in \
  "$MODEL" \
  "$TRAIN_ROOT/training_config.json" \
  "$TRAIN_ROOT/BASELINE_RUN.json" \
  "$TRAIN_ROOT/gene_names.json" \
  "$ADATA" \
  "$IMAGE_PATHS" \
  "$SPLIT" \
  "$DATASET_MANIFEST" \
  "$DRIVER" \
  "$PROJECT_DIR/eval/geneflow_official_arch_v2_hparams_evaluate_image_quality.py" \
  "$PROJECT_DIR/rectified/geneflowv2_evaluate_image_quality.py" \
  "$PROJECT_DIR/rectified/train_geneflow_official_arch_v2_hparams.py"
do
  if [ ! -s "$required_file" ]; then
    echo "Missing or empty required file: $required_file" >&2
    exit 1
  fi
done

python -c "import anndata, numpy, torch, torchvision, tqdm; from PIL import Image"
python -m py_compile \
  "$DRIVER" \
  "$PROJECT_DIR/eval/geneflow_official_arch_v2_hparams_evaluate_image_quality.py" \
  "$PROJECT_DIR/rectified/geneflowv2_evaluate_image_quality.py"

echo "P1 GeneFlow generation-only run"
echo "Checkpoint: $MODEL"
echo "Split: $SPLIT"
echo "Output: $OUTPUT"
echo "Protocol: all 18,220 validation cells; seed=1000; DOPRI5/50; conditional scale=1"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python "$DRIVER"

for artifact in \
  generation_protocol.json \
  evaluation_cell_ids.json \
  generation_complete.json \
  generation_batches.csv \
  pairs_manifest.csv
do
  if [ ! -s "$OUTPUT/$artifact" ]; then
    echo "Missing or empty generation artifact: $OUTPUT/$artifact" >&2
    exit 1
  fi
done

python -c 'import csv,json,pathlib,sys; p=pathlib.Path(sys.argv[1]); c=json.loads((p/"generation_complete.json").read_text()); ids=json.loads((p/"evaluation_cell_ids.json").read_text()); rows=sum(1 for _ in csv.DictReader((p/"pairs_manifest.csv").open())); expected=18220; assert c.get("complete") is True; assert c.get("cell_count")==expected,c; assert c.get("generated_rgb_count")==expected,c; assert len(ids)==expected,len(ids); assert rows==expected,rows; print(json.dumps(c,indent=2))' "$OUTPUT"

echo "P1 generation completed and authenticated: $OUTPUT"

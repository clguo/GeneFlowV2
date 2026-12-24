#!/bin/bash

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
C2_DIR=$PROJECT_DIR/eval/finaleval/c2
TRAIN_ROOT=$PROJECT_DIR/h100_results/geneflow_official_arch_v2_hparams_c2_spatial_80_20_seed42
MODEL=$TRAIN_ROOT/checkpoints/best_checkpoint.pt
ADATA=$PROJECT_DIR/processed_data/c2_clean/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE/adata.h5ad
IMAGE_PATHS=$PROJECT_DIR/processed_data/derived/c2_singlecell/cell_image_paths.json
SPLIT=$PROJECT_DIR/processed_data/derived/c2_singlecell/split_manifest_seed42.json
DRIVER=$C2_DIR/generate_images.py
OUTPUT=$C2_DIR/results/geneflow_official_arch_v2_hparams/seed_1000_dopri5_conditional

mkdir -p "$C2_DIR/logs" "$OUTPUT"
source ~/.bashrc || true
conda activate geneflow || exit 1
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

echo "C2 GeneFlow generation-only run"
echo "Checkpoint: $MODEL"
echo "Split: $SPLIT"
echo "Output: $OUTPUT"
echo "Protocol: all 12,607 validation cells; seed=1000; DOPRI5/50; conditional scale=1"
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

python -c 'import csv,json,pathlib,sys; p=pathlib.Path(sys.argv[1]); c=json.loads((p/"generation_complete.json").read_text()); ids=json.loads((p/"evaluation_cell_ids.json").read_text()); rows=sum(1 for _ in csv.DictReader((p/"pairs_manifest.csv").open())); expected=12607; assert c.get("complete") is True; assert c.get("cell_count")==expected, c; assert c.get("generated_rgb_count")==expected, c; assert len(ids)==expected, len(ids); assert rows==expected, rows; print(json.dumps(c, indent=2))' "$OUTPUT"

echo "C2 generation completed and authenticated: $OUTPUT"

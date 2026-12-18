#!/bin/bash
set -Eeo pipefail
set +u

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
C2_DIR=$PROJECT_DIR/eval/finaleval/c2
TRAIN_ROOT=$PROJECT_DIR/h100_results/geneflowv4_c2_expression_routed_spatial_80_20_seed42_v2
MODEL=$TRAIN_ROOT/checkpoints/best_checkpoint.pt
LATEST=$TRAIN_ROOT/checkpoints/latest_checkpoint.pt
RUN_CONFIG=$TRAIN_ROOT/geneflowv4_config.json
GENE_NAMES=$TRAIN_ROOT/gene_names.json
ADATA=$PROJECT_DIR/processed_data/c2_clean/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE/adata.h5ad
IMAGE_PATHS=$PROJECT_DIR/processed_data/derived/c2_singlecell/cell_image_paths.json
SPLIT=$PROJECT_DIR/processed_data/derived/c2_singlecell/split_manifest_seed42.json
DRIVER=$C2_DIR/generate_geneflowv4_cfg2.py
OUTPUT=$C2_DIR/results/geneflowv4/seed_1000_dopri5_cfg2

mkdir -p "$C2_DIR/logs" "$OUTPUT"
source ~/.bashrc || true
conda activate geneflow || exit 1
cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

for required_file in \
  "$MODEL" "$LATEST" "$RUN_CONFIG" "$GENE_NAMES" \
  "$ADATA" "$IMAGE_PATHS" "$SPLIT" "$DRIVER" \
  "$PROJECT_DIR/rectified/geneflowv4_evaluate_image_quality.py" \
  "$PROJECT_DIR/src/geneflowv4_model.py" \
  "$PROJECT_DIR/src/generation_evaluation.py"
do
  if [ ! -s "$required_file" ]; then
    echo "Missing or empty required file: $required_file" >&2
    exit 1
  fi
done

python -c "import anndata, numpy, torch, torchvision, tqdm; from PIL import Image"
python -m py_compile \
  "$DRIVER" \
  "$PROJECT_DIR/rectified/geneflowv4_evaluate_image_quality.py" \
  "$PROJECT_DIR/src/geneflowv4_model.py"

echo "C2 GeneFlowV4 validation generation"
echo "Checkpoint: $MODEL"
echo "Split: $SPLIT"
echo "Output: $OUTPUT"
echo "Protocol: all 12,607 validation cells; seed=1000; DOPRI5/50; CFG=2"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python "$DRIVER"

for artifact in \
  generation_protocol.json evaluation_cell_ids.json generation_complete.json \
  generation_batches.csv pairs_manifest.csv
do
  if [ ! -s "$OUTPUT/$artifact" ]; then
    echo "Missing or empty generation artifact: $OUTPUT/$artifact" >&2
    exit 1
  fi
done

python -c 'import csv,json,pathlib,sys; p=pathlib.Path(sys.argv[1]); c=json.loads((p/"generation_complete.json").read_text()); protocol=json.loads((p/"generation_protocol.json").read_text()); ids=json.loads((p/"evaluation_cell_ids.json").read_text()); rows=sum(1 for _ in csv.DictReader((p/"pairs_manifest.csv").open())); expected=12607; assert c.get("complete") is True, c; assert c.get("cell_count")==expected, c; assert c.get("generated_rgb_count")==expected, c; assert len(ids)==expected, len(ids); assert rows==expected, rows; assert protocol.get("method")=="GeneFlowV4", protocol.get("method"); assert protocol.get("guidance_scale")==2.0, protocol.get("guidance_scale"); assert protocol.get("generation_seeds")==[1000], protocol.get("generation_seeds"); assert protocol.get("gene_count")==382, protocol.get("gene_count"); assert protocol.get("split_overlap_audit")==0, protocol.get("split_overlap_audit"); print(json.dumps(c, indent=2))' "$OUTPUT"

echo "C2 GeneFlowV4 CFG=2 generation completed and authenticated: $OUTPUT"

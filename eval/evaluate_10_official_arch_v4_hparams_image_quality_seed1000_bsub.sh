#!/bin/bash
# Official GeneFlow architecture/loss trained with GeneFlowV4 hyperparameters.
# Evaluate the complete guarded C1 validation set with generation seed 1000.
# Submit exactly as:
# bsub < eval/evaluate_10_official_arch_v4_hparams_image_quality_seed1000_bsub.sh
#BSUB -q gpua100
#BSUB -J eval_offarch_v4hp_s1000
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/logs/official_arch_v4_hparams_imgq_s1000_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/logs/official_arch_v4_hparams_imgq_s1000_%J.err

source ~/.bashrc
conda activate geneflow || exit 1

# Frozen single-seed evaluation protocol. Caller-provided environment variables
# cannot alter the scientific paths or settings below.
PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
BASE=$PROJECT_DIR/processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE
INPUT=$BASE/cell_patch_256_aux/input
ADATA=$BASE/adata.h5ad
IMAGE_PATHS=$INPUT/cell_image_paths.json
SPLIT=$PROJECT_DIR/h100_results/splits/c1_spatial_80_20_seed42.json
TRAIN_ROOT=$PROJECT_DIR/h100_results/geneflow_official_arch_v4_hparams_spatial_80_20_seed42
MODEL=$TRAIN_ROOT/checkpoints/best_checkpoint.pt
LATEST=$TRAIN_ROOT/checkpoints/latest_checkpoint.pt
TRAINING_CONFIG=$TRAIN_ROOT/training_config.json
BASELINE_MARKER=$TRAIN_ROOT/BASELINE_RUN.json
TRAINING_HISTORY=$TRAIN_ROOT/training_history.csv
UNI2H_MODEL_PATH=$PROJECT_DIR/pretrained/UNI2-h
RESULT_ROOT=$PROJECT_DIR/eval/results/c1_guarded_official_arch_v4_hparams_imgq_seed1000_v1
OUTPUT=$RESULT_ROOT/corpora/official_arch_v4_hparams/seed_1000_dopri5_conditional
EVALUATOR=$PROJECT_DIR/eval/geneflow_official_arch_v4_hparams_evaluate_image_quality.py
SHARED_EVALUATOR=$PROJECT_DIR/rectified/geneflowv4_evaluate_image_quality.py
TRAINER=$PROJECT_DIR/rectified/train_geneflow_official_arch_v4_hparams.py

STAGE=all
MAX_SAMPLES=-1
SELECTION_SEED=42
GENERATION_SEED=1000
SOLVER=dopri5
GEN_STEPS=50
DOPRI5_INITIAL_DT=0.01
DOPRI5_RTOL=0.001
DOPRI5_ATOL=0.0001
GUIDANCE_SCALE=1.0
BATCH_SIZE=4
METRIC_BATCH_SIZE=4
NUM_WORKERS=4
KID_SUBSET_SIZE=1000
KID_NUM_SUBSETS=50
KID_SEED=42
LPIPS_NET=alex

cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

for required_file in \
  "$MODEL" \
  "$LATEST" \
  "$TRAINING_CONFIG" \
  "$BASELINE_MARKER" \
  "$TRAINING_HISTORY" \
  "$ADATA" \
  "$IMAGE_PATHS" \
  "$SPLIT" \
  "$UNI2H_MODEL_PATH/pytorch_model.bin" \
  "$EVALUATOR" \
  "$SHARED_EVALUATOR" \
  "$TRAINER"
do
  if [ ! -f "$required_file" ]; then
    echo "Missing required file: $required_file" >&2
    exit 1
  fi
done

python -c "import anndata, cv2, lpips, numpy, scipy, skimage, sklearn, tifffile, timm, torch, torchvision, tqdm; from PIL import Image"
python -m py_compile "$EVALUATOR" "$SHARED_EVALUATOR" "$TRAINER"

echo "Method: official GeneFlow architecture/loss with GeneFlowV4 hyperparameters"
echo "Checkpoint: $MODEL"
echo "Guarded split: $SPLIT"
echo "Generation seed: $GENERATION_SEED"
echo "Output: $OUTPUT"
echo "Protocol: all validation cells; DOPRI5/50; conditional scale 1; complete image-quality metrics"

python "$EVALUATOR" \
  --model_path "$MODEL" \
  --adata "$ADATA" \
  --image_paths "$IMAGE_PATHS" \
  --split_manifest "$SPLIT" \
  --output_dir "$OUTPUT" \
  --stage "$STAGE" \
  --max_samples "$MAX_SAMPLES" \
  --selection_seed "$SELECTION_SEED" \
  --generation_seeds "$GENERATION_SEED" \
  --solver "$SOLVER" \
  --gen_steps "$GEN_STEPS" \
  --dopri5_initial_dt "$DOPRI5_INITIAL_DT" \
  --dopri5_rtol "$DOPRI5_RTOL" \
  --dopri5_atol "$DOPRI5_ATOL" \
  --guidance_scale "$GUIDANCE_SCALE" \
  --batch_size "$BATCH_SIZE" \
  --metric_batch_size "$METRIC_BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --lpips_net "$LPIPS_NET" \
  --kid_subset_size "$KID_SUBSET_SIZE" \
  --kid_num_subsets "$KID_NUM_SUBSETS" \
  --kid_seed "$KID_SEED" \
  --uni2h_model_path "$UNI2H_MODEL_PATH"

for required_artifact in \
  generation_protocol.json \
  evaluation_cell_ids.json \
  generation_complete.json \
  generation_batches.csv \
  metrics_complete.json \
  metric_protocol.json \
  evaluation_summary.json \
  pairs_manifest.csv \
  per_pair_metrics.csv
do
  if [ ! -s "$OUTPUT/$required_artifact" ]; then
    echo "Missing or empty completed artifact: $OUTPUT/$required_artifact" >&2
    exit 1
  fi
done

python -m json.tool "$OUTPUT/evaluation_summary.json"
python -m json.tool "$OUTPUT/generation_complete.json"
python -m json.tool "$OUTPUT/metrics_complete.json"
echo "Completed official-architecture/V4-hparams image quality for generation seed $GENERATION_SEED"

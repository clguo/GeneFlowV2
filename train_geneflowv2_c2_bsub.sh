#!/bin/bash
#BSUB -q gpuh100
#BSUB -J geneflowv2_c2
#BSUB -n 10
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -B
#BSUB -N
#BSUB -o geneflowv2_c2_%J.out
#BSUB -e geneflowv2_c2_%J.err

# Train GeneFlowV2 from scratch on exactly the same C2-only cells, gene order,
# image paths, and guarded spatial split used by the C2 Official baseline.

source /work3/chagu/miniconda3/etc/profile.d/conda.sh
conda activate geneflow

PROJECT_DIR="${PROJECT_DIR:-/work3/chagu/extraspace/iclr2027/PerturbFlow}"
C2_DIR="${C2_DIR:-$PROJECT_DIR/processed_data/c2_clean/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE}"
C2_DATA="${C2_DATA:-$PROJECT_DIR/processed_data/derived/c2_singlecell}"
SPLIT="${SPLIT:-$C2_DATA/split_manifest_seed42.json}"
OUTPUT="${OUTPUT:-$PROJECT_DIR/h100_results/geneflowv2_c2_expression_routed_spatial_80_20_seed42_v2}"
RESUME="${RESUME:-auto}"
INPUT_PROVENANCE="$OUTPUT/input_dataset_manifest.json"

cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1

for required_file in \
  "$C2_DIR/adata.h5ad" \
  "$C2_DATA/cell_image_paths.json" \
  "$C2_DATA/dataset_manifest.json" \
  "$SPLIT"
do
  if [ ! -f "$required_file" ]; then
    echo "Missing required C2-only file: $required_file" >&2
    exit 1
  fi
done

case "$RESUME" in
  auto)
    if [ -f "$OUTPUT/checkpoints/latest_checkpoint.pt" ]; then
      RESUME=1
    elif [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
      echo "Existing output is not resumable: $OUTPUT" >&2
      echo "Keep it for diagnosis and set OUTPUT to a new directory." >&2
      exit 1
    else
      RESUME=0
    fi
    ;;
  0|1) ;;
  *)
    echo "RESUME must be auto, 0, or 1; got: $RESUME" >&2
    exit 1
    ;;
esac

resume_args=()
if [ "$RESUME" = "1" ]; then
  if [ ! -d "$OUTPUT" ]; then
    echo "RESUME=1 was requested, but the output directory does not exist: $OUTPUT" >&2
    exit 1
  fi
  if [ ! -f "$OUTPUT/checkpoints/latest_checkpoint.pt" ]; then
    echo "RESUME=1 was requested, but no latest checkpoint exists in $OUTPUT" >&2
    echo "Keep this directory for diagnosis and set OUTPUT to a new directory." >&2
    exit 1
  fi
  if [ ! -f "$INPUT_PROVENANCE" ]; then
    echo "Missing input provenance for this run: $INPUT_PROVENANCE" >&2
    echo "Refusing an unverifiable resume; set OUTPUT to a new directory." >&2
    exit 1
  fi
  if ! cmp -s "$C2_DATA/dataset_manifest.json" "$INPUT_PROVENANCE"; then
    echo "The current C2-only dataset differs from this checkpoint's input provenance." >&2
    echo "Refusing to resume with changed data." >&2
    exit 1
  fi
  resume_args+=(--auto_resume)
  run_description="Resuming the existing GeneFlowV2 C2-only run"
else
  if [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
    echo "Refusing to reuse an existing output directory: $OUTPUT" >&2
    echo "Set RESUME=1 to resume it, or set OUTPUT to a new directory." >&2
    exit 1
  fi
  mkdir -p "$OUTPUT"
  cp "$C2_DATA/dataset_manifest.json" "$INPUT_PROVENANCE"
  run_description="Training GeneFlowV2 from scratch on C2-only"
fi

echo "$run_description."
echo "C2-only data: $C2_DATA"
echo "Guarded C2 split: $SPLIT"
echo "Output: $OUTPUT"

python rectified/geneflowv2_train.py \
  --adata "$C2_DIR/adata.h5ad" \
  --image_paths "$C2_DATA/cell_image_paths.json" \
  --output_dir "$OUTPUT" \
  --split_manifest "$SPLIT" \
  --spatial_key spatial \
  --spatial_patch_size 256 \
  --val_fraction 0.20 \
  --img_size 256 \
  --img_channels 4 \
  --model_channels 128 \
  --num_res_blocks 2 \
  --attention_resolutions 16 \
  --dropout 0.0 \
  --channel_mult 1 2 2 2 2 \
  --num_heads 2 \
  --num_head_channels 16 \
  --gene_token_dim 256 \
  --gene_transformer_layers 3 \
  --gene_transformer_heads 8 \
  --gene_transformer_ff_dim 1024 \
  --gene_transformer_dropout 0.0 \
  --max_cross_attention_genes 128 \
  --cross_attention_expression_threshold 0.0 \
  --routing_mode hard \
  --cross_attention_resolutions 8 16 \
  --cross_attention_heads 8 \
  --cross_attention_head_dim 32 \
  --cross_attention_dropout 0.0 \
  --cross_attention_gate_init 0.10 \
  --rna_strength 1.0 \
  --epochs 80 \
  --batch_size 8 \
  --lr 3e-5 \
  --weight_decay 0.01 \
  --ema_decay 0.999 \
  --condition_dropout_prob 0.15 \
  --condition_ranking_weight 0.50 \
  --ranking_margin 0.001 \
  --ranking_temperature 0.001 \
  --ranking_time_max 0.25 \
  --selection_ranking_weight 5.0 \
  --shared_noise_prob 0.75 \
  --time_sampling_power 1.0 \
  --stochastic_path_noise 0.05 \
  --num_workers 4 \
  --patience 5 \
  --save_every_epochs 5 \
  --use_checkpoint \
  --use_amp \
  --amp_dtype bfloat16 \
  --abort_on_nonfinite \
  "${resume_args[@]}"

train_status=$?
if [ "$train_status" -ne 0 ]; then
  echo "GeneFlowV2 C2-only training failed with exit code $train_status." >&2
  exit "$train_status"
fi

echo "Completed GeneFlowV2 C2-only training."
echo "Best checkpoint: $OUTPUT/checkpoints/best_checkpoint.pt"

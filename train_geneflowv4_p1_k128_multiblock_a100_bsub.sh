#!/bin/bash
#BSUB -q c02516
#BSUB -m n-62-18-13
#BSUB -J p1_v4_k128_mb
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o geneflowv4_p1_k128_multiblock_%J.out
#BSUB -e geneflowv4_p1_k128_multiblock_%J.err

set -Eeo pipefail

source /work3/chagu/miniconda3/etc/profile.d/conda.sh
conda activate geneflow
set -u

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
P1_DIR=$PROJECT_DIR/processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE
P1_DATA=$PROJECT_DIR/processed_data/derived/p1_singlecell
SPLIT=$PROJECT_DIR/eval/finaleval/p1/he2rna/splits/p1_he2rna_outer_multiblock_stratified_80_20_seed424242.json
OUTPUT=$PROJECT_DIR/h100_results/geneflowv4_p1_expression_routed_k128_multiblock_80_20_splitseed424242_trainseed42_batch4
INPUT_PROVENANCE=$OUTPUT/input_dataset_manifest.json

cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -c 0

for required_file in \
  "$P1_DIR/adata.h5ad" \
  "$P1_DATA/cell_image_paths.json" \
  "$P1_DATA/dataset_manifest.json" \
  "$SPLIT"
do
  if [ ! -f "$required_file" ]; then
    echo "Missing required P1 input: $required_file" >&2
    exit 1
  fi
done

resume_args=()
if [ -f "$OUTPUT/checkpoints/latest_checkpoint.pt" ]; then
  if [ ! -f "$INPUT_PROVENANCE" ]; then
    echo "Missing input provenance for resumable run: $INPUT_PROVENANCE" >&2
    exit 1
  fi
  if ! cmp -s "$P1_DATA/dataset_manifest.json" "$INPUT_PROVENANCE"; then
    echo "Current P1 dataset differs from the checkpoint provenance." >&2
    exit 1
  fi
  resume_args+=(--auto_resume)
  echo "Resuming P1 GeneFlowV4 k=128 multiblock training."
elif [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
  echo "Existing output is not resumable: $OUTPUT" >&2
  exit 1
else
  mkdir -p "$OUTPUT"
  cp "$P1_DATA/dataset_manifest.json" "$INPUT_PROVENANCE"
  echo "Starting P1 GeneFlowV4 k=128 multiblock training from scratch."
fi

echo "P1 split: $SPLIT"
echo "Output: $OUTPUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python -B rectified/geneflowv4_train.py \
  --adata "$P1_DIR/adata.h5ad" \
  --image_paths "$P1_DATA/cell_image_paths.json" \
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
  --epochs 50 \
  --batch_size 4 \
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
  --save_every_epochs 0 \
  --save_every_steps 500 \
  --use_checkpoint \
  --use_amp \
  --amp_dtype bfloat16 \
  --abort_on_nonfinite \
  "${resume_args[@]}"

echo "Completed P1 GeneFlowV4 k=128 multiblock training."
echo "Best checkpoint: $OUTPUT/checkpoints/best_checkpoint.pt"
echo "Latest checkpoint: $OUTPUT/checkpoints/latest_checkpoint.pt"

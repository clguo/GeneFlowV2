#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-/work3/chagu/extraspace/iclr2027/PerturbFlow}
DATA_ROOT=${DATA_ROOT:-$PROJECT_DIR/HEST1K/paired_377_fullsamples_v2}
SPLIT=${SPLIT:-$DATA_ROOT/split_manifest_seed42.json}
OUTPUT=${OUTPUT:-$PROJECT_DIR/HEST1K/geneflowv4_fullsamples_training}
RESUME=${RESUME:-auto}
INPUT_PROVENANCE=$OUTPUT/input_dataset_manifest.json

cd "$PROJECT_DIR"
source /work3/chagu/miniconda3/etc/profile.d/conda.sh
conda activate geneflow
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for required_file in "$DATA_ROOT/dataset_summary.json" "$DATA_ROOT/manifest.parquet" \
  "$DATA_ROOT/genes.txt" "$DATA_ROOT/splits/audit.json" "$SPLIT"
do
  if [ ! -f "$required_file" ]; then
    echo "Missing required validated HEST file: $required_file" >&2
    exit 1
  fi
done

current_provenance=$(mktemp /tmp/geneflowv4_hest_input.XXXXXX.json)
trap 'rm -f "$current_provenance"' EXIT
python HEST1K/validate_geneflowv4_input.py \
  --dataset-root "$DATA_ROOT" --split-manifest "$SPLIT" --output "$current_provenance"

case "$RESUME" in
  auto)
    if [ -f "$OUTPUT/checkpoints/latest_checkpoint.pt" ]; then RESUME=1
    elif [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
      echo "Existing output is not resumable: $OUTPUT" >&2; exit 1
    else RESUME=0; fi
    ;;
  0|1) ;;
  *) echo "RESUME must be auto, 0, or 1; got: $RESUME" >&2; exit 1 ;;
esac

resume_args=()
if [ "$RESUME" = 1 ]; then
  if [ ! -f "$INPUT_PROVENANCE" ] || ! cmp -s "$current_provenance" "$INPUT_PROVENANCE"; then
    echo "Current HEST data contract differs from this checkpoint's provenance." >&2
    exit 1
  fi
  resume_args+=(--auto_resume)
else
  if [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
    echo "Refusing to reuse output directory: $OUTPUT" >&2; exit 1
  fi
  mkdir -p "$OUTPUT"
  cp "$current_provenance" "$INPUT_PROVENANCE"
fi

set +e
timeout --signal=TERM --kill-after=60s 84600s python rectified/geneflowv4_train.py \
  --hest_root "$DATA_ROOT" --output_dir "$OUTPUT" --split_manifest "$SPLIT" \
  --val_fraction 0.20 --seed 42 --img_size 256 --img_channels 3 \
  --model_channels 128 --num_res_blocks 2 --attention_resolutions 16 \
  --dropout 0.0 --channel_mult 1 2 2 2 2 --num_heads 2 --num_head_channels 16 \
  --gene_token_dim 256 --gene_transformer_layers 3 --gene_transformer_heads 8 \
  --gene_transformer_ff_dim 1024 --gene_transformer_dropout 0.0 \
  --max_cross_attention_genes 128 --cross_attention_expression_threshold 0.0 \
  --routing_mode hard --cross_attention_resolutions 8 16 \
  --cross_attention_heads 8 --cross_attention_head_dim 32 \
  --cross_attention_dropout 0.0 --cross_attention_gate_init 0.10 --rna_strength 1.0 \
  --epochs 50 --batch_size 8 --lr 3e-5 --weight_decay 0.01 --ema_decay 0.999 \
  --condition_dropout_prob 0.15 --condition_ranking_weight 0.50 \
  --ranking_margin 0.001 --ranking_temperature 0.001 --ranking_time_max 0.25 \
  --selection_ranking_weight 5.0 --shared_noise_prob 0.75 \
  --time_sampling_power 1.0 --stochastic_path_noise 0.05 \
  --num_workers 4 --patience 5 --save_every_epochs 1 --save_every_steps 5000 \
  --use_checkpoint --use_amp --amp_dtype bfloat16 --abort_on_nonfinite \
  "${resume_args[@]}"
status=$?
set -e

if [ "$status" -eq 124 ]; then
  if [ ! -f "$OUTPUT/checkpoints/latest_checkpoint.pt" ]; then
    echo "Time slice ended without a resumable checkpoint." >&2
    exit 1
  fi
  echo "H100 time slice complete; submitting the next continuation."
  bsub < "$PROJECT_DIR/HEST1K/submit_geneflowv4_fullsamples.sh" \
    | tee -a "$OUTPUT/continuations.log"
elif [ "$status" -ne 0 ]; then
  echo "GeneFlowV4 HEST training exited with status $status; not resubmitting." >&2
  exit "$status"
fi

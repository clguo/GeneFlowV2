#!/bin/bash
set -Eeo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
P1=$PROJECT/eval/finaleval/p1
TRAIN_ROOT=$PROJECT/h100_results/geneflowv4_p1_expression_routed_k128_multiblock_80_20_splitseed424242_trainseed42_batch4
MODEL=$TRAIN_ROOT/checkpoints/best_checkpoint.pt
SPLIT=$P1/he2rna/splits/p1_he2rna_outer_multiblock_stratified_80_20_seed424242.json
ADATA=$PROJECT/processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad
IMAGE_PATHS=$PROJECT/processed_data/derived/p1_singlecell/cell_image_paths.json
DRIVER=$P1/generate_geneflowv4_k128_multiblock_shard.py
BASE=$P1/results/geneflowv4_k128_multiblock_best_epoch16_splitseed424242
SHARD_ROOT=$BASE/seed_1000_dopri5_cfg2_bs8_parallel2_shards
FINAL_OUTPUT=$BASE/seed_1000_dopri5_cfg2_bs8_parallel2
SUBMIT=$P1/submit_generate_geneflowv4_k128_multiblock_shard_a100_2h.sh
MERGE_SUBMIT=$P1/submit_merge_geneflowv4_k128_multiblock_a100_2h.sh
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python

SHARD_INDEX=${P1_GF4_SHARD_INDEX:?P1_GF4_SHARD_INDEX must be 0 or 1}
SHARD_QUEUE=${P1_GF4_SHARD_QUEUE:-gpuh100}
SHARD_HOST=${P1_GF4_SHARD_HOST:-}
SHARD_COUNT=2
if [ "$SHARD_INDEX" != 0 ] && [ "$SHARD_INDEX" != 1 ]; then
  echo "Invalid shard index: $SHARD_INDEX" >&2
  exit 1
fi
OUTPUT=$SHARD_ROOT/shard_$SHARD_INDEX

mkdir -p "$P1/logs" "$OUTPUT"
cd "$PROJECT"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=5
export MKL_NUM_THREADS=5
export P1_GF4_SHARD_INDEX="$SHARD_INDEX"
export P1_GF4_SHARD_COUNT="$SHARD_COUNT"

for required in "$MODEL" "$SPLIT" "$ADATA" "$IMAGE_PATHS" "$DRIVER"; do
  if [ ! -s "$required" ]; then
    echo "Missing or empty required file: $required" >&2
    exit 1
  fi
done

echo "P1 latest-split GeneFlowV4 shard $SHARD_INDEX/$SHARD_COUNT"
echo "Scheduler queue: $SHARD_QUEUE"
echo "Requested host: ${SHARD_HOST:-any}"
echo "Output: $OUTPUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

set +e
timeout --signal=TERM --kill-after=120s 110m \
  "$PYTHON" -B "$DRIVER" \
    --model_path "$MODEL" \
    --adata "$ADATA" \
    --image_paths "$IMAGE_PATHS" \
    --split_manifest "$SPLIT" \
    --output_dir "$OUTPUT" \
    --stage generate \
    --max_samples -1 \
    --selection_seed 42 \
    --generation_seeds 1000 \
    --solver dopri5 \
    --gen_steps 50 \
    --dopri5_initial_dt 0.01 \
    --dopri5_rtol 0.001 \
    --dopri5_atol 0.0001 \
    --guidance_scale 2.0 \
    --batch_size 8 \
    --metric_batch_size 8 \
    --num_workers 4 \
    --device cuda \
    --skip_inception \
    --skip_lpips \
    --skip_uni2h
status=$?
set -e

if [ "$status" -eq 124 ]; then
  echo "Shard $SHARD_INDEX time slice ended; submitting its continuation to $SHARD_QUEUE."
  submit_args=(
    -q "$SHARD_QUEUE"
    -J "p1_gf4_k128_s$SHARD_INDEX"
  )
  submit_env="all,P1_GF4_SHARD_INDEX=$SHARD_INDEX,P1_GF4_SHARD_QUEUE=$SHARD_QUEUE"
  if [ "$SHARD_QUEUE" = "gpua100" ] && [ -n "$SHARD_HOST" ]; then
    submit_args+=(-m "$SHARD_HOST")
    submit_env="$submit_env,P1_GF4_SHARD_HOST=$SHARD_HOST"
  fi
  submit_args+=(-env "$submit_env")
  bsub "${submit_args[@]}" < "$SUBMIT" | tee -a "$OUTPUT/continuations.log"
  exit 0
fi
if [ "$status" -ne 0 ]; then
  echo "Shard $SHARD_INDEX failed with status $status; refusing resubmission." >&2
  exit "$status"
fi

"$PYTHON" - "$OUTPUT" "$SHARD_INDEX" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
index = int(sys.argv[2])
completion = json.loads((root / "generation_complete.json").read_text())
protocol = json.loads((root / "generation_protocol.json").read_text())
ids = json.loads((root / "evaluation_cell_ids.json").read_text())
assert completion["complete"] is True, completion
assert completion["cell_count"] == 9274, completion
assert completion["generated_rgb_count"] == 9274, completion
assert len(ids) == 9274, len(ids)
assert protocol["parallel_shard"] == {
    "index": index,
    "count": 2,
    "rule": "canonical full validation order, zero-based index modulo shard count",
}
print(f"Authenticated completed shard {index}: {len(ids)} cells")
PY

if [ -s "$SHARD_ROOT/shard_0/generation_complete.json" ] && \
   [ -s "$SHARD_ROOT/shard_1/generation_complete.json" ]; then
  if mkdir "$FINAL_OUTPUT.merge_submission.lock" 2>/dev/null; then
    set +e
    submission=$(bsub < "$MERGE_SUBMIT" 2>&1)
    submit_status=$?
    set -e
    if [ "$submit_status" -ne 0 ]; then
      rmdir "$FINAL_OUTPUT.merge_submission.lock"
      echo "$submission" >&2
      exit "$submit_status"
    fi
    echo "$submission" | tee "$FINAL_OUTPUT.merge_submission.lock/submission.txt"
  fi
fi

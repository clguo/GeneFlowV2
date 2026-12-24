#!/bin/bash
set -Eeo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
P1=$PROJECT/eval/finaleval/p1
TRAIN_ROOT=$PROJECT/h100_results/geneflowv2_p1_expression_routed_k128_multiblock_80_20_splitseed424242_trainseed42_batch4
MODEL=$TRAIN_ROOT/checkpoints/best_checkpoint.pt
SPLIT=$P1/he2rna/splits/p1_he2rna_outer_multiblock_stratified_80_20_seed424242.json
ADATA=$PROJECT/processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad
IMAGE_PATHS=$PROJECT/processed_data/derived/p1_singlecell/cell_image_paths.json
BASE=$P1/results/geneflowv2_k128_multiblock_best_epoch16_splitseed424242
SHARD_ROOT=$BASE/seed_1000_dopri5_cfg2_bs8_parallel2_shards
OUTPUT=$BASE/seed_1000_dopri5_cfg2_bs8_parallel2
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python

cd "$PROJECT"
mkdir -p "$OUTPUT/generated_rgb/seed_1000"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON" - "$SHARD_ROOT" "$SPLIT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
split = json.loads(pathlib.Path(sys.argv[2]).read_text())
full_ids = [str(value) for value in split["val_cell_ids"]]
shard_sets = []
for index in (0, 1):
    shard = root / f"shard_{index}"
    completion = json.loads((shard / "generation_complete.json").read_text())
    protocol = json.loads((shard / "generation_protocol.json").read_text())
    ids = [str(value) for value in json.loads((shard / "evaluation_cell_ids.json").read_text())]
    assert completion["complete"] is True
    assert completion["cell_count"] == len(ids) == 9274
    assert protocol["parallel_shard"]["index"] == index
    assert protocol["parallel_shard"]["count"] == 2
    shard_sets.append(set(ids))
assert shard_sets[0].isdisjoint(shard_sets[1])
assert shard_sets[0] | shard_sets[1] == set(full_ids)
print("Authenticated two disjoint shards covering all 18,548 validation cells")
PY

for shard in 0 1; do
  cp -al --no-clobber \
    "$SHARD_ROOT/shard_$shard/generated_rgb/seed_1000/." \
    "$OUTPUT/generated_rgb/seed_1000/"
done

image_count=$(find "$OUTPUT/generated_rgb/seed_1000" -maxdepth 1 -type f -name '*.png' | wc -l)
if [ "$image_count" -ne 18548 ]; then
  echo "Merged image count is $image_count, expected 18548" >&2
  exit 1
fi

"$PYTHON" -B rectified/geneflowv2_evaluate_image_quality.py \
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

"$PYTHON" - "$OUTPUT" <<'PY'
import csv
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
completion = json.loads((root / "generation_complete.json").read_text())
ids = json.loads((root / "evaluation_cell_ids.json").read_text())
with (root / "pairs_manifest.csv").open() as handle:
    rows = sum(1 for _ in csv.DictReader(handle))
assert completion["complete"] is True, completion
assert completion["cell_count"] == 18548, completion
assert completion["generated_rgb_count"] == 18548, completion
assert len(ids) == rows == 18548, (len(ids), rows)
print(json.dumps(completion, indent=2))
PY

echo "Completed authenticated two-node P1 validation corpus: $OUTPUT"

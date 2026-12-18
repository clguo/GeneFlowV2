#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
NEWCF=$PROJECT/HEST1K/paired_377_fullsamples_v2/newcf
RESULTS=$NEWCF/results_disease_state_epoch12_uni2h_last2_v1
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
CHECKPOINT=$PROJECT/HEST1K/geneflowv4_fullsamples_training/checkpoints/checkpoint_epoch_12.pt
READOUT=$PROJECT/HEST1K/he2rna_uni2h_last2_fullsamples_v2_c1c2_aligned_seed1701/best_he2rna_validator.pt
CONDITION=${1:?Specify geneflow_cfg1, geneflowv4_cfg1, or geneflowv4_cfg2}

cd "$PROJECT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1

"$PYTHON" -B - "$RESULTS/experiment_protocol.json" "$CONDITION" <<'PY'
import hashlib
import json
import sys
import torch

protocol = json.load(open(sys.argv[1]))
assert sys.argv[2] in protocol["conditions"]
for name, expected in protocol["file_sha256"].items():
    digest = hashlib.sha256()
    with open(name, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Frozen input changed: {name}")
checkpoint = torch.load(protocol["v4_checkpoint"], map_location="cpu", mmap=True, weights_only=False)
assert checkpoint["epoch"] + 1 == 12 and checkpoint["epoch_complete"]
assert checkpoint["split_manifest_sha256"] == protocol["outer_split_manifest_sha256"]
print("Authenticated epoch 12, fixed panel, and fine-tuned UNI2-h", flush=True)
PY

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
checkpoint_args=()
if [[ "$CONDITION" == geneflowv4_cfg* ]]; then
  checkpoint_args=(--v4-checkpoint "$CHECKPOINT")
fi

for shard in 0 1 2 3; do
  "$PYTHON" -B "$NEWCF/generate.py" \
    --condition "$CONDITION" --shard-index "$shard" --shard-count 4 \
    --panel-dir "$RESULTS/panel" --output-root "$RESULTS/runs" \
    --steps 50 --batch-size 4 --device cuda "${checkpoint_args[@]}"
done

"$PYTHON" -B "$NEWCF/evaluate_within_organ_pilot.py" \
  --condition "$CONDITION" --panel-dir "$RESULTS/panel" \
  --run-root "$RESULTS/runs" --output-dir "$RESULTS/evaluation" \
  --he2rna-checkpoint "$READOUT" --shard-count 4 \
  --device cuda --batch-size 16 --num-workers 4

echo "Completed epoch-12 disease-state evaluation: $CONDITION"

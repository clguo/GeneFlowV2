#!/usr/bin/env bash
# Generate all eight seeds for one condition, then evaluate that condition.
set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
CONTROL=$PROJECT/HEST1K/paired_377_fullsamples_v2/newrnacontrol
RESULTS=$CONTROL/results_disease_state_epoch12_uni2h_last2_v1
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
CONDITION=${1:?Specify geneflow_cfg1, geneflowv2_cfg1, or geneflowv2_cfg2}

cd "$PROJECT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1

"$PYTHON" -B - "$RESULTS/experiment_protocol.json" "$CONDITION" "$CONTROL" <<'PY'
import hashlib, json, sys
from pathlib import Path

protocol = json.load(open(sys.argv[1]))
assert sys.argv[2] in protocol["conditions"]
def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()
for name, expected in protocol["file_sha256"].items():
    if digest(name) != expected:
        raise ValueError(f"Frozen input changed: {name}")
for name, expected in protocol["source_sha256"].items():
    if digest(Path(sys.argv[3]) / name) != expected:
        raise ValueError(f"Frozen source changed: {name}")
print("Authenticated frozen epoch-12 RNA-control inputs and sources", flush=True)
PY

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for seed in 1000 2000 3000 4000 5000 6000 7000 8000; do
  run=$RESULTS/runs/$CONDITION/seed_$seed
  extra=()
  if [[ -d "$run" && ! -f "$run/generation_complete.json" ]]; then
    extra=(--overwrite)  # resume an interrupted, never-completed seed
  fi
  "$PYTHON" -B "$CONTROL/generate_disease_state.py" \
    --condition "$CONDITION" --generation-seed "$seed" \
    --batch-panels 2 --device cuda "${extra[@]}"
done

"$PYTHON" -B "$CONTROL/evaluate_disease_state.py" \
  --condition "$CONDITION" --device cuda --batch-size 16 --num-workers 4

echo "Completed epoch-12 disease-state RNA control: $CONDITION"

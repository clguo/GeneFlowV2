#!/bin/bash
set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
FINAL=$PROJECT/eval/finaleval
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
JOB_ID=${LSB_JOBID:-manual}
STEP_DIR=$FINAL/paper_report/logs/c1_c2_full_patch_reassessment_${JOB_ID}
STATUS=$STEP_DIR/status.tsv

mkdir -p "$STEP_DIR"
cd "$PROJECT"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

record() {
  printf '%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$1" "$2" | tee -a "$STATUS"
}

run_step() {
  local name=$1
  shift
  record START "$name"
  if "$@" >>"$STEP_DIR/${name}.log" 2>&1; then
    record DONE "$name"
  else
    local code=$?
    record "FAILED(${code})" "$name"
    tail -100 "$STEP_DIR/${name}.log" || true
    return "$code"
  fi
}

record RUN_BEGIN "job_${JOB_ID}"
record GPU "$($PYTHON -c 'import torch; print(torch.cuda.get_device_name(0))')"
run_step v100_fp32_guard "$PYTHON" -c 'import torch; assert torch.cuda.is_available(); name=torch.cuda.get_device_name(0); cc=torch.cuda.get_device_capability(0); bf16=torch.cuda.is_bf16_supported(); assert cc[0] == 7, (name, cc); assert not bf16, (name, cc, bf16); print({"gpu": name, "compute_capability": cc, "bf16_supported": bf16, "evaluation_precision": "float32"})'
run_step verify_c1_checkpoint "$PYTHON" -B "$FINAL/paper_report/full_patch_he2rna/verify_full_patch_checkpoint.py" --dataset c1
run_step verify_c2_checkpoint "$PYTHON" -B "$FINAL/paper_report/full_patch_he2rna/verify_full_patch_checkpoint.py" --dataset c2
run_step c1_c2_full_patch_reassessment \
  "$PYTHON" -B "$FINAL/paper_report/run_full_patch_new_experiments.py" \
  --datasets c1 c2 --require-fp32 \
  --batch-size 8 --feature-batch-size 16 --num-workers 4
record RUN_COMPLETE "job_${JOB_ID}"

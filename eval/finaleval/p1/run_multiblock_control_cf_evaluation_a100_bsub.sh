#!/bin/bash
#BSUB -q c02516
#BSUB -m n-62-18-13
#BSUB -J p1_mb_eval
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process:mig=1/1"
#BSUB -W 24:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/p1_mb_eval_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/p1_mb_eval_%J.err

set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
RNA=$PROJECT/eval/finaleval/p1/newrnacontrol
CF=$PROJECT/eval/finaleval/p1/newcf
RNA_RESULT=$RNA/results_multiblock
CF_RESULT=$CF/results_multiblock
AUDIT=$RNA_RESULT/evaluator_audit/audit.json
LOG_ROOT=$PROJECT/eval/finaleval/p1/logs/p1_mb_eval_${LSB_JOBID:-manual}
STATUS=$LOG_ROOT/status.tsv

mkdir -p "$LOG_ROOT"
cd "$PROJECT"
export PERTURBFLOW_P1_EXPERIMENT_VARIANT=multiblock_20261007
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

record() {
  printf '%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$1" "$2" | tee -a "$STATUS"
}

run_step() {
  local name=$1
  shift
  record START "$name"
  if "$@" >>"$LOG_ROOT/${name}.log" 2>&1; then
    record DONE "$name"
  else
    local code=$?
    record "FAILED(${code})" "$name"
    tail -100 "$LOG_ROOT/${name}.log" || true
    return "$code"
  fi
}

record RUN_BEGIN "host=$(hostname) device=${CUDA_VISIBLE_DEVICES:-unset} variant=$PERTURBFLOW_P1_EXPERIMENT_VARIANT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$STATUS"

run_step evaluator_audit "$PYTHON" -B "$RNA/audit_evaluator.py" \
  --panel-dir "$RNA_RESULT/panel" \
  --output-dir "$RNA_RESULT/evaluator_audit" \
  --batch-size 16 --num-workers 4 --device cuda

for seed in 1000 2000 3000 4000 5000 6000 7000 8000; do
  run_step "rna_${seed}" "$PYTHON" -B "$RNA/evaluate_rna.py" \
    --condition geneflow_cfg1 --generation-seed "$seed" \
    --panel-dir "$RNA_RESULT/panel" --run-root "$RNA_RESULT/runs" \
    --audit-path "$AUDIT" --batch-size 16 --num-workers 4 --device cuda
done

for shard in {0..11}; do
  printf -v shard_name '%02d' "$shard"
  run_step "cf_${shard_name}" "$PYTHON" -B "$CF/evaluate.py" \
    --condition geneflow_cfg1 --shard-index "$shard" --shard-count 12 \
    --panel-dir "$CF_RESULT/panel" --run-root "$CF_RESULT/runs" \
    --audit-path "$AUDIT" --score-batch-size 16 --device cuda
done

run_step rna_quality "$PYTHON" -B "$RNA/evaluate_quality.py" \
  --panel-dir "$RNA_RESULT/panel" --run-root "$RNA_RESULT/runs" \
  --output-dir "$RNA_RESULT/quality" --batch-size 16 --num-workers 4 --device cuda

run_step cf_quality "$PYTHON" -B "$CF/evaluate_quality.py" \
  --panel-dir "$CF_RESULT/panel" --run-root "$CF_RESULT/runs" \
  --output-dir "$CF_RESULT/quality" --shard-count 12 \
  --batch-size 16 --num-workers 4 --device cuda

run_step rna_summary "$PYTHON" -B "$RNA/summarize.py" \
  --run-root "$RNA_RESULT/runs" --quality-dir "$RNA_RESULT/quality" \
  --output-dir "$RNA_RESULT/report"

run_step cf_summary "$PYTHON" -B "$CF/summarize.py" \
  --panel-dir "$CF_RESULT/panel" --run-root "$CF_RESULT/runs" \
  --quality-dir "$CF_RESULT/quality" --output-dir "$CF_RESULT/report" \
  --shard-count 12

run_step final_authentication "$PYTHON" -B -c '
import json
from pathlib import Path

root = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1")
rna = root / "newrnacontrol/results_multiblock"
cf = root / "newcf/results_multiblock"
expected_checkpoint = "125fa4b8116071dd5625a59ecf659343fb8cbaa8d633fbd10694a2552c0faaec"

audit = json.loads((rna / "evaluator_audit/audit.json").read_text())
assert audit["continuous_readout_eligible"] is True
assert audit["evaluator_checkpoint_sha256"] == expected_checkpoint
assert audit["evaluator_preprocessing_mode"] == "full_patch"

for seed in range(1000, 8001, 1000):
    directory = rna / f"runs/geneflow_cfg1/seed_{seed}/seven_category_rna_evaluation"
    done = json.loads((directory / "evaluation_complete.json").read_text())
    protocol = json.loads((directory / "evaluation_protocol.json").read_text())
    assert done["prediction_count"] == 448
    assert protocol["stage"] == "full_patch_rna_readout"
    assert protocol["evaluator_checkpoint_sha256"] == expected_checkpoint

total_cf_rows = 0
for shard in range(12):
    directory = cf / f"runs/geneflow_cfg1/shard_{shard:02d}/seven_category_evaluation"
    done = json.loads((directory / "evaluation_complete.json").read_text())
    protocol = json.loads((directory / "evaluation_protocol.json").read_text())
    total_cf_rows += int(done["metric_row_count"])
    assert protocol["stage"] == "full_patch_counterfactual_evaluation"
    assert protocol["primary_output_variant"] == "raw_target"
    assert protocol["evaluator_checkpoint_sha256"] == expected_checkpoint
assert total_cf_rows == 1176, total_cf_rows

for path in (rna / "quality/evaluation_protocol.json", cf / "quality/evaluation_protocol.json"):
    protocol = json.loads(path.read_text())
    assert protocol["stage"] == "conditional_full_patch_uni2h_quality"

for path in (rna / "report/summary_complete.json", cf / "report/summary_complete.json"):
    report = json.loads(path.read_text())
    assert report["status"] == "baseline_complete_pending_v2"
print("authenticated P1 multiblock newRNAcontrol/newCF baseline evaluation")
'

record RUN_COMPLETE "baseline_evaluation_and_reports_authenticated"

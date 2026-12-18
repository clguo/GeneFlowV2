#!/bin/bash
#BSUB -q gpuh100
#BSUB -J p1_newrna_newcf_fullpatch
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/newrna_newcf_fullpatch_h100_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/newrna_newcf_fullpatch_h100_%J.err



PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
FINAL=$PROJECT/eval/finaleval
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
RNA=$FINAL/p1/newrnacontrol
CF=$FINAL/p1/newcf
RNA_RUN_ROOT=$RNA/results_no_roi/runs
CF_RUN_ROOT=$CF/results_no_roi/runs
JOB_ID=${LSB_JOBID:-manual}
STEP_LOG_DIR=$FINAL/p1/logs/newrna_newcf_fullpatch_h100_${JOB_ID}
STATUS=$STEP_LOG_DIR/status.tsv

mkdir -p "$STEP_LOG_DIR"
cd "$PROJECT"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

record() {
  printf '%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$1" "$2" | tee -a "$STATUS"
}

run_step() {
  local name=$1
  shift
  record START "$name"
  if "$@" >>"$STEP_LOG_DIR/${name}.log" 2>&1; then
    record DONE "$name"
  else
    local code=$?
    record "FAILED(${code})" "$name"
    tail -100 "$STEP_LOG_DIR/${name}.log" || true
    return "$code"
  fi
}

generation_is_current() {
  local run=$1
  local condition=$2
  local study=$3
  "$PYTHON" -B -c '
import json, pathlib, sys
run, condition, study = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
protocol = json.loads((run / "generation_protocol.json").read_text())
model = protocol["model"]
expected = (
    "57f1065036d1eb4a61ea310a578730adcaef1a9cd5e7645972a3091de241fca7"
    if condition.startswith("geneflowv4") else
    "c37d0671a01b5ae4247ef3e3340580f88027bd7bd5b4cc46d572ced5122e7ef4"
)
assert protocol["condition"] == condition
assert model["checkpoint_sha256"] == expected
if condition.startswith("geneflowv4"):
    assert int(model["checkpoint_epoch"]) == 21
assert "no ROI" in protocol["saved_image_contract"]
if study == "rna":
    assert protocol["suite"] == "p1_seven_category_rna_control_full_patch_v3"
else:
    assert protocol["suite"] == "p1_seven_category_bidirectional_cf_raw_target_v3"
    assert protocol["primary_output"] == "raw_target"
' "$run" "$condition" "$study"
}

generation_needs_overwrite() {
  local run=$1
  local condition=$2
  local study=$3
  [[ -d "$run" ]] || return 1
  [[ -s "$run/generation_complete.json" ]] || return 0
  generation_is_current "$run" "$condition" "$study" >/dev/null 2>&1 || return 0
  return 1
}

generate_rna() {
  local condition=$1
  local seed=$2
  local run=$RNA_RUN_ROOT/$condition/seed_$seed
  local extra=()
  if generation_needs_overwrite "$run" "$condition" rna; then
    extra=(--overwrite)
  fi
  "$PYTHON" -B "$FINAL/p1/run_cached_generation.py" control \
    --condition "$condition" \
    --generation-seed "$seed" \
    --panel-dir "$RNA/results/panel" \
    --output-root "$RNA_RUN_ROOT" \
    --batch-panels 1 \
    --device cuda \
    "${extra[@]}"
  generation_is_current "$run" "$condition" rna
}

generate_cf() {
  local condition=$1
  local shard=$2
  local shard_name
  printf -v shard_name '%02d' "$shard"
  local run=$CF_RUN_ROOT/$condition/shard_$shard_name
  local extra=()
  if generation_needs_overwrite "$run" "$condition" cf; then
    extra=(--overwrite)
  fi
  "$PYTHON" -B "$FINAL/p1/run_cached_generation.py" cf \
    --condition "$condition" \
    --shard-index "$shard" \
    --shard-count 12 \
    --panel-dir "$CF/results/panel" \
    --output-root "$CF_RUN_ROOT" \
    --batch-size 2 \
    --device cuda \
    "${extra[@]}"
  generation_is_current "$run" "$condition" cf
}

verify_generator_checkpoints() {
  "$PYTHON" -B -c '
from eval.finaleval.p1.newrnacontrol.methods import authenticate_checkpoint
baseline = dict(authenticate_checkpoint("official_arch_v4_hparams"))
v4 = dict(authenticate_checkpoint("full_v4"))
assert v4["checkpoint_epoch"] == 21, v4
assert v4["checkpoint_sha256"] == "57f1065036d1eb4a61ea310a578730adcaef1a9cd5e7645972a3091de241fca7", v4
assert "patience15_from_best17" in v4["checkpoint_path"], v4
print({"baseline": baseline, "geneflowv4": v4})
'
}

verify_final_outputs() {
  "$PYTHON" -B -c '
import json, pathlib
root = pathlib.Path("/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval")
conditions = ("geneflow_cfg1", "geneflowv4_cfg1", "geneflowv4_cfg2")
seeds = range(1000, 8001, 1000)
for condition in conditions:
    for seed in seeds:
        path = root / f"p1/newrnacontrol/results_no_roi/runs/{condition}/seed_{seed}/seven_category_rna_evaluation/evaluation_protocol.json"
        protocol = json.loads(path.read_text())
        assert protocol["evaluator_preprocessing_mode"] == "full_patch", path
        assert "no ROI crop or mask" in protocol["input_protocol"], path
    for shard in range(12):
        path = root / f"p1/newcf/results_no_roi/runs/{condition}/shard_{shard:02d}/seven_category_evaluation/evaluation_protocol.json"
        protocol = json.loads(path.read_text())
        assert protocol["stage"] == "full_patch_counterfactual_evaluation", path
        assert protocol["primary_output_variant"] == "raw_target", path
        assert "no ROI crop, mask, or residual compositing" in protocol["input_protocol"], path
for path in (
    root / "p1/newrnacontrol/results_no_roi/quality/evaluation_protocol.json",
    root / "p1/newcf/results_no_roi/quality/evaluation_protocol.json",
):
    protocol = json.loads(path.read_text())
    assert "full_patch" in protocol["stage"], path
    assert "no ROI crop or mask" in protocol["input_protocol"], path
for path in (
    root / "p1/newrnacontrol/results_no_roi/report/summary_complete.json",
    root / "p1/newcf/results_no_roi/report/summary_complete.json",
):
    payload = json.loads(path.read_text())
    assert payload.get("status") == "complete", path
part = json.loads((root / "paper_report/full_patch_reassessment_parts/p1_complete.json").read_text())
assert part.get("complete") is True and "no ROI crop or mask" in part["input_protocol"], part
print("verified all P1 full-patch generation, RNA/CF evaluation, quality metrics, and summaries")
'
}

record RUN_BEGIN "job_${JOB_ID}"
record GPU "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"

run_step authenticate_epoch21 verify_generator_checkpoints
run_step verify_full_patch_evaluator \
  "$PYTHON" -B "$FINAL/paper_report/full_patch_he2rna/verify_full_patch_checkpoint.py" \
  --dataset p1

if [[ ! -s "$RNA/results/panel/panel_protocol.json" || ! -s "$RNA/results/panel/rna_panel_manifest.csv" ]]; then
  run_step build_rna_panel "$PYTHON" -B "$RNA/build_panel.py"
fi
if [[ ! -s "$CF/results/panel/pair_protocol.json" || ! -s "$CF/results/panel/pair_manifest.csv" ]]; then
  run_step build_cf_panel "$PYTHON" -B "$CF/build_pair_manifest.py"
fi
if [[ ! -s "$CF/results/panel/quality_reference_protocol.json" || ! -s "$CF/results/panel/quality_reference_manifest.csv" ]]; then
  run_step build_cf_quality_reference "$PYTHON" -B "$CF/build_quality_reference.py"
fi

for condition in geneflow_cfg1 geneflowv4_cfg1 geneflowv4_cfg2; do
  for seed in 1000 2000 3000 4000 5000 6000 7000 8000; do
    run_step "rna_generate_${condition}_${seed}" generate_rna "$condition" "$seed"
  done
done

for condition in geneflow_cfg1 geneflowv4_cfg1 geneflowv4_cfg2; do
  for shard in {0..11}; do
    printf -v shard_name '%02d' "$shard"
    run_step "cf_generate_${condition}_${shard_name}" generate_cf "$condition" "$shard"
  done
done

run_step full_patch_evaluation_and_summary \
  "$PYTHON" -B "$FINAL/paper_report/run_full_patch_new_experiments.py" \
  --datasets p1 \
  --require-fp32 \
  --batch-size 8 \
  --feature-batch-size 16 \
  --num-workers 4

run_step verify_final_outputs verify_final_outputs
record RUN_COMPLETE "job_${JOB_ID}"

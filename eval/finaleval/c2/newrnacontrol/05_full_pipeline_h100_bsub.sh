#!/bin/bash
#BSUB -q gpuh100
#BSUB -J c2_new_full_pipeline
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newrnacontrol/logs/full_pipeline_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newrnacontrol/logs/full_pipeline_%J.err

set -euo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
RNA=$PROJECT/eval/finaleval/c2/newrnacontrol
CF=$PROJECT/eval/finaleval/c2/newcf

cd "$PROJECT"

"$PYTHON" -B "$RNA/audit_evaluator.py" \
  --device cuda --batch-size 16 --num-workers 8

run_rna_generation() {
  local condition=$1
  local seed=$2
  local run=$RNA/results/runs/$condition/seed_$seed
  local extra=()
  if [[ -d "$run" && ! -f "$run/generation_complete.json" ]]; then
    extra=(--overwrite)
  fi
  "$PYTHON" -B "$RNA/generate.py" \
    --condition "$condition" --generation-seed "$seed" --device cuda \
    "${extra[@]}"
}

for condition in geneflow_cfg1 geneflowv2_cfg1 geneflowv2_cfg2; do
  for seed in 1000 2000 3000 4000 5000 6000 7000 8000; do
    run_rna_generation "$condition" "$seed"
    "$PYTHON" -B "$RNA/evaluate_rna.py" \
      --condition "$condition" --generation-seed "$seed" --device cuda
  done
done

"$PYTHON" -B "$RNA/evaluate_quality.py" \
  --device cuda --batch-size 16 --num-workers 8
"$PYTHON" -B "$RNA/summarize.py"

run_cf_generation() {
  local condition=$1
  local run=$CF/results/runs/$condition/shard_00
  local extra=()
  if [[ -d "$run" && ! -f "$run/generation_complete.json" ]]; then
    extra=(--overwrite)
  fi
  "$PYTHON" -B "$CF/generate.py" \
    --condition "$condition" --shard-index 0 --shard-count 1 --device cuda \
    "${extra[@]}"
}

for condition in geneflow_cfg1 geneflowv2_cfg1 geneflowv2_cfg2; do
  run_cf_generation "$condition"
  "$PYTHON" -B "$CF/evaluate.py" \
    --condition "$condition" --shard-index 0 --shard-count 1 --device cuda
done

"$PYTHON" -B "$CF/evaluate_quality.py" \
  --shard-count 1 --device cuda --batch-size 16 --num-workers 8
"$PYTHON" -B "$CF/summarize.py" --shard-count 1

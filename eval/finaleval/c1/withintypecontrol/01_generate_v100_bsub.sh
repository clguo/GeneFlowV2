#!/bin/bash
#BSUB -q gpuv100
#BSUB -J c1_withintype_gen
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "select[gpu32gb]"
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c1/withintypecontrol/logs/generate_v100_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c1/withintypecontrol/logs/generate_v100_%J.err

set -euo pipefail

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
EXPERIMENT_DIR="$PROJECT_DIR/eval/finaleval/c1/withintypecontrol"
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python

cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

echo "host=$(hostname) job=${LSB_JOBID:-unknown}; running all 24 tasks sequentially on one GPU"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader

for condition in geneflow_cfg1 geneflowv2_cfg1 geneflowv2_cfg2; do
  for generation_seed in 1000 2000 3000 4000 5000 6000 7000 8000; do
    run_dir="$EXPERIMENT_DIR/results/runs/$condition/seed_$generation_seed"
    generate_args=(
      --condition "$condition"
      --generation-seed "$generation_seed"
      --batch-pairs 4
      --device cuda
    )

    # Completed runs are authenticated and skipped by generate.py. An
    # interrupted run is regenerated in place to produce a complete manifest.
    if [[ -d "$run_dir" && ! -f "$run_dir/generation_complete.json" ]]; then
      generate_args+=(--overwrite)
    fi

    echo "starting condition=$condition seed=$generation_seed"
    "$PYTHON" -B "$EXPERIMENT_DIR/generate.py" "${generate_args[@]}"
  done
done

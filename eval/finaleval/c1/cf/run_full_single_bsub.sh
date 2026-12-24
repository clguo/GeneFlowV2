#!/bin/bash
#BSUB -q gpuh100
#BSUB -J c1_cf_full_single
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c1/cf/logs/full_single_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c1/cf/logs/full_single_%J.err


source ~/.bashrc
conda activate geneflow

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
CF_DIR="$PROJECT_DIR/eval/finaleval/c1/cf"
RESULT_ROOT="$CF_DIR/results/full"
CONDITIONS=(
  geneflow_cfg1
  geneflowv2_cfg1
  geneflowv2_cfg2
  geneflowv2_cfg3
  geneflowv2_cfg4
)

cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1

echo "Full C1 paired-image counterfactual study on one H100"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

for condition in "${CONDITIONS[@]}"; do
  shard_dir="$RESULT_ROOT/$condition/shard_00"
  resume_args=()
  if [[ -d "$shard_dir" && ! -f "$shard_dir/shard_complete.json" ]]; then
    resume_args+=(--overwrite)
  fi
  echo "Starting condition: $condition"
  python -B "$CF_DIR/run_full_counterfactual.py" \
    --condition "$condition" \
    --shard-index 0 \
    --shard-count 1 \
    --output-root "$RESULT_ROOT" \
    --solver euler \
    --steps 50 \
    --batch-size 8 \
    --score-batch-size 16 \
    "${resume_args[@]}"
done

echo "All generation/evaluation conditions complete; building report"
python -B "$CF_DIR/summarize_full_counterfactual.py" \
  --result-root "$RESULT_ROOT" \
  --shard-count 1 \
  --bootstrap-resamples 2000 \
  --sign-flip-resamples 10000

echo "Single-node C1 counterfactual study complete"

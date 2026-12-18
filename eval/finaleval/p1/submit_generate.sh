#!/bin/bash
set -euo pipefail

P1_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1
mkdir -p "$P1_DIR/logs"
cd "$P1_DIR"

submission=$(bsub < "$P1_DIR/01_generate_images_a100_bsub.sh")
echo "$submission"
job_id=$(printf '%s\n' "$submission" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p')
test -n "$job_id"

timestamp=$(date -u +%Y%m%dT%H%M%SZ)
record="$P1_DIR/logs/submission_${timestamp}.txt"
{
  echo "job_id=$job_id"
  echo "queue=gpua100"
  echo "walltime=24:00"
  echo "cpu_slots=8"
  echo "memory=32GB"
  echo "gpu=num=1:mode=exclusive_process"
  echo "checkpoint=/work3/chagu/extraspace/iclr2027/PerturbFlow/h100_results/geneflow_official_arch_v4_hparams_p1_spatial_80_20_seed42/checkpoints/best_checkpoint.pt"
  echo "output=$P1_DIR/results/geneflow_official_arch_v4_hparams/seed_1000_dopri5_conditional"
  echo "stdout=$P1_DIR/logs/generate_${job_id}.out"
  echo "stderr=$P1_DIR/logs/generate_${job_id}.err"
  echo "submitted_utc=$timestamp"
} > "$record"

echo "Submission record: $record"

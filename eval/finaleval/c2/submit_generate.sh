#!/bin/bash

C2_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2
mkdir -p "$C2_DIR/logs"
cd "$C2_DIR"

submission=$(bsub < "$C2_DIR/01_generate_images_a100_bsub.sh")
echo "$submission"
job_id=$(printf '%s\n' "$submission" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p')
test -n "$job_id"

timestamp=$(date -u +%Y%m%dT%H%M%SZ)
record="$C2_DIR/logs/submission_${timestamp}.txt"
{
  echo "job_id=$job_id"
  echo "queue=gpua100"
  echo "walltime=24:00"
  echo "memory=32GB"
  echo "gpu=num=1:mode=exclusive_process"
  echo "checkpoint=/work3/chagu/extraspace/iclr2027/PerturbFlow/h100_results/geneflow_official_arch_v2_hparams_c2_spatial_80_20_seed42/checkpoints/best_checkpoint.pt"
  echo "output=$C2_DIR/results/geneflow_official_arch_v2_hparams/seed_1000_dopri5_conditional"
  echo "stdout=$C2_DIR/logs/generate_${job_id}.out"
  echo "stderr=$C2_DIR/logs/generate_${job_id}.err"
  echo "submitted_utc=$timestamp"
} > "$record"

echo "Submission record: $record"

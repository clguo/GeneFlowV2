#!/bin/bash
set -Eeo pipefail

C2_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2
BSUB_FILE=$C2_DIR/02_generate_geneflowv4_cfg2_h100_bsub.sh
OUTPUT=$C2_DIR/results/geneflowv4/seed_1000_dopri5_cfg2
mkdir -p "$C2_DIR/logs" "$OUTPUT"
cd "$C2_DIR"

submission=$(bsub < "$BSUB_FILE")
echo "$submission"
job_id=$(printf '%s\n' "$submission" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p')
test -n "$job_id"

timestamp=$(date -u +%Y%m%dT%H%M%SZ)
record="$C2_DIR/logs/geneflowv4_cfg2_submission_${timestamp}.txt"
{
  echo "job_id=$job_id"
  echo "queue=gpuh100"
  echo "walltime=24:00"
  echo "memory=40GB"
  echo "gpu=num=1:mode=exclusive_process"
  echo "method=GeneFlowV4"
  echo "dataset=C2"
  echo "guidance_scale=2.0"
  echo "generation_seed=1000"
  echo "checkpoint=/work3/chagu/extraspace/iclr2027/PerturbFlow/h100_results/geneflowv4_c2_expression_routed_spatial_80_20_seed42_v2/checkpoints/best_checkpoint.pt"
  echo "output=$OUTPUT"
  echo "stdout=$C2_DIR/logs/geneflowv4_cfg2_generate_${job_id}.out"
  echo "stderr=$C2_DIR/logs/geneflowv4_cfg2_generate_${job_id}.err"
  echo "submitted_utc=$timestamp"
} > "$record"

echo "Submission record: $record"

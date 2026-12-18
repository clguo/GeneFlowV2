#!/bin/bash
set -Eeo pipefail
set +u
CFG_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$CFG_DIR/logs" "$CFG_DIR/results" "$CFG_DIR/run_records"
cd "$CFG_DIR"
generation_submission=$(bsub < "$CFG_DIR/01_generate_images_bsub.sh")
echo "$generation_submission"
generation_job_id=$(printf '%s\n' "$generation_submission" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p')
test -n "$generation_job_id"
metrics_submission=$(bsub -w "done(${generation_job_id})" < "$CFG_DIR/02_evaluate_metrics_bsub.sh")
echo "$metrics_submission"
metrics_job_id=$(printf '%s\n' "$metrics_submission" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p')
test -n "$metrics_job_id"
timestamp=$(date -u +%Y%m%dT%H%M%SZ)
record="$CFG_DIR/logs/submission_${timestamp}.txt"
{
  echo "cfg_folder=CFG2"
  echo "guidance_scale=2.0"
  echo "generation_seed=1000"
  echo "generation_job_id=$generation_job_id"
  echo "metrics_job_id=$metrics_job_id"
  echo "metrics_dependency=done(${generation_job_id})"
} > "$record"
echo "Submission record: $record"

#!/bin/bash
#BSUB -q gpuh100
#BSUB -J p1_v4_k128_h100
#BSUB -n 5
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o geneflowv4_p1_k128_multiblock_h100_%J.out
#BSUB -e geneflowv4_p1_k128_multiblock_h100_%J.err

set -Euo pipefail

PROJECT_DIR=/work3/chagu/extraspace/iclr2027/PerturbFlow
TRAIN_SCRIPT=$PROJECT_DIR/train_geneflowv4_p1_k128_multiblock_a100_bsub.sh
OUTPUT=$PROJECT_DIR/h100_results/geneflowv4_p1_expression_routed_k128_multiblock_80_20_splitseed424242_trainseed42_batch4
SELF=$PROJECT_DIR/train_geneflowv4_p1_k128_multiblock_h100_bsub.sh

cd "$PROJECT_DIR"

# Leave enough time before LSF's 24-hour limit for timeout to stop the trainer
# cleanly and submit a continuation. The trainer checkpoints every 500 steps.
set +e
timeout --signal=TERM --kill-after=60s 84600s bash "$TRAIN_SCRIPT"
status=$?
set -e

if [ "$status" -eq 124 ]; then
  if [ ! -f "$OUTPUT/checkpoints/latest_checkpoint.pt" ]; then
    echo "Timed out without a resumable checkpoint: $OUTPUT/checkpoints/latest_checkpoint.pt" >&2
    exit 1
  fi
  echo "Time slice complete; submitting the next H100 continuation."
  bsub < "$SELF" | tee -a "$OUTPUT/h100_continuations.log"
elif [ "$status" -ne 0 ]; then
  echo "Training exited with status $status; not auto-resubmitting." >&2
  exit "$status"
fi

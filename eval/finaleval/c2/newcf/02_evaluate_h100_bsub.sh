#!/bin/bash
#BSUB -q gpuh100
#BSUB -J "c2_newcf_eval[1-36]%8"
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newcf/logs/evaluate_%J_%I.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newcf/logs/evaluate_%J_%I.err

set -euo pipefail
SUITE=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newcf
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
CONDITIONS=(geneflow_cfg1 geneflowv4_cfg1 geneflowv4_cfg2)
INDEX=$((LSB_JOBINDEX - 1))
CONDITION=${CONDITIONS[$((INDEX / 12))]}
SHARD=$((INDEX % 12))
mkdir -p "$SUITE/logs"
cd /work3/chagu/extraspace/iclr2027/PerturbFlow
"$PYTHON" -B "$SUITE/evaluate.py" --condition "$CONDITION" --shard-index "$SHARD" --shard-count 12 --device cuda


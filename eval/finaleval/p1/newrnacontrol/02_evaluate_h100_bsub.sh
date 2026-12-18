#!/bin/bash
#BSUB -q gpuh100
#BSUB -J "p1_newrna_eval[1-24]%8"
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/newrnacontrol/logs/evaluate_%J_%I.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/newrnacontrol/logs/evaluate_%J_%I.err

set -euo pipefail
SUITE=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/newrnacontrol
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
CONDITIONS=(geneflow_cfg1 geneflowv4_cfg1 geneflowv4_cfg2)
SEEDS=(1000 2000 3000 4000 5000 6000 7000 8000)
INDEX=$((LSB_JOBINDEX - 1))
CONDITION=${CONDITIONS[$((INDEX / 8))]}
SEED=${SEEDS[$((INDEX % 8))]}
mkdir -p "$SUITE/logs"
cd /work3/chagu/extraspace/iclr2027/PerturbFlow
"$PYTHON" -B "$SUITE/evaluate_rna.py" --condition "$CONDITION" --generation-seed "$SEED" --device cuda


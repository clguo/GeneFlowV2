#!/bin/bash
#BSUB -q gpuh100
#BSUB -J c2_newrna_audit
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 02:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newrnacontrol/logs/audit_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newrnacontrol/logs/audit_%J.err

set -euo pipefail
SUITE=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newrnacontrol
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
mkdir -p "$SUITE/logs"
cd /work3/chagu/extraspace/iclr2027/PerturbFlow
"$PYTHON" -B "$SUITE/audit_evaluator.py" --device cuda --batch-size 16 --num-workers 8


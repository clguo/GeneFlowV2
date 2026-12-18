#!/bin/bash
#BSUB -q hpc
#BSUB -J p1_newrna_summary
#BSUB -n 4
#BSUB -W 02:00
#BSUB -R "rusage[mem=16GB]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/newrnacontrol/logs/summary_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/newrnacontrol/logs/summary_%J.err

set -euo pipefail
SUITE=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/newrnacontrol
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
mkdir -p "$SUITE/logs"
cd /work3/chagu/extraspace/iclr2027/PerturbFlow
"$PYTHON" -B "$SUITE/summarize.py"


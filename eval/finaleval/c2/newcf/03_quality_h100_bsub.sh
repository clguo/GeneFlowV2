#!/bin/bash
#BSUB -q gpuh100
#BSUB -J c2_newcf_quality
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 08:00
#BSUB -R "rusage[mem=48GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newcf/logs/quality_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newcf/logs/quality_%J.err

set -euo pipefail
SUITE=/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/newcf
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
mkdir -p "$SUITE/logs"
cd /work3/chagu/extraspace/iclr2027/PerturbFlow
if [ ! -f "$SUITE/results/panel/quality_reference_manifest.csv" ]; then
  "$PYTHON" -B "$SUITE/build_quality_reference.py"
fi
"$PYTHON" -B "$SUITE/evaluate_quality.py" --device cuda --batch-size 16 --num-workers 8


#!/bin/bash
#BSUB -q gpuh100
#BSUB -J c1_withintype_eval
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c1/withintypecontrol/logs/evaluate_h100_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c1/withintypecontrol/logs/evaluate_h100_%J.err

set -euo pipefail

exec bash /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c1/withintypecontrol/02_evaluate_h100sh.sh

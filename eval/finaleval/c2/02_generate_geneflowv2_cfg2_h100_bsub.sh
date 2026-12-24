#!/bin/bash
# Submit exactly with: bsub < 02_generate_geneflowv2_cfg2_h100_bsub.sh
#BSUB -q gpuh100
#BSUB -J c2_gf4_cfg2_s1000_gen
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/logs/geneflowv2_cfg2_generate_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/logs/geneflowv2_cfg2_generate_%J.err

set -Eeo pipefail
set +u
bash /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/c2/run_generate_geneflowv2_cfg2.sh

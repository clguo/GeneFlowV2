#!/bin/bash
# Submit exactly with: bsub < submit_multiblock_geneflowv2_k128_9metrics_h100_2h.sh
#BSUB -q gpuh100
#BSUB -J p1_gf4_k128_9metrics
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=40GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/geneflowv2_k128_9metrics_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/geneflowv2_k128_9metrics_%J.err

set -Eeuo pipefail
bash /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/run_multiblock_geneflowv2_k128_9metrics_h100.sh

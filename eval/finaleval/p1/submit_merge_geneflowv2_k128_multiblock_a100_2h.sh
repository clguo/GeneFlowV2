#!/bin/bash
#BSUB -q gpua100
#BSUB -m "n-62-18-10 n-62-18-11"
#BSUB -J p1_gf4_k128_merge
#BSUB -n 5
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/geneflowv2_k128_merge_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/geneflowv2_k128_merge_%J.err

set -Eeo pipefail
bash /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/run_merge_geneflowv2_k128_multiblock_a100.sh

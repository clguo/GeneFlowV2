#!/bin/bash
# P1_GF4_SHARD_INDEX must be supplied with bsub -env.
#BSUB -q gpuh100
#BSUB -J p1_gf4_k128_shard
#BSUB -n 5
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/geneflowv4_k128_shard_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/geneflowv4_k128_shard_%J.err

set -Eeo pipefail
bash /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/run_generate_geneflowv4_k128_multiblock_shard_a100.sh

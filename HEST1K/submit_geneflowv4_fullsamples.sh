#!/usr/bin/env bash
#BSUB -q gpuh100
#BSUB -J gf4_hest_full
#BSUB -n 5
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
# Five slots are used by the trainer plus four dataloader workers.  LSF applies
# rusage[mem] per slot, so 8 GB reserves 40 GB total (the observed peak is <5 GB).
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/geneflowv4_fullsamples_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/geneflowv4_fullsamples_%J.err
set -euo pipefail
cd /work3/chagu/extraspace/iclr2027/PerturbFlow
bash HEST1K/train_geneflowv4_fullsamples.sh

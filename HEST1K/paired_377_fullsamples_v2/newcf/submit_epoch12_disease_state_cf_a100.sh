#!/usr/bin/env bash
#BSUB -q c02516
#BSUB -m n-62-18-13
#BSUB -app c02516_7g.80gb
#BSUB -J "hest_e12_cf[1-2]"
#BSUB -n 8
#BSUB -W 12:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_cf_%J_%I.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_cf_%J_%I.err

set -Eeuo pipefail
conditions=(geneflow_cfg1 geneflowv4_cfg2)
condition=${conditions[$LSB_JOBINDEX-1]}
bash /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/newcf/run_epoch12_disease_state_cf.sh "$condition"

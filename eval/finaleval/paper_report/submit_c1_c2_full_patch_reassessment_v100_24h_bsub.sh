#!/bin/bash
#BSUB -q gpuv100
#BSUB -J c1c2_fullpatch_eval_fp32
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process:gmodel=TeslaV100_SXM2_32GB"
#BSUB -W 24:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/paper_report/logs/c1_c2_fullpatch_v100_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/paper_report/logs/c1_c2_fullpatch_v100_%J.err

set -Eeuo pipefail
bash /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/paper_report/run_c1_c2_full_patch_reassessment_v100.sh

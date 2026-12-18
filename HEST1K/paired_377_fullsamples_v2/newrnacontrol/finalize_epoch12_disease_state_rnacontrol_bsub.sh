#!/usr/bin/env bash
#BSUB -q hpc
#BSUB -J hest_e12_rnactrl_report
#BSUB -n 2
#BSUB -W 1:00
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_rnactrl_report_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_rnactrl_report_%J.err
# Submit with: bsub -w "done(<array job id>)" < finalize_epoch12_disease_state_rnacontrol_bsub.sh
set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
CONTROL=$PROJECT/HEST1K/paired_377_fullsamples_v2/newrnacontrol
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
cd "$PROJECT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$PYTHON" -B "$CONTROL/summarize_disease_state.py" \
  --conditions geneflow_cfg1 geneflowv4_cfg1 geneflowv4_cfg2
echo "Completed epoch-12 HEST-1K newrnacontrol report: $CONTROL/results_disease_state_epoch12_uni2h_last2_v1/report"

#!/usr/bin/env bash
#BSUB -q c02516
#BSUB -m n-62-18-13
#BSUB -app c02516_7g.80gb
#BSUB -J "hest_e12_cf_eval_recovery[1-3]"
#BSUB -n 8
#BSUB -W 2:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_cf_eval_recovery_%J_%I.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_cf_eval_recovery_%J_%I.err

set -Eeuo pipefail
PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
NEWCF=$PROJECT/HEST1K/paired_377_fullsamples_v2/newcf
RESULTS=$NEWCF/results_disease_state_epoch12_uni2h_last2_v1
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
READOUT=$PROJECT/HEST1K/he2rna_uni2h_last2_fullsamples_v2_c1c2_aligned_seed1701/best_he2rna_validator.pt
conditions=(geneflow_cfg1 geneflowv2_cfg1 geneflowv2_cfg2)
condition=${conditions[$LSB_JOBINDEX-1]}

cd "$PROJECT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1

"$PYTHON" -B "$NEWCF/evaluate_within_organ_pilot.py" \
  --condition "$condition" --panel-dir "$RESULTS/panel" \
  --run-root "$RESULTS/runs" --output-dir "$RESULTS/evaluation" \
  --he2rna-checkpoint "$READOUT" --shard-count 4 \
  --device cuda --batch-size 16 --num-workers 4

echo "Completed recovered epoch-12 disease-state evaluation: $condition"

#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
NEWCF=$PROJECT/HEST1K/paired_377_fullsamples_v2/newcf
RESULTS=$NEWCF/results_disease_state_epoch12_uni2h_last2_v1
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python

cd "$PROJECT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$PYTHON" -B "$NEWCF/summarize_four_metrics.py" \
  --result-root "$RESULTS" --conditions geneflow_cfg1 geneflowv2_cfg1 geneflowv2_cfg2
"$PYTHON" -B "$NEWCF/make_within_organ_pilot_montage.py" \
  --result-root "$RESULTS" --conditions geneflow_cfg1 geneflowv2_cfg1 geneflowv2_cfg2 \
  --selection-condition geneflowv2_cfg2 \
  --selection-metric rna_direction_cosine \
  --output "$RESULTS/report_four_metrics/representative_edits.png"

echo "Completed epoch-12 HEST-1K newcf report: $RESULTS/report_four_metrics"

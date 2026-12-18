#!/usr/bin/env bash
#BSUB -q c02516
#BSUB -m n-62-18-13
#BSUB -app c02516_7g.80gb
#BSUB -J hest_e12_rnactrl_all
#BSUB -n 8
#BSUB -W 12:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_rnactrl_all_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/HEST1K/paired_377_fullsamples_v2/logs/hest_e12_rnactrl_all_%J.err
# One A100 80GB runs everything: the three conditions run concurrently on the
# same GPU (each needs only a few GB), then the cross-condition report.
# Completed seeds are authenticated and skipped; interrupted seeds are regenerated.
set -Eeuo pipefail
PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
CONTROL=$PROJECT/HEST1K/paired_377_fullsamples_v2/newrnacontrol
LOGS=$PROJECT/HEST1K/paired_377_fullsamples_v2/logs
export OMP_NUM_THREADS=2

pids=()
for condition in geneflow_cfg1 geneflowv4_cfg1 geneflowv4_cfg2; do
  bash "$CONTROL/run_epoch12_disease_state_rnacontrol.sh" "$condition" \
    > "$LOGS/hest_e12_rnactrl_all_${LSB_JOBID}_${condition}.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status -ne 0 ]]; then
  echo "At least one condition failed; see per-condition logs." >&2
  exit 1
fi
bash -c "$(sed -n '/^set -Eeuo/,$p' "$CONTROL/finalize_epoch12_disease_state_rnacontrol_bsub.sh")"
echo "ALL DONE"

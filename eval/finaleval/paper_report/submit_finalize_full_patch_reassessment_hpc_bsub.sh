#!/bin/bash
#BSUB -q hpc
#BSUB -J fullpatch_report_merge
#BSUB -n 1
#BSUB -W 01:00
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/paper_report/logs/fullpatch_report_merge_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/paper_report/logs/fullpatch_report_merge_%J.err

set -Eeuo pipefail
PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
FINAL=$PROJECT/eval/finaleval
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python
cd "$PROJECT"
"$PYTHON" -B "$FINAL/paper_report/merge_full_patch_reassessment.py"
"$PYTHON" -B "$FINAL/paper_report/finalize_full_patch_report.py"
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory "$FINAL/paper_report" \
  "$FINAL/paper_report/C1_C2_NEWRNACONTROL_NEWCF_COMPLETE.tex"
test -s "$FINAL/paper_report/C1_C2_NEWRNACONTROL_NEWCF_COMPLETE.pdf"

#!/usr/bin/env bash
#BSUB -q c02516
#BSUB -m n-62-18-13
#BSUB -J hest1k_full_9metrics_a100
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/hest1k/logs/fullsamples_9metrics_a100_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/hest1k/logs/fullsamples_9metrics_a100_%J.err

set -Eeuo pipefail

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
RUN_DIR=$PROJECT/eval/finaleval/hest1k
EVALUATOR=$RUN_DIR/evaluate_geneflow_fullsamples_9metrics.py
OUTPUT=$RUN_DIR/results/geneflow_fullsamples/seed_1000_euler50_cfg2_9metrics
PYTHON=/work3/chagu/miniconda3/envs/geneflow/bin/python

cd "$PROJECT"
mkdir -p "$RUN_DIR/logs" "$OUTPUT"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

for required in \
  "$EVALUATOR" \
  "$PROJECT/HEST1K/geneflow_full_validation_cfg2_seed1000_euler50/generation_complete.json" \
  "$PROJECT/HEST1K/geneflow_full_validation_cfg2_seed1000_euler50/pairs_manifest.csv" \
  "$PROJECT/HEST1K/paired_377_fullsamples_v2/splits/val.parquet" \
  "$PROJECT/HEST1K/paired_377_fullsamples_v2/newrnacontrol/results/evaluator/training_complete.json" \
  "$PROJECT/HEST1K/paired_377_fullsamples_v2/newrnacontrol/results/evaluator/uni2h_ridge_readout.npz" \
  "$PROJECT/pretrained/UNI2-h/pytorch_model.bin"
do
  test -s "$required"
done

"$PYTHON" -c "import cv2,h5py,lpips,numpy,pandas,pyarrow,scipy,skimage,timm,torch,torchvision; from PIL import Image"
"$PYTHON" -m py_compile "$EVALUATOR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ! -s "$OUTPUT/image_metrics_complete.json" ]; then
  "$PYTHON" -B "$EVALUATOR" \
    --stage image \
    --device cuda \
    --image-batch-size 16 \
    --num-workers 4
else
  echo "Reusing completed full-sample HEST image metrics"
fi

if [ ! -s "$OUTPUT/rna_metrics_complete.json" ]; then
  "$PYTHON" -B "$EVALUATOR" --stage rna --device cuda
else
  echo "Reusing completed full-sample HEST RNA metrics"
fi

"$PYTHON" -B "$EVALUATOR" --stage finalize --device cuda

for artifact in \
  evaluation_complete.json evaluation_protocol.json final_metrics.csv \
  final_metrics.json final_metrics_row.tex image_metrics_complete.json \
  rna_metrics_complete.json
do
  test -s "$OUTPUT/$artifact"
done

cat "$OUTPUT/final_metrics_row.tex"
echo "Completed full-sample HEST-1k nine-metric evaluation: $OUTPUT"

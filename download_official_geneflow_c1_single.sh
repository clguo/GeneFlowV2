#!/bin/bash

# Download the official GeneFlow C1_single directory from:
# https://huggingface.co/wangmengbo/GeneFlow/tree/main/C1_single
#
# Run once on a server node with internet access:
#   bash download_official_geneflow_c1_single.sh
#
# Optional destination override:
#   OFFICIAL_DIR=/path/to/weights bash download_official_geneflow_c1_single.sh

source ~/.bashrc
conda activate geneflow

PROJECT_DIR="${PROJECT_DIR:-/work3/chagu/extraspace/iclr2027/PerturbFlow}"
OFFICIAL_DIR="${OFFICIAL_DIR:-$PROJECT_DIR/pretrained/wangmengbo_GeneFlow}"

cd "$PROJECT_DIR"

if ! python -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "Missing huggingface_hub in the geneflow environment." >&2
  echo "Install it once with:" >&2
  echo "  python -m pip install -U huggingface_hub" >&2
  exit 1
fi

python rectified/download_official_geneflow_c1_single.py \
  --repo_id wangmengbo/GeneFlow \
  --revision main \
  --subfolder C1_single \
  --output_dir "$OFFICIAL_DIR" \
  --max_workers 4

echo "Download and checkpoint validation completed."
python -m json.tool "$OFFICIAL_DIR/official_c1_single_download_manifest.json"

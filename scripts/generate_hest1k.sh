#!/bin/bash
# Generate HEST-1K validation images or TENX125 zero-shot images with the settings used on our
# cluster: EMA weights of the epoch-12 checkpoint, generation seed 1000, 50 explicit-Euler steps,
# classifier-free guidance 2.0. These are the arguments of HEST1K/run_geneflowv2_epoch12_validation_shard.sh
# and HEST1K/tenx125_zeroshot_v1/run_generation_interactive.sh.
#
# Usage:
#   bash scripts/generate_hest1k.sh hest1k  CHECKPOINT OUTPUT_ROOT [SHARD_INDEX] [SHARD_COUNT]
#   bash scripts/generate_hest1k.sh tenx125 CHECKPOINT OUTPUT_ROOT [SHARD_INDEX] [SHARD_COUNT]
# The data must sit at HEST1K/paired_377_fullsamples_v2 and HEST1K/tenx125_zeroshot_v1 inside this
# repository (download the HuggingFace dataset ChangluGuo/GeneFlowV2-HEST1K into HEST1K/).
# Shards split the cells deterministically; run every index (0 .. SHARD_COUNT-1) to cover them all.
# The cluster used 20 shards for HEST-1K and 3 for TENX125, and picked the batch size by GPU memory
# (2 on V100, 4 on A40/L40S, 6 on A100, 8 on H100); set BATCH_SIZE to change it (default 4).
set -euo pipefail
if [ "$#" -lt 3 ]; then
  sed -n '2,14p' "$0"; exit 2
fi
TARGET=$1 CHECKPOINT=$2 OUTPUT_ROOT=$3
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
case "$TARGET" in
  hest1k)
    SCRIPT=HEST1K/generate_geneflowv2_full_validation_shard.py
    ROOT=HEST1K/paired_377_fullsamples_v2
    COUNT=${5:-20} ;;
  tenx125)
    SCRIPT=HEST1K/tenx125_zeroshot_v1/generate_geneflowv2_tenx125.py
    ROOT=HEST1K/tenx125_zeroshot_v1
    COUNT=${5:-3} ;;
  *) echo "TARGET must be hest1k or tenx125" >&2; exit 2 ;;
esac
python -B "$SCRIPT" \
  --hest-root "$ROOT" \
  --checkpoint "$CHECKPOINT" \
  --output-root "$OUTPUT_ROOT" \
  --shard-index "${4:-0}" --shard-count "$COUNT" \
  --generation-seed 1000 --guidance-scale 2 --steps 50 \
  --batch-size "${BATCH_SIZE:-4}" --num-workers 2

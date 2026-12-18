#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 SHARD_INDEX QUEUE [HOST]" >&2
  exit 2
fi

PROJECT=/work3/chagu/extraspace/iclr2027/PerturbFlow
WORKER=$PROJECT/HEST1K/run_geneflowv4_epoch12_validation_shard.sh
OUTPUT_ROOT=$PROJECT/HEST1K/geneflowv4_epoch12_full_validation_cfg2_seed1000_euler50_20shards
SHARD_INDEX=$1
QUEUE=$2
HOST=${3:-}
SHARD_LABEL=$(printf '%02d' "$SHARD_INDEX")

case "$QUEUE" in
  gpuh100|gpua100|gpua40|gpuv100|gpua100i|gpuv100i|gpuvoltasxm2i|c02516|c47511|cabgpu|cabl40s|stenogpu) ;;
  *) echo "Unsupported batch queue: $QUEUE" >&2; exit 2 ;;
esac

mkdir -p "$OUTPUT_ROOT/logs"
gpu_mode=exclusive_process
app_args=()
walltime_args=( -W 24:00 )
case "$QUEUE" in
  gpua100i)
    gpu_mode=shared
    app_args=( -app amperesh )
    walltime_args=()
    ;;
  gpuv100i|gpuvoltasxm2i)
    gpu_mode=shared
    app_args=( -app voltash )
    walltime_args=()
    ;;
esac
bsub_args=(
  -q "$QUEUE" \
  -J "gf4h_e12_s${SHARD_LABEL}" \
  -n 4 \
  -gpu "num=1:mode=${gpu_mode}" \
  -R "rusage[mem=12GB]" \
  -R "span[hosts=1]" \
  -o "$OUTPUT_ROOT/logs/shard_${SHARD_LABEL}_%J.out" \
  -e "$OUTPUT_ROOT/logs/shard_${SHARD_LABEL}_%J.err" \
)
bsub_args+=( "${app_args[@]}" )
bsub_args+=( "${walltime_args[@]}" )
if [[ -n "$HOST" ]]; then
  bsub_args+=( -m "$HOST" )
fi
bsub "${bsub_args[@]}" /bin/bash "$WORKER" "$SHARD_INDEX"

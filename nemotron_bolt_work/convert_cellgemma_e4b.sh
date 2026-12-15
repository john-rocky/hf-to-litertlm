#!/usr/bin/env bash
# Usage: PY=... convert_cellgemma_e4b.sh OUTDIR CACHE_LENGTH PREFILL_LENGTHS [STEP...]
# PREFILL_LENGTHS may be one integer or a comma-separated list.
# Set CELLGEMMA_QUANT=int8 for dynamic channelwise int8 linears and embeddings.
# CELLGEMMA_GPU_COMPOSITES=False selects the exporter's CPU attention form.
# CELLGEMMA_RING_SIZE sets the local KV ring in tokens. CELLGEMMA_WINDOW_DECODE=1
# keeps the full KV state and gathers the local decode window. Use slice for contiguous reads.
# Use a fresh OUTDIR per form.
set -euo pipefail
if (( $# < 3 )); then
  echo "usage: $0 OUTDIR CACHE_LENGTH PREFILL_LENGTHS [fetch shim int4|int8 sections]" >&2
  exit 2
fi
dest=$1
cell_cache=$2
cell_prefill=$3
shift 3
if ! [[ $cell_cache =~ ^[1-9][0-9]*$ && $cell_prefill =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
  echo "expected positive integer cache and prefill lengths" >&2
  exit 2
fi
IFS=, read -ra lengths <<< "$cell_prefill"
for n in "${lengths[@]}"; do
  if (( n > cell_cache || cell_cache > 16384 )); then
    echo "require prefill <= cache <= 16384" >&2
    exit 2
  fi
done
REPO=google/cellgemma-e4b
REV=6212145e0131d3744171739ea5232afc6aaa7c76
NAME=cellgemma-e4b
# Optional CPU experiments. Defaults reproduce the original Bolt-style export.
quant=${CELLGEMMA_QUANT:-int4}
gpu_ops=${CELLGEMMA_GPU_COMPOSITES:-True}
ring=${CELLGEMMA_RING_SIZE:-}
window=${CELLGEMMA_WINDOW_DECODE:-0}
[[ $window == 0 || ( $window == 1 || $window == slice ) && -z $ring ]] || { echo "windowed decode needs full KV state" >&2; exit 2; }
case $quant in
  int4|int8) ;;
  *) echo "expected CELLGEMMA_QUANT=int4 or int8" >&2; exit 2 ;;
esac
[[ $gpu_ops == True || $gpu_ops == False ]] || exit 2
[[ -z $ring || $ring =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p "$dest/.done"
settings="$REV $cell_cache $cell_prefill"
if [[ $quant != int4 || $gpu_ops != True || -n $ring ]]; then
  settings+=" $quant $gpu_ops $ring"
fi
if [[ $window == 1 ]]; then settings+=" window-decode"; fi
if [[ $window == slice ]]; then settings+=" window-slice"; fi
if [[ -f $dest/.done/cellgemma-settings ]]; then
  if [[ $(cat "$dest/.done/cellgemma-settings") != "$settings" ]]; then
    echo "use a separate output directory for different export settings" >&2
    exit 2
  fi
elif [[ -n $(ls -A "$dest/.done") ]]; then
  echo "output directory already contains another recipe" >&2
  exit 2
fi
echo "$settings" > "$dest/.done/cellgemma-settings"

set -- "$dest" "$@"
source "$(dirname "$0")/convert_bolt_common.sh"

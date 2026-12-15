#!/usr/bin/env bash
# Usage: PY=... convert_cellgemma_e4b.sh OUTDIR CACHE_LENGTH PREFILL_LENGTHS [STEP...]
# Supply measured lengths. PREFILL_LENGTHS may be one integer or a comma-separated list.
set -euo pipefail
if (( $# < 3 )); then
  echo "usage: $0 OUTDIR CACHE_LENGTH PREFILL_LENGTHS [fetch shim int4 sections]" >&2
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
mkdir -p "$dest/.done"
settings="$REV $cell_cache $cell_prefill"
if [[ -f $dest/.done/cellgemma-settings ]]; then
  if [[ $(cat "$dest/.done/cellgemma-settings") != "$settings" ]]; then
    echo "use a separate output directory for different lengths" >&2
    exit 2
  fi
elif [[ -n $(ls -A "$dest/.done") ]]; then
  echo "output directory already contains another recipe" >&2
  exit 2
fi
echo "$settings" > "$dest/.done/cellgemma-settings"

set -- "$dest" "$@"
source "$(dirname "$0")/convert_bolt_common.sh"

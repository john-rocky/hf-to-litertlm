#!/usr/bin/env bash
# Rebuild MiniTranslator-2B int8 for LiteRT-LM 0.20 from its original Hub bundle.
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "usage: $0 HF_REPO REVISION FILE OUTPUT.litertlm" >&2
  exit 2
fi
repo=$1 rev=$2 file=$3 out=$4
[ ! -e "$out" ] || { echo "refusing to overwrite $out" >&2; exit 1; }
G=$(cd "$(dirname "$0")/../tools/gpu_graph" && pwd)
mkdir -p "$(dirname "$out")"
work=$(mktemp -d "$(dirname "$out")/rebuild_minitranslator_2b_v0200.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
measure() {
  local step=$1
  shift
  /usr/bin/time -f "$step  wall=%E  peak_RSS_KiB=%M" "$@"
}

measure venv uv venv --python 3.12 "$work/venv"
py=$work/venv/bin/python
measure install uv pip install --python "$py" ai-edge-litert==2.4.1 litert-lm-builder==0.19.0 \
  flatbuffers==26.12.11 numpy==2.5.5 protobuf==7.37.0 huggingface-hub==2.6.0
src=$(measure download "$work/venv/bin/hf" download "$repo" "$file" --revision "$rev" --quiet)
# The cache length, prefill signature and model type below are specific to this input.
echo "4276ba7d3936355f2e856baee1e44d00ff456acc5b18a37c32624b5d72f6fb53  $src" | measure verify sha256sum -c -

measure extract "$py" - "$G" "$src" "$work/src.tflite" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from litertlm_section_swap import is_model, items_of, range_writer, read_header

src, dst = sys.argv[2:]
graph, = [o for o in read_header(src).sectionMetadata.objects
          if is_model(o) and items_of(o).get("model_type") == "tf_lite_prefill_decode"]
with open(dst, "wb") as f:
    range_writer(src, graph.beginOffset, graph.endOffset)(f)
PY
measure cache "$py" "$G/cache_variant.py" "$work/src.tflite" "$work/kv.tflite" \
  --cache 2048 --report "$work/cache.json"
measure prefill "$py" "$G/prefill_bucket_clone.py" tflite "$work/kv.tflite" "$work/buckets.tflite" \
  --lengths 1024 --source prefill_128 --report "$work/prefill.json"
measure retrofit "$py" "$G/gpu_graph_retrofit.py" "$work/buckets.tflite" "$work/gpu.tflite" \
  --report "$work/retrofit.json"
measure swap "$py" "$G/litertlm_section_swap.py" "$src" "$work/new.litertlm" \
  --section "tf_lite_prefill_decode=$work/gpu.tflite"
measure metadata "$py" "$G/minitranslator_metadata.py" "$work/new.litertlm"
mv "$work/new.litertlm" "$out"
measure output sha256sum "$out"

#!/usr/bin/env bash
# bash qwen35_work/rebuild_qwen35_2b_v0200.sh WORK
# Use a fresh WORK. The script leaves intermediate files, timings, checks and logs in it.
set -euo pipefail
[ "$#" -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
Q=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$Q/.." && pwd)
mkdir -p "$1"
W=$(cd "$1" && pwd)
mkdir "$W/logs"
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
measure() {
  local label=$1
  shift
  local flags=(-v)
  if [ "$(uname -s)" = Darwin ]; then flags=(-l); fi
  echo "### $label $(date -u +%FT%TZ)"
  /usr/bin/time "${flags[@]}" "$@" 2>&1 | tee "$W/logs/$label.log"
}

measure export bash "$Q/export_qwen35_2b_gpu_composite.sh" "$W/export"
cd "$W"
# Use the 0.19.1 builder: litert-lm-builder 0.20.0 adds min_runtime_version.
uv venv --python 3.12 runtime
export PATH="$W/runtime/bin:$PATH" XR_PY="$W/runtime/bin/python"
uv pip install --python "$XR_PY" ai-edge-litert==2.4.1 litert-lm-builder==0.19.1 litert-lm==0.19.1 \
  flatbuffers==26.12.11 numpy==2.5.5 protobuf==7.37.0
export XR_TOOLS_PATH="$W/tools" XR_WORK_ROOT="$W/externalize" XR_STAGING_ROOT="$W/staging"
export XR_LITERT_LM="$W/runtime/bin/litert-lm" XR_BUILDER="$W/runtime/bin/litert-lm-builder" XR_PEEK="$W/runtime/bin/litert-lm-peek"
bash "$R/tools/externalize/fetch_tools.sh" "$XR_TOOLS_PATH"
cf=Qwen3.5-2B_int8_gpu_composite_cf.litertlm
measure externalize bash "$R/tools/externalize/externalize_repo.sh" litert-community/Qwen3.5-2B "$cf" \
  --source "$W/export/model_fp32act.litertlm" --no-hub --keep-float-inline --no-smoke

input=$XR_STAGING_ROOT/litert-community__Qwen3.5-2B/$cf
name=Qwen3.5-2B_int8_gpu_composite_v0200.litertlm
# The staging checksum includes this pack's UUID and creation timestamp.
measure bindings bash "$R/tools/conv_state/generate.sh" "$W/generated"
measure rewrite env PYTHONPATH="$W/generated" "$XR_PY" -s -P "$R/tools/conv_state/reexport.py" \
  "$input" "$W/$name" --direct-state --expect-sha256 "$(cut -d' ' -f1 "$input.sha256")" \
  --expect-size 2042724352 --report "$W/reexport.report.json"

rev=35ec147741659e16b156be7b46c35b2a624cb80a
measure download curl -fsSL --retry 3 "https://huggingface.co/litert-community/Qwen3.5-2B/resolve/$rev/$name" -o published.litertlm
[ "$(wc -c < published.litertlm)" -eq 2042986496 ]
echo '3310d2c2694c7a452e07100802d0e47bd19586be597ad2c3ff8af2cfcce17de7  published.litertlm' | shasum -a 256 -c -
measure sections "$XR_PY" -I "$Q/bundle_sections.py" sections.json published.litertlm "$name"
measure compare "$XR_PY" -I "$Q/compare_qwen35_2b.py" sections.json "$input"

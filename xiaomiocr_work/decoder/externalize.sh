#!/usr/bin/env bash
# Move the decoder's integer weights using the tools from fetch_tools.sh.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
lib=$root/tools/externalize/lib
src=${1:?quantized decoder}
dst=${2:?external weights working directory}
py=${XR_PY:?path to the builder environment Python}
tool=${XR_TOOLS_PATH:?path from fetch_tools.sh}/litert/tools/externalize_tflite_flatbuffer.py
export PYTHONPATH="$XR_TOOLS_PATH"
echo "5fa96fa600131b3964221dad0ff823358f2794e51084a70baf660b441dd4762c  $tool" | sha256sum -c -
floor=$("$py" "$lib/float_floor.py" "$src")
# This threshold keeps all float weights inline. The test below stops if
# float_floor.py reports a larger float weight for this graph.
threshold=24576
[[ "${floor%%[[:space:]]*}" -le "$threshold" ]]
echo "Threshold: $threshold"
echo "Largest float, float count, integer tensors below threshold: $floor"
"$py" "$tool" --input_model "$src" --output_dir "$dst" --group_name tflite_weights \
  --num_elements_threshold "$threshold"
"$py" "$lib/tflite_breakdown.py" --orig "prefill_decode=$src" --ext "prefill_decode=$dst/model.tflite" \
  --blob "prefill_decode=$dst/tflite_weights" --out "$dst/weights.md" --json "$dst/weights.json"
cat "$dst/weights.md"

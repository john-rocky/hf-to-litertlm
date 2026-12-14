#!/system/bin/sh
set -eu
cd "$(dirname "$0")"
root=$(pwd)
usage() { echo 'usage: run-pixel.sh CLIP LABEL [--rollout STEPS]' >&2; exit 2; }
case "$#" in 0|1|2) ;; 4) [ "$3" = --rollout ] || usage ;; *) usage ;; esac
clip=${1:-libri1}
label=${2:-$clip}
case "$clip" in libri1|vibeace) ;; *) echo "Choose libri1 or vibeace" >&2; exit 2 ;; esac
case "$label" in ""|.*|*[!a-zA-Z0-9_-]*) echo "Choose a result label using letters, digits, underscores or dashes" >&2; exit 2 ;; esac
if [ "$#" = 4 ]; then
    case "$4" in ""|0*|*[!0-9]*) usage ;; esac
    set -- --rollout "$4" "$root/fixtures/$clip/conditions.i32"
else
    set --
fi
mkdir -p "$root/cache" "$root/results"
result="$root/results/$label"
mkdir "$result" || { echo "Choose a fresh result label to preserve previous runs" >&2; exit 1; }
mkdir "$result/tensors"
export LD_LIBRARY_PATH="$root/runner${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The manifest and run script travel with this graph. Keep each graph's cache distinct.
digest=$(sha256sum manifest.json)
cache="$root/cache/${digest%% *}-litert232-arm64.xnnpack"
if "$root/runner/ftfl_paged" "$root/runner" "$root/graphs/generator.tflite" \
    "$root/fixtures/$clip/inputs" "$result/tensors" "$cache" "$@" >"$result/run.log" 2>&1; then
    cat "$result/run.log"
else
    rc=$?
    cat "$result/run.log" >&2
    exit "$rc"
fi

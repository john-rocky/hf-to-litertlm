#!/usr/bin/env bash
# Replay the first text and diffusion calls, one graph resident at a time.
set -euo pipefail
backend=${3-gpu}
variant=${4-int8}
if [[ $# -lt 2 || $# -gt 4 || -z $1 || -z $2 || ( $backend != cpu && $backend != gpu ) ||
      ( $variant != float32 && $variant != int8 && $variant != int4 ) ]]; then
    echo "Usage: $0 SERIAL OUT_DIR [cpu|gpu] [float32|int8|int4]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd -- "$2" && pwd) || exit 2
check=$out/check
rm -f "$check/phone_${variant}_$backend.json"
runner=${VOXCPM2_RUNNER-}
libs=${VOXCPM2_RUNNER_LIBS-}
remote=${VOXCPM2_REMOTE_DIR:-/data/local/tmp/voxcpm2-$$}
if [[ ! $remote =~ ^/data/local/tmp/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ ]]; then
    echo "VOXCPM2_REMOTE_DIR must be a new directory directly under /data/local/tmp" >&2
    exit 2
fi
required=("$out/convert_report.json" "$runner" "$libs/libLiteRt.so")
if [[ $backend == gpu ]]; then required+=("$libs/libLiteRtClGlAccelerator.so"); fi
for f in "${required[@]}"; do
    [[ -f $f ]] || { echo "Missing file: ${f:-set VOXCPM2_RUNNER and VOXCPM2_RUNNER_LIBS}" >&2; exit 2; }
done
py=(python3)
if command -v uv >/dev/null; then py=(uv run --project "$here/../.." --frozen python); fi
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
"${py[@]}" "$here/phone.py" prepare "$out" "$scratch" "$variant" || exit 2
command -v adb >/dev/null || { echo "adb is required" >&2; exit 2; }
device=(adb -s "$1")
logs=$check/phone-logs/${variant}_$backend
mkdir -p "$logs"
cleanup() {
    "${device[@]}" shell "rm -rf $remote" </dev/null >/dev/null 2>&1 ||
        echo "Warning: could not remove $remote from the phone" >&2
    rm -rf "$scratch"
}
run_device() {
    # Never remove a pre-existing directory on the device.
    "${device[@]}" shell "mkdir $remote" || return $?
    trap cleanup EXIT
    "${device[@]}" shell "mkdir $remote/libs" || return $?
    "${device[@]}" push "$runner" "$remote/check.run" || return $?
    "${device[@]}" push "$libs/libLiteRt.so" "$remote/libs/" || return $?
    if [[ $backend == gpu ]]; then
        "${device[@]}" push "$libs/libLiteRtClGlAccelerator.so" "$remote/libs/" || return $?
    fi
    for graph in base_lm_0 diffusion; do
        "${device[@]}" push "$scratch/$graph" "$remote/" || return $?
        "${device[@]}" push "$out/$variant/$graph.tflite" "$remote/model.graph" || return $?
        "${device[@]}" shell "cd $remote && chmod 755 check.run && LD_LIBRARY_PATH=$remote/libs timeout 900 ./check.run $backend $remote/libs model.graph $graph $graph output.f32" || return $?
        "${device[@]}" pull "$remote/output.f32" "$scratch/$graph.f32" || return $?
        "${device[@]}" shell "rm $remote/model.graph $remote/output.f32" || return $?
    done
}
rc=0
run_device </dev/null >"$logs/run.txt" 2>&1 || rc=$?
echo "rc=$rc" > "$logs/rc.txt"
"${py[@]}" "$here/phone.py" score "$out" "$scratch" "$variant" "$backend" "rc=$rc"

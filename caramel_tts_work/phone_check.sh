#!/usr/bin/env bash
# phone_check.sh SERIAL OUT_DIR [cpu|gpu] [fp16|float32]
set -euo pipefail
backend=${3-gpu}
variant=${4-fp16}
if [[ $# -lt 2 || $# -gt 4 || -z $1 || ( $backend != cpu && $backend != gpu ) ||
      ( $variant != fp16 && $variant != float32 && $variant != f32 ) ]]; then
    echo "Usage: $0 SERIAL OUT_DIR [cpu|gpu] [fp16|float32]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd -- "$2" && pwd) || exit 2
check=$out/check
rm -f "$check/phone_${variant}_$backend.json"
runner=${CARAMEL_RUNNER-}
libs=${CARAMEL_RUNNER_LIBS-}
required=("$out/convert_report.json" "$check/flow.input.npz" "$check/flow.reference.npy"
          "$runner" "$libs/libLiteRt.so")
if [[ $backend == gpu ]]; then required+=("$libs/libLiteRtClGlAccelerator.so"); fi
for f in "${required[@]}"; do
    [[ -f $f ]] || { echo "Missing file: ${f:-set CARAMEL_RUNNER and CARAMEL_RUNNER_LIBS}" >&2; exit 2; }
done
PATH="$PATH:$HOME/.local/bin"
py=(python3)
if command -v uv >/dev/null; then py=(uv run --project "$here/.." --frozen python); fi
scratch=$(mktemp -d)
logs=$check/phone-logs/${variant}_$backend
mkdir -p "$logs" "$scratch/fx"
trap 'rm -rf "$scratch"' EXIT
model=$("${py[@]}" "$here/phone.py" prepare "$out" "$scratch" "$variant") || exit 2
command -v adb >/dev/null || { echo "adb is required" >&2; exit 2; }
device=(adb -s "$1")
remote=${CARAMEL_REMOTE_DIR:-/data/local/tmp/caramel-$$}
cleanup() {
    "${device[@]}" shell "rm -rf $remote" </dev/null >/dev/null 2>&1 ||
        echo "Warning: could not remove $remote from the phone" >&2
    rm -rf "$scratch"
}
trap cleanup EXIT
run_device() {
    "${device[@]}" shell "rm -rf $remote && mkdir -p $remote/libs" &&
    "${device[@]}" push "$runner" "$remote/dit.run" &&
    "${device[@]}" push "$libs/libLiteRt.so" "$remote/libs/" &&
    { [[ $backend == cpu ]] || "${device[@]}" push "$libs/libLiteRtClGlAccelerator.so" "$remote/libs/"; } &&
    "${device[@]}" push "$scratch/fx" "$remote/" &&
    "${device[@]}" push "$model" "$remote/flow.graph" &&
    "${device[@]}" shell "cd $remote && chmod 755 dit.run && LD_LIBRARY_PATH=$remote/libs timeout 900 ./dit.run $backend $remote/libs flow.graph fx output.f32 serving_default .raw" &&
    "${device[@]}" pull "$remote/output.f32" "$scratch/output.f32"
}
rc=0
run_device </dev/null >"$logs/run.txt" 2>&1 || rc=$?
echo "rc=$rc" > "$logs/rc.txt"
"${py[@]}" "$here/phone.py" score "$out" "$scratch" "$variant" "$backend" "rc=$rc"

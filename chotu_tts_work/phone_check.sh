#!/usr/bin/env bash
set -euo pipefail
backend=${3-cpu}
variant=${4-float32}
if [[ $# -lt 2 || $# -gt 4 || -z $1 || $backend != cpu ||
      ( $variant != int8 && $variant != float32 && $variant != f32 ) ]]; then
    echo "Usage: $0 SERIAL OUT_DIR [cpu] [float32|int8] (GPU is unsupported)" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd -- "$2" && pwd) || exit 2
check=$out/check
rm -f "$check/phone_${variant}_$backend.json"
runner=${CHOTU_RUNNER-}
libs=${CHOTU_RUNNER_LIBS-}
for f in "$out/convert_report.json" "$out/stream.tflite" "$check"/{short,long}.{input.npz,reference.npy} \
         "$runner" "$libs/libLiteRt.so"; do
    [[ -f $f ]] || { echo "Missing file: ${f:-set CHOTU_RUNNER and CHOTU_RUNNER_LIBS}" >&2; exit 2; }
done
py=(python3)
if command -v uv >/dev/null; then py=(uv run --project "$here/.." --frozen python); fi
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
logs=$check/phone-logs/${variant}_$backend
mkdir -p "$logs" "$scratch/fx"
"${py[@]}" "$here/phone.py" prepare "$out" "$scratch" "$variant" || exit 2
command -v adb >/dev/null || { echo "adb is required" >&2; exit 2; }
device=(adb -s "$1")
remote=${CHOTU_REMOTE_DIR:-/data/local/tmp/chotu-$$}
[[ $remote =~ ^/data/local/tmp/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ ]] || {
    echo "CHOTU_REMOTE_DIR must be a new folder directly under /data/local/tmp" >&2; exit 2; }
cleanup() {
    "${device[@]}" shell "rm -rf $remote" </dev/null >/dev/null 2>&1 ||
        echo "Warning: could not remove $remote" >&2
    rm -rf "$scratch"
}
# Never clear a pre-existing directory.
"${device[@]}" shell "mkdir $remote" </dev/null >"$logs/setup.txt" 2>&1 && {
    trap cleanup EXIT
    created=1
}
run_device() {
    [[ ${created-} == 1 ]] &&
    "${device[@]}" push "$runner" "$remote/stream.run" &&
    "${device[@]}" push "$libs/libLiteRt.so" "$remote/" &&
    "${device[@]}" push "$scratch/fx" "$remote/" &&
    "${device[@]}" push "$out/stream.tflite" "$remote/model.graph" &&
    "${device[@]}" shell "cd $remote && chmod 755 stream.run && export LD_LIBRARY_PATH=$remote && timeout 900 ./stream.run model.graph fx/short && timeout 900 ./stream.run model.graph fx/long" &&
    "${device[@]}" pull "$remote/fx/." "$scratch/fx/"
}
rc=0
run_device </dev/null >"$logs/run.txt" 2>&1 || rc=$?
echo "rc=$rc" > "$logs/rc.txt"
"${py[@]}" "$here/phone.py" score "$out" "$scratch" "$variant" "$backend" "rc=$rc"

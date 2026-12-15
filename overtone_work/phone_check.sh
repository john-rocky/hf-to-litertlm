#!/usr/bin/env bash
# Usage: phone_check.sh SERIAL OUT_DIR [cpu] [f32]
# OVERTONE_RUNNER is the Android build of mrt3_work/phone/once.cc (ftfl_once).
# OVERTONE_RUNNER_LIBS contains its libLiteRt.so. Each step is a fixed forward.
set -euo pipefail
backend=${3-cpu}
variant=${4-f32}
if [[ $# -lt 2 || $# -gt 4 || -z $1 || $backend != cpu || $variant != f32 ]]; then
    echo "Usage: $0 SERIAL OUT_DIR [cpu] [f32]" >&2
    exit 2
fi
serial=$1
out=$2
check=$out/check
model=$out/overtone-small-f32.tflite
runner=${OVERTONE_RUNNER-}
lib=${OVERTONE_RUNNER_LIBS-}/libLiteRt.so
for f in "$model" "$runner" "$lib" "$check"/fixtures/step{0,1}/{0,1,2,linux}.f32; do
    if [[ ! -f $f ]]; then echo "Missing file: ${f:-OVERTONE_RUNNER unset}" >&2; exit 2; fi
done

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
if command -v uv >/dev/null; then
    py=(uv run --project "$root" --frozen python)
else
    py=(python3)
fi
scratch=$(mktemp -d)
remote=/data/local/tmp/overtone-$$-$RANDOM
logs=$check/phone-logs/${variant}_$backend
mkdir -p "$logs"
cleanup() {
    adb -s "$serial" shell "rm -rf $remote" </dev/null >/dev/null 2>&1 || true
    rm -rf "$scratch"
}
trap 'rm -rf "$scratch"' EXIT
adb -s "$serial" shell "mkdir $remote" </dev/null
trap cleanup EXIT
adb -s "$serial" shell "mkdir $remote/in $remote/out" </dev/null
adb -s "$serial" push "$runner" "$remote/runner" </dev/null >/dev/null
adb -s "$serial" shell "chmod 755 $remote/runner" </dev/null
adb -s "$serial" push "$lib" "$remote/libLiteRt.so" </dev/null >/dev/null
adb -s "$serial" push "$model" "$remote/small.tflite" </dev/null >/dev/null
rc=0
for step in step0 step1; do
    for i in 0 1 2; do
        adb -s "$serial" push "$check/fixtures/$step/$i.f32" "$remote/in/$i.f32" </dev/null >/dev/null
    done
    if ! adb -s "$serial" shell "cd $remote && rm -f out/0.f32 && LD_LIBRARY_PATH=$remote timeout 900 \
        ./runner $remote $remote/small.tflite $remote/in $remote/out" </dev/null > "$logs/$step.txt" 2>&1; then
        rc=1
    fi
    adb -s "$serial" pull "$remote/out/0.f32" "$scratch/$step.f32" </dev/null >/dev/null || rc=1
done
"${py[@]}" "$root/overtone_work/phone.py" "$check" "$scratch" "$rc"

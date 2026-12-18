#!/usr/bin/env bash
set -euo pipefail
backend=${3-gpu}
variant=${4-f32}
if [[ $# -lt 2 || $# -gt 4 || -z $1 || ( $backend != cpu && $backend != gpu ) ||
      ( $variant != f32 && $variant != int8 ) ]]; then
    echo "Usage: $0 SERIAL OUT_DIR [gpu|cpu] [f32|int8]" >&2
    exit 2
fi
here=$(cd -- "$(dirname "$0")" && pwd)
out=$(cd -- "$2" && pwd)
logs=$out/check/phone-logs/${variant}_$backend
rm -f "$out/check/phone_${variant}_$backend.json"
mkdir -p "$logs"
runner=${WARAQA_RUNNER:?set WARAQA_RUNNER}
libs=${WARAQA_RUNNER_LIBS:?set WARAQA_RUNNER_LIBS}
remote=${WARAQA_REMOTE_DIR:-/data/local/tmp/waraqa-$$}
[[ $remote =~ ^(/[a-zA-Z0-9._-]+)+$ && $remote != */.. && $remote != */. && $remote != */../* ]] || exit 2
model=$out/reader-$variant.tflite
libraries=(libLiteRt.so)
if [[ $backend == gpu ]]; then libraries+=(libLiteRtClGlAccelerator.so); fi
files=("$runner" "$model")
for lib in "${libraries[@]}"; do files+=("$libs/$lib"); done
for file in "${files[@]}"; do
    [[ -f $file ]] || { echo "Missing $file" >&2; exit 2; }
done
command -v adb >/dev/null
serial=$1
device() { adb -s "$serial" "$@" </dev/null; }
scratch=$(mktemp -d)
created=0
remove_remote() {
    if ((created)); then
        created=0
        device shell "rm -rf '$remote'"
    fi
}
trap 'remove_remote || echo "Remote cleanup failed" >&2; rm -rf "$scratch"' EXIT
py=(python3)
if command -v uv >/dev/null; then py=(uv run --frozen --project "$here/.." python); fi
"${py[@]}" "$here/phone.py" prepare "$out" "$scratch" "$variant" >"$scratch/lines"
run_device() {
    device shell "mkdir '$remote'" || return
    created=1
    device shell "mkdir '$remote/libs'" || return
    device push "$runner" "$remote/dit" || return
    device push "$model" "$remote/m.tflite" || return
    for lib in "${libraries[@]}"; do
        device push "$libs/$lib" "$remote/libs/$lib" || return
    done
    device shell "chmod 755 '$remote/dit'" || return
    while read -r stem key; do
        for name in image width; do
            device push "$scratch/$name.$stem.raw" "$remote/$name.$stem.raw" || return
        done
        device shell "cd '$remote' && LD_LIBRARY_PATH=$remote/libs timeout 900 ./dit $backend $remote/libs m.tflite . $stem.f32 $key .$stem.raw" || return
        device pull "$remote/$stem.f32" "$scratch/$stem.f32" || return
    done <"$scratch/lines"
}
rc=0
run_device >"$logs/run.txt" 2>&1 || rc=$?
cleanup=0
remove_remote >>"$logs/run.txt" 2>&1 || cleanup=$?
if ((cleanup)); then echo "Remote cleanup failed" >&2; fi
echo "rc=$rc cleanup=$cleanup" >>"$logs/run.txt"
"${py[@]}" "$here/phone.py" score "$out" "$scratch" "$variant" "$backend" "rc=$rc" "rc=$cleanup"

#!/usr/bin/env bash
# Replay five calls of three signatures with the unmodified Irodori runner.
set -euo pipefail
backend=${3-gpu}
variant=${4-mixed}
if [[ $# -lt 2 || $# -gt 4 || -z $1 || ( $backend != cpu && $backend != gpu ) ||
      ( $variant != mixed && $variant != float32 ) ]]; then
    echo "Usage: $0 SERIAL OUT_DIR [gpu|cpu] [mixed|float32]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd -- "$2" && pwd) || exit 2
check=$out/check
logs=$check/phone-logs/${variant}_$backend
rm -f "$check/phone_${variant}_$backend.json"
mkdir -p "$logs"
runner=${OPENOCR_RUNNER-}
libs=${OPENOCR_RUNNER_LIBS-}
required=("$runner" "$libs/libLiteRt.so")
if [[ $backend == gpu ]]; then required+=("$libs/libLiteRtClGlAccelerator.so"); fi
for f in "${required[@]}"; do
    [[ -f $f ]] || { echo "Missing file: ${f:-set OPENOCR_RUNNER and OPENOCR_RUNNER_LIBS}" >&2; exit 2; }
done
remote=${OPENOCR_REMOTE_DIR:-/data/local/tmp/openocr-$$}
[[ $remote =~ ^/[a-zA-Z0-9._/-]+$ && $remote != *..* && $remote != */. && $remote != */ ]] || exit 2
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
py=(uv run --project "$here" --frozen python "$here/phone.py")
"${py[@]}" prepare "$out" "$scratch" "$variant" || exit 2
command -v adb >/dev/null || { echo "adb is required" >&2; exit 2; }
serial=$1
device() { adb -s "$serial" "$@" </dev/null; }
created=0
remove_remote() {
    if ((created)); then
        created=0
        device shell "rm -rf $remote"
    fi
}
trap 'remove_remote || echo "Remote cleanup failed" >&2; rm -rf "$scratch"' EXIT
run_device() {
    # Never remove a pre-existing directory supplied by the caller.
    device shell "mkdir $remote" || return
    created=1
    device shell "mkdir $remote/libs $remote/fx" || return
    device push "$runner" "$remote/dit" || return
    for lib in "${required[@]:1}"; do
        device push "$lib" "$remote/libs/$(basename "$lib")" || return
    done
    for file in det.tflite rec.tflite; do
        device push "$out/$file" "$remote/$file" || return
    done
    for file in "$scratch"/fx/*.raw; do
        device push "$file" "$remote/fx/$(basename "$file")" || return
    done
    device shell "chmod 755 $remote/dit" || return
    while read -r stem file signature; do
        device shell "cd $remote && LD_LIBRARY_PATH=$remote/libs timeout 900 ./dit $backend $remote/libs $file fx $stem.f32 $signature .$stem.raw" || return
        device pull "$remote/$stem.f32" "$scratch/$stem.f32" || return
    done < "$scratch/runs"
}
rc=0
run_device >"$logs/run.txt" 2>&1 || rc=$?
cleanup=0
remove_remote >>"$logs/run.txt" 2>&1 || cleanup=$?
if ((cleanup)); then echo "Remote cleanup failed" >&2; fi
echo "rc=$rc cleanup=$cleanup" >>"$logs/run.txt"
"${py[@]}" score "$out" "$scratch" "$variant" "$backend" "rc=$rc" "rc=$cleanup"

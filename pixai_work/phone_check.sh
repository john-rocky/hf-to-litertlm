#!/usr/bin/env bash
# Usage: phone_check.sh SERIAL OUT_DIR [cpu|gpu] [f32|int8]
# Runs one PixAI tagger graph on an Android phone with LiteRT CompiledModel and scores its tags
# against the source sigmoid vectors that the checked build wrote to OUT_DIR/check/.
# Defaults: gpu, f32. Writes OUT_DIR/check/phone_<variant>_<backend>.json with "passed".
#
# The phone runner is not part of this repository. Set PIXAI_RUNNER to a host path of an Android
# binary that accepts
#   --runtime litert --accel cpu|gpu --libdir DIR --fixtures DIR --count N --inputs pixels
#   --warmup W --rounds R --out DIR --model FILE --cpu-threads T
# reads DIR/<id3>_pixels.f32 (raw float32, NHWC [1,1008,1008,3]) and writes OUT/model0/<id3>.f32
# (raw float32 logits [1,30877]). Set PIXAI_RUNNER_LIBS to a host folder holding libLiteRt.so and,
# for the GPU, libLiteRtClGlAccelerator.so. adb and python3 (or uv) must be on PATH.
set -euo pipefail
backend=${3-gpu}
variant=${4-f32}
if [[ $# -lt 2 || $# -gt 4 || -z $1 || ( $backend != cpu && $backend != gpu ) ||
      ( $variant != f32 && $variant != int8 ) ]]; then
    echo "Usage: $0 SERIAL OUT_DIR [cpu|gpu] [f32|int8] (needs PIXAI_RUNNER and PIXAI_RUNNER_LIBS)" >&2
    exit 2
fi
serial=$1
out=$(cd -- "$2" && pwd)
check=$out/check
model=$out/tagger-$variant.tflite
runner=${PIXAI_RUNNER-}
libs=${PIXAI_RUNNER_LIBS-}
remote=${PIXAI_REMOTE_DIR:-/data/local/tmp/autoloop/pixai}
names=(cat cup night sailboat)
for f in "$model" "$out/config.json" "$runner" "$libs/libLiteRt.so"; do
    if [[ -z $f || ! -f $f ]]; then echo "Missing file: ${f:-PIXAI_RUNNER or PIXAI_RUNNER_LIBS unset}" >&2; exit 2; fi
done
for n in "${names[@]}"; do
    for f in "$check/$n.input.npz" "$check/$n.sigmoid.npy"; do
        [[ -f $f ]] || { echo "Missing source reference: $f (run the checked conversion first)" >&2; exit 2; }
    done
done
PATH="$PATH:$HOME/.local/bin"
if command -v uv >/dev/null; then
    py=(uv run --project "$(cd -- "$(dirname -- "$0")/.." && pwd)" --frozen python)
else
    py=(python3)
fi

scratch=$(mktemp -d)
logs=$check/phone-logs/${variant}_$backend
mkdir -p "$logs"
cleanup() { adb -s "$serial" shell "rm -rf $remote" </dev/null >/dev/null 2>&1 || true; rm -rf "$scratch"; }
trap cleanup EXIT

"${py[@]}" - "$check" "$scratch" "${names[@]}" <<'PY'
import sys, numpy as np
check, scratch, names = sys.argv[1], sys.argv[2], sys.argv[3:]
for i, n in enumerate(names):
    a = np.load(f"{check}/{n}.input.npz")["pixels"].astype(np.float32)
    assert a.shape == (1, 1008, 1008, 3), a.shape
    a.tofile(f"{scratch}/{i:03d}_pixels.f32")
PY

adb -s "$serial" shell "rm -rf $remote && mkdir -p $remote/fx $remote/libs" </dev/null
adb -s "$serial" push "$runner" "$remote/runner" </dev/null >/dev/null
adb -s "$serial" shell "chmod 755 $remote/runner" </dev/null
for f in libLiteRt.so libLiteRtClGlAccelerator.so; do
    [[ -f $libs/$f ]] && adb -s "$serial" push "$libs/$f" "$remote/libs/$f" </dev/null >/dev/null
done
for ((i = 0; i < ${#names[@]}; i++)); do
    id=$(printf %03d "$i")
    adb -s "$serial" push "$scratch/${id}_pixels.f32" "$remote/fx/${id}_pixels.f32" </dev/null >/dev/null
done
adb -s "$serial" push "$model" "$remote/m.tflite" </dev/null >/dev/null
set +e
adb -s "$serial" shell "cd $remote && LD_LIBRARY_PATH=$remote/libs timeout 900 ./runner --runtime litert \
    --accel $backend --libdir $remote/libs --fixtures $remote/fx --count ${#names[@]} --inputs pixels \
    --warmup 1 --rounds 3 --out $remote/out --model $remote/m.tflite --cpu-threads 4 > $remote/run.txt 2>&1; \
    echo rc=\$?" </dev/null | tr -d '\r' > "$logs/rc.txt"
set -e
adb -s "$serial" pull "$remote/run.txt" "$logs/run.txt" </dev/null >/dev/null || true
mkdir -p "$scratch/out"
adb -s "$serial" pull "$remote/out/model0" "$scratch/out/" </dev/null >/dev/null || true

"${py[@]}" - "$out" "$scratch/out" "$check/phone_${variant}_$backend.json" "$backend" "$variant" "$(cat "$logs/rc.txt")" "${names[@]}" <<'PY'
import json, sys, numpy as np
from pathlib import Path
out, dumps, report, backend, variant, rc = sys.argv[1:7]
names = sys.argv[7:]
cfg = json.loads(Path(out, "config.json").read_text())
thr = cfg["category_best_threshold"]
cuts, start = [], 0
for cat, n in cfg["tags_split"]:
    cuts.append((cat, start, start + n)); start += n
def tags(p):
    return {j for cat, a, b in cuts for j in range(a, b) if p[j] > thr[cat]}
rows, ok = {}, rc.strip() == "rc=0"
for i, n in enumerate(names):
    f = next(Path(dumps).rglob(f"{i:03d}.f32"), None)
    if f is None:
        rows[n] = {"passed": False, "error": "no output"}; ok = False; continue
    logits = np.fromfile(f, dtype=np.float32)
    src = np.load(Path(out, "check", f"{n}.sigmoid.npy")).reshape(-1).astype(np.float64)
    if logits.size != src.size or not np.isfinite(logits).all():
        rows[n] = {"passed": False, "error": "wrong size or non-finite logits"}; ok = False; continue
    p = 1 / (1 + np.exp(-logits.astype(np.float64)))
    top = len(set(np.argsort(-p)[:20]) & set(np.argsort(-src)[:20]))
    a, b = tags(p), tags(src)
    jac = len(a & b) / len(a | b) if a | b else 1.0
    passed = top >= 18 and jac >= 0.9
    ok &= passed
    rows[n] = {"top20": top, "intersection": len(a & b), "union": len(a | b), "jaccard": round(jac, 4),
               "max_abs_sigmoid": float(np.max(np.abs(p - src))), "passed": passed}
Path(report).write_text(json.dumps({"backend": backend, "variant": variant, "runner": rc.strip(),
                                    "rule": "top-20 overlap >= 18 and tag Jaccard >= 0.9 per image",
                                    "images": rows, "passed": bool(ok)}, indent=1) + "\n")
print(json.dumps({"passed": bool(ok), **{k: v.get("jaccard") for k, v in rows.items()}}))
sys.exit(0 if ok else 1)
PY

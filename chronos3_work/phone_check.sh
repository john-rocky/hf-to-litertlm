#!/usr/bin/env bash
# Usage: phone_check.sh SERIAL|--host OUT_DIR [cpu|gpu] [f32|int8] (default cpu f32)
# FORECAST_RUNNER is a host path to an Android LiteRT CompiledModel binary accepting
#   --runtime litert --accel cpu|gpu --libdir DIR --fixtures DIR --count N
#   --inputs name1,name2,... --warmup W --rounds R --out DIR --model FILE --cpu-threads T
# It reads <id3>_<name>.f32 in graph input order and writes out/model0/<id3>.f32,
# one raw float32 quantile_head per signed call. FORECAST_RUNNER_LIBS holds libLiteRt.so
# and, for GPU, libLiteRtClGlAccelerator.so. --host uses the CPU interpreter.
set -eu
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -gt 0 && $1 != --host && $1 != --help && $1 != -h ]]; then
    set -- --serial "$@"
fi
if command -v uv >/dev/null; then
    exec uv run --project "$root" --frozen python -m chronos3_work.phone_check "$@"
fi
exec python3 -m chronos3_work.phone_check "$@"

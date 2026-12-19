#!/usr/bin/env bash
set -eu
if [[ $# != 4 || ! -d $2 || ! $3 =~ ^(cpu|gpu)$ || ! $4 =~ ^(f32|fp16|int8)$ ]]; then
    echo "Usage: $0 SERIAL OUT_DIR cpu|gpu fp16|f32|int8" >&2
    exit 2
fi
report="$2/check/phone_${4}_${3}.json"
command -p rm -f -- "$report" || exit 2
[[ -n $1 ]] || exit 2
here=$(cd "$(command -p dirname "$0")" && pwd) || exit 2
if command -v uv >/dev/null; then
    py=(uv run --project "$here/.." --frozen python)
elif command -v python3 >/dev/null; then
    py=(python3)
else
    echo "Missing uv or python3" >&2
    exit 2
fi
# A failed check writes a verdict. A launcher or import failure does not.
rc=0
"${py[@]}" -B "$here/phone.py" "$@" || rc=$?
[[ -f $report ]] || exit 2
exit "$rc"

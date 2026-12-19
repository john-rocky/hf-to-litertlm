#!/usr/bin/env bash
# SERIAL OUT_DIR BACKEND VARIANT
set -eu
if [[ ! -d "${2:-}" || ! ${3:-} =~ ^(cpu|gpu)$ || ! ${4:-} =~ ^(fp16|f32|int8)$ ]]; then
    echo "Usage: $0 SERIAL OUT_DIR cpu|gpu fp16|f32|int8" >&2
    exit 2
fi
command -p rm -f -- "$2/check/phone_${4}_${3}.json" || exit 2
if [[ $# != 4 || -z "$1" ]] || ! command -v uv >/dev/null; then
    echo "Need a serial and uv to run the phone check" >&2
    exit 2
fi
here=$(command -p dirname -- "$0") || exit 2
exec uv run --frozen --project "$here/.." python "$here/phone.py" "$@"

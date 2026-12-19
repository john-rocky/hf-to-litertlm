#!/usr/bin/env bash
# SERIAL OUT_DIR BACKEND VARIANT
set -eu
if [[ $# != 4 || -z $1 || ! -d $2 || ! $3 =~ ^(cpu|gpu)$ || ! $4 =~ ^(fp16|int8)$ ]]; then
    echo "FAIL usage: $0 SERIAL OUT_DIR cpu|gpu fp16|int8" >&2
    exit 2
fi
target="$2/check/phone_${4}_${3}.json"
rm -f -- "$target" || { echo "FAIL input: cannot remove $target" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
py=(python3)
if command -v uv >/dev/null; then
    py=(uv run --project "$here/.." --frozen python)
fi
rc=0
output=$("${py[@]}" "$here/phone.py" "$@" 2>&1) || rc=$?
if [[ ! -f $target ]]; then
    [[ $output == "FAIL "* ]] || output="FAIL input: phone check did not start ($rc) $output"
    echo "$output" >&2
    exit 2
fi
echo "$output"
exit "$rc"

#!/usr/bin/env bash
set -eu
if [[ $# != 4 || ! -d $2 || ! $3 =~ ^(cpu|gpu)$ || ! $4 =~ ^(fp32|fp16)$ ]]; then
    echo "Usage: $0 SERIAL OUT_DIR cpu|gpu fp32|fp16" >&2
    exit 2
fi
report="$2/check/phone_${4}_${3}.json"
command -p rm -f -- "$report" || exit 2
[[ -n $1 ]] || exit 2
root=$(cd "$(command -p dirname "$0")/.." && pwd) || exit 2
py="${PYTHON:-$root/.venv/bin/python}"
if [[ ! -x $py && -z ${PYTHON:-} ]]; then py=python3; fi
rc=0
"$py" -B "$root/tinyasr_work/phone.py" "$@" || rc=$?
[[ -f $report ]] || exit 2
exit "$rc"

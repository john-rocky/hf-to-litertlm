#!/usr/bin/env bash
# Usage: phone_check.sh [--dry-run] SERIAL BUNDLE BACKEND [VISION_BACKEND]
# The checked build writes check/source.json beside the bundle. The phone
# report goes in that check directory. Android platform-tools is needed only
# for a live run. The parent of DOCLING_REMOTE_DIR must already exist.
set -euo pipefail
dry_run=false
if [[ ${1:-} == --dry-run ]]; then dry_run=true; shift; fi
backend=${3-}
vision_backend=${4-cpu}
if [[ $# -lt 3 || $# -gt 4 || -z $1 || ( $backend != cpu && $backend != gpu ) ||
      ( $vision_backend != cpu && $vision_backend != gpu ) ]]; then
    echo "Usage: $0 [--dry-run] SERIAL BUNDLE cpu|gpu [cpu|gpu] (vision defaults to cpu;" \
         "litert_lm_advanced_main must already be on the device in ${LITERT_LM_BIN_DIR:-/data/local/tmp/llmbench})" >&2
    exit 2
fi

serial=$1
bundle_dir=$(cd -- "$(dirname -- "$2")" && pwd)
bundle=$bundle_dir/$(basename -- "$2")
check=$bundle_dir/check
work=$(cd -- "$(dirname -- "$0")" && pwd)
fixtures=$work/fixtures
reference=$check/source.json
if [[ ! -f $reference || ! -r $reference ]]; then
    echo "Missing or unreadable bundle reference: $reference" >&2
    exit 2
fi
if ! "$dry_run" && [[ ! -f $bundle ]]; then
    echo "Missing bundle: $bundle" >&2
    exit 2
fi
remote=${DOCLING_REMOTE_DIR:-/data/local/tmp/autoloop/docling}
bin=${LITERT_LM_BIN_DIR:-/data/local/tmp/llmbench}
logs=$check/phone-logs/${backend}_vision-${vision_backend}

PATH="$PATH:$HOME/.local/bin"
if command -v uv >/dev/null; then
    scorer=(uv run --project "$work/.." --frozen python)
elif command -v python3 >/dev/null; then
    scorer=(python3)
else
    echo "The Docling phone check needs python3 or uv on PATH or in ~/.local/bin." >&2
    exit 2
fi
python=("${scorer[@]}")
if command -v python3 >/dev/null; then python=(python3); fi
# adb shell receives a command string. Quote the configurable paths for sh.
remote_q=$("${python[@]}" -c 'import shlex, sys; print(shlex.quote(sys.argv[1]))' "$remote")
bin_q=$("${python[@]}" -c 'import shlex, sys; print(shlex.quote(sys.argv[1]))' "$bin")

device() {
    if "$dry_run"; then
        "${python[@]}" -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' adb -s "$serial" "$@"
    else
        adb -s "$serial" "$@"
    fi
}

scratch=$(mktemp -d)
owned=false
cleanup() {
    local rc=$?
    trap - EXIT
    if "$owned"; then device shell "rm -rf -- $remote_q" || rc=1; fi
    rm -rf -- "$scratch"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

images=(paragraph table list formula)
# Read the same image/prompt manifest as the CPU route. Quote each complete
# argument for the Android shell (adb shell joins its arguments as text).
"${python[@]}" - "$fixtures" "$reference" "$remote" "${images[@]}" >"$scratch/inputs" <<'PY'
import hashlib, json, shlex, sys
from pathlib import Path
fixtures, source = map(Path, sys.argv[1:3])
prompts = json.loads((fixtures / "prompts.json").read_text())
cases = json.loads(source.read_text())["images"]
names = [f"{stem}.png" for stem in sys.argv[4:]]
if set(names) != prompts.keys():
    sys.exit("Expected the four fixed Docling images in the prompt manifest")
if prompts != {n: c["prompt"] for n, c in cases.items()}:
    sys.exit("Image/prompt manifest differs from the CPU reference")
for name in names:
    digest = hashlib.sha256((fixtures / name).read_bytes()).hexdigest()
    if digest != cases[name]["sha256"]:
        sys.exit(f"{name} differs from the CPU reference")
    # NUL separates arguments even when the prompt has embedded newlines.
    arg = f"--input_prompt=[image:{sys.argv[3]}/{name}]{prompts[name]}"
    sys.stdout.buffer.write(shlex.quote(arg).encode() + b"\0")
PY
inputs=()
while IFS= read -r -d '' arg; do inputs+=("$arg"); done <"$scratch/inputs"

# Exclusive mkdir keeps two invocations from deleting each other's files.
device shell "mkdir -- $remote_q"
owned=true
if ! "$dry_run"; then mkdir -p -- "$logs"; fi
device push "$bundle" "$remote/model.litertlm"
for stem in "${images[@]}"; do device push "$fixtures/$stem.png" "$remote/$stem.png"; done

for i in "${!images[@]}"; do
    stem=${images[i]}
    # The CLI colors each streamed text piece when stdout is a TTY. Keep
    # those boundaries on the host and pull the CLI's independent answer log.
    command="cd $remote_q && stty -opost && export LD_LIBRARY_PATH=$bin_q TMPDIR=$remote_q &&"
    command+=" $bin_q/litert_lm_advanced_main --model_path=$remote_q/model.litertlm"
    command+=" --backend=$backend --vision_backend=$vision_backend --sampler_top_k=1"
    command+=" --max_output_tokens=128 --num_cpu_threads=8 --disable_cache=true --async=true"
    command+=" --benchmark --min_log_severity=2 ${inputs[i]} 2>$remote_q/$stem.log"
    command+=" || { rc=\$?; cat $remote_q/$stem.log >&2; exit \$rc; }"
    if "$dry_run"; then
        printf '%s </dev/null >%q\n' "$(device shell -tt "$command")" "$logs/$stem.stream"
    else
        device shell -tt "$command" </dev/null >"$logs/$stem.stream" || {
            device pull "$remote/$stem.log" "$logs/$stem.log" || true
            cat "$logs/$stem.stream" >&2
            exit 1
        }
    fi
    device pull "$remote/$stem.log" "$logs/$stem.log"
done

if ! "$dry_run"; then
    (cd -- "$work/.." && "${scorer[@]}" -m docling_v2_work.phone_score "$bundle" "$backend" "$logs" "$reference" "$vision_backend")
fi

#!/usr/bin/env bash
# Run from the job directory that setup.sh prepared. Each marker checks the retained outputs on reuse.
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 ]] || exit 2
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_MODULES_CACHE="$PWD/cache/modules"
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
mkdir -p logs records tmp cache done out C
exec 9>logs/launch.lock
flock -n 9 || exit 3
w=repo/lfm3omni_work
code=$w/speed
py=build/.venv/bin/python
rt=runtime/.venv/bin
file=out/LFM3-Omni-2B_int8_C.litertlm
case "$1" in
    prepare|export|quant|pack|baseline|cpu|full) ;;
    *) exit 2 ;;
esac
log="logs/$1-$(date -u +%Y%m%dT%H%M%S)-$$.log"
echo "$log"
trap 'cat "$log"' EXIT

guard() {
    free -g
    df -h ~
    local mem space
    mem=$(LC_ALL=C free -g | awk '/Mem:/ {print $7}')
    space=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
    if (( mem < $1 + 2 || space < $2 )); then
        echo "STOP need $(($1 + 2)) GB of available memory and $2 GiB of disk"
        exit 44
    fi
}
step() {
    guard "$1" "$2"
    shift 2
    echo "Running $*"
    /usr/bin/time -v "$py" -u "$code/limited.py" "$@"
}
complete() {
    sha256sum "$@" >"done/$stage.tmp"
    mv "done/$stage.tmp" "done/$stage.sha256"
}
invalid() {
    local count
    count=$(grep -c 'Invalid decode' "$log" || true)
    echo "Invalid token lines $count"
    if ((count)); then echo "STOP invalid tokens"; exit 45; fi
}
answers() {
    local label=$1 model=$2
    step 20 3 "$rt/python" "$code/cpu.py" "$label" "$model" "$log"
    invalid
    step 20 3 "$rt/litert-lm" benchmark "$PWD/$model" --backend cpu --cache no --prefill-tokens 1024 \
        --decode-tokens 256 --cpu-thread-count 4 --skip-warmup --runs 1 --max-num-tokens 2048
    invalid
    grep -E '^(Prefill|Decode) speed:' "$log" | tail -2 >"records/$label-bench.txt"
    [[ $(wc -l <"records/$label-bench.txt") == 2 ]]
}
run() {
    local stage=$1
    guard 1 1
    if [[ -s done/$stage.sha256 ]]; then
        sha256sum --check "done/$stage.sha256"
        return
    fi
    case "$stage" in
        prepare)
            echo "$(sed -n 's/^SCALES_SHA=//p' "$w/convert_lfm3_omni.sh")  $w/smooth_scales.npz" | sha256sum -c -
            echo "76c0ec2c3e27832fb19f886d5eb0afe37f03c5c32c4a796a7ce08cef119d2763  src/model.safetensors" | sha256sum -c -
            step 5 1 "$py" "$code/container_io.py" PUB
            step 1 1 "$py" "$w/make_template.py" src/chat_template.jinja records/template.jinja
            cmp records/template.jinja records/PUB.jinja
            step 3 1 "$py" "$code/audit.py" PUB graph published.litertlm
            step 19 11 "$py" "$w/smooth_weights.py" "$w/smooth_scales.npz" src smooth/model.safetensors
            step 16 9 "$py" "$code/checkpoint.py" extract
            step 20 1 "$py" "$code/checkpoint.py" reference
            step 20 1 "$py" "$code/checkpoint.py" compare
            complete text/* smooth/model.safetensors records/{PUB.json,PUB-graph.json,PUB.jinja,PUB-0.pb,logits.json}
            ;;
        export)
            sha256sum --check done/prepare.sha256
            if [[ ! -f C/float.ok ]]; then
                step 29 23 "$py" "$code/export_decoder.py"
                touch C/float.ok
            fi
            step 3 1 "$py" "$code/audit.py" C float C/float/model.tflite
            complete C/float/{model.tflite,executor_metadata.pb} C/export.json records/C-float.json
            ;;
        quant)
            sha256sum --check done/export.sha256
            step 27 6 "$py" "$code/quant.py"
            step 3 1 "$py" "$code/audit.py" C quant C/model.tflite
            complete C/model.tflite C/recipe.json records/C-quant.json
            ;;
        pack)
            sha256sum --check done/quant.sha256
            sha256sum --check done/export.sha256
            step 14 7 "$py" "$code/container_io.py" C
            step 3 1 "$py" "$code/audit.py" C graph "$file"
            complete "$file" records/{C.json,C-graph.json}
            ;;
        baseline)
            echo "2bb3ecc360523afc420895f1d5fd1b490dbe93608add532bae9e004b880f6c56  published.litertlm" | sha256sum -c -
            answers PUB published.litertlm
            complete records/PUB-answers.json records/PUB-bench.txt
            ;;
        cpu)
            sha256sum --check done/pack.sha256
            run baseline
            answers C "$file"
            guard 1 1
            "$rt/python" "$code/cpu.py" compare | tee records/comparison.md
            guard 2 1
            "$py" "$code/report.py" | tee records/build.md
            complete records/{build.md,comparison.md,C-answers.json,C-bench.txt,PUB-answers.json,PUB-bench.txt}
            ;;
        full)
            for action in export quant pack cpu; do run "$action"; done
            ;;
    esac
}
run "$1" >"$log" 2>&1

#!/usr/bin/env bash
# Build the published form of one model. Set TINY=1 for random weights.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: build.sh granite|k2xs WORK" >&2
    exit 2
fi
model=$1
case "$model" in
    granite) form=w4b32; name=granite-4.2-30b_mixed_int4 ;;
    k2xs) form=w8; name=K2-Horizon-0.9B_int8 ;;
    *) echo "Choose granite or k2xs." >&2; exit 2 ;;
esac
tiny=${TINY:-0}
if [[ "$tiny" != 0 && "$tiny" != 1 ]]; then
    echo "Set TINY=1 for a trial or leave it unset." >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$here")
py="$root/.venv/bin/python"
decode="$root/tools/gpu_graph/decode_form.py"
if [[ ! -x "$py" ]]; then
    echo "Run 'uv sync --frozen --python 3.12' at the repository root." >&2
    exit 2
fi
if [[ ! -f "$decode" ]]; then
    echo "The repository must contain tools/gpu_graph/decode_form.py." >&2
    exit 2
fi

mkdir -p -- "$2"
work=$(cd -- "$2" && pwd -P)
exec 9<"$work"
flock -n 9 || { echo "This work folder is in use." >&2; exit 2; }
unset TINY_MODEL PYTHONOPTIMIZE
if [[ "$tiny" == 1 ]]; then
    export TINY_MODEL=1
fi
# quantizer_compat.py comes from the scripts folder of this repository
export PYTHONPATH="$here:$root/scripts" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export HF_HOME="$work/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false RESOURCE_CONSTANT_NUMEL_THRESHOLD=100000000
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export TMPDIR="$work/tmp"
if [[ -n ${PUBLISHED_FILE:-} && "$tiny" == 0 ]]; then
    PUBLISHED_FILE=$(realpath -e -- "$PUBLISHED_FILE")
    export PUBLISHED_FILE
fi

read -r layers revision < <("$py" -c 'from common import MODELS; import sys; m = MODELS[sys.argv[1]]; print(m["layers"], m["rev"])' "$model")
key="$model $form $tiny $revision"
if [[ -f "$work/.build" ]]; then
    if [[ $(cat "$work/.build") != "$key" ]]; then
        echo "Use a separate work folder for a different build." >&2
        exit 2
    fi
elif [[ -n $(find "$work" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "Choose an empty work folder." >&2
    exit 2
else
    printf '%s\n' "$key" > "$work/.build"
fi
mkdir -p "$work/.ok" "$work/shards" "$TMPDIR"

cd "$here"
"$py" -c 'from quantizer_compat import AlgorithmName, Quantizer, recipe, uniform_quantize_tensor'
source_files="$work/src/files"
src="$source_files"
file="$work/$name.litertlm"
if [[ "$tiny" == 1 ]]; then
    src="$work/src/tiny"
    file="$work/tiny-$name.litertlm"
fi

step() {
    local label=$1
    shift
    if [[ -f "$work/.ok/$label" ]]; then
        return
    fi
    echo "Step $label"
    "$@"
    touch "$work/.ok/$label"
}

random_checkpoint() {
    rm -rf -- "$src"
    "$py" tiny.py "$model" "$source_files" "$src"
}

one_layer() {
    rm -rf -- "$work/bf16" "$work/one"
    "$py" f32copy.py "$model" "$src" "$work/bf16" --layers 2 --bf16 --shards "$work/shards"
    "$py" f32copy.py "$model" "$work/bf16" "$work/one" --layers 1
}

export_graph() {
    rm -rf -- "$work/float"
    "$py" export.py "$model" "$work/one" "$work/float" "$layers"
}

quantize_graph() {
    mkdir -p "$work/q"
    if [[ -f "$work/float/embedder.tflite" ]]; then
        "$py" quant.py "$work/float/embedder.tflite" "$work/q/$form-embedder.tflite" "$form"
        cp -- "$work/float/executor_metadata.pb" "$work/q/"
    fi
    "$py" quant.py "$work/float/model.tflite" "$work/q/$form-model.tflite" "$form"
}

pack_file() {
    # The packer puts the file in place only after the container is complete.
    if [[ -f "$file" ]]; then
        return
    fi
    if [[ ! -f "$work/layers/$form.codes" ]]; then
        rm -rf -- "$work/.pack-$(basename -- "$file")"
    fi
    "$py" quant_layers.py "$model" "$src" "$work/layers" "$form" --layers "$layers" --shards "$work/shards"
    "$py" pack.py "$model" "$src" "$work/q" "$form" "$file" --fill "$work/layers" --layers "$layers"
}

rewrite() {
    local script=$1 old="$work/$(basename -- "$1").before"
    shift
    # The kept graph appears after the rewrite has been checked and saved.
    if [[ ! -f "$old" ]]; then
        "$py" -B -I "$script" "$file" "$@" --keep "$old"
    fi
}

step fetch "$py" fetch.py "$model" "$source_files" meta
if [[ "$tiny" == 1 ]]; then
    step tiny random_checkpoint
fi
if [[ ! -f "$work/.ok/graph" ]]; then
    step one one_layer
    step graph export_graph
fi
rm -rf -- "$work/bf16" "$work/one"
step quantize quantize_graph
rm -rf -- "$work/float"
step pack pack_file
rm -rf -- "$work/q" "$work/layers" "$work/.pack-$(basename -- "$file")"
if [[ "$model" == granite ]]; then
    step decode rewrite "$decode"
    if [[ "$tiny" == 0 ]]; then
        step halves rewrite "$here/halves_form.py" --steps gate,down
    fi
else
    step tables rewrite "$here/table_form.py"
fi
rm -f -- "$work/"{decode_form,halves_form,table_form}.py.before
step audit "$py" audit.py "$model" "$src" "$work/shards" "$work" "$file"
"$py" verify.py "$model" "$file" "$tiny"

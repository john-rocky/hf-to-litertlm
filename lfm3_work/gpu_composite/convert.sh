#!/usr/bin/env bash
# PY=/path/to/python REF=/path/to/reference.litertlm bash convert.sh OUTDIR
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: PY=python REF=reference.litertlm bash $0 OUTDIR" >&2; exit 2; }
: "${PY:?set PY to the environment installed from freeze.txt}"
: "${REF:?set REF to the GPU composite file to compare}"
PY=$(command -v -- "$PY") || { echo "PY is not executable" >&2; exit 2; }
[[ $PY = /* ]] || PY="$PWD/$PY"
[[ -f $REF && -r $REF ]] || { echo "REF is not a readable file: $REF" >&2; exit 2; }
[[ $REF = /* ]] || REF="$PWD/$REF"

W=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$W/../.." && pwd)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset PYTHONPATH

"$PY" -B "$W/decoder.py" check
mkdir -p "$1/.done"
cd "$1"
exec 9>.done/lock
flock -n 9 || { echo "Another conversion is using $PWD" >&2; exit 1; }

SOURCE=LiquidAI/LFM3-1.7B-Base
SOURCE_REV=7bca5038823c0d0f14efe06439109354a10e014c
SOURCE_FILES=(LICENSE chat_template.jinja config.json generation_config.json tokenizer.json
  tokenizer_config.json special_tokens_map.json configuration_lfm3.py modeling_lfm3.py lfm3_conv.py model.safetensors)
PUB=litert-community/LFM3-1.7B-Base-LiteRT
PUB_REV=464d154c6d3b11649f78ac43cd7533b331ff6b9c
PUB_FILE=LFM3-1.7B-Base_mixed_int4_ekv2048.litertlm
NAME=${PUB_FILE%.litertlm}_gpu_composite_v0210.litertlm
src="hf_cache/models--${SOURCE//\//--}/snapshots/$SOURCE_REV"
pub="hf_cache/models--${PUB//\//--}/snapshots/$PUB_REV/$PUB_FILE"
export TMPDIR="$PWD/tmp" HF_MODULES_CACHE="$PWD/hf_modules" XDG_CACHE_HOME="$PWD/cache"
mkdir -p "$TMPDIR"

fetch() {
  local repo=$1 revision=$2 manifest=$3
  shift 3
  bash "$R/dory_work/fetch_pinned.sh" "$repo" "$revision" "$PWD/hf_cache" "$@" &&
    "$PY" -B "$R/dory_work/verify_pinned.py" "$repo" "$revision" "$PWD/hf_cache" "$manifest" "$@" ||
    { echo "Download or checksum verification failed for $repo at $revision; see the file above." >&2; exit 1; }
}

run_step() {
  local step=$1
  shift
  local receipt=".done/$step.sha256"
  if [[ -f $receipt ]]; then
    sha256sum -c --quiet "$receipt" ||
      { echo "Saved $step output is missing or has a wrong SHA-256; check $receipt." >&2; exit 1; }
    echo "skip $step (done)"
    return
  fi
  echo "### $step"
  case $step in
    fetch)
      fetch "$SOURCE" "$SOURCE_REV" fetch_source.json "${SOURCE_FILES[@]}"
      fetch "$PUB" "$PUB_REV" fetch_published.json "$PUB_FILE"
      printf '%s  %s\n' \
        61a3f541d65b03a2180d08964bf0d55e349463a2706032814d455ae046bc8b59 "$src/model.safetensors" \
        526a909cdbbce61beeac65f55a51ad3119cb35d371c6de060abe8abe79ee222c "$pub" | sha256sum -c
      XR_PY="$PY" bash "$R/tools/externalize/fetch_tools.sh" "$PWD/externalizer"
      ;;
    float) HF_HUB_OFFLINE=1 "$PY" -B "$W/decoder.py" float "$src" "$pub" ;;
    quant) "$PY" -B "$W/decoder.py" quant ;;
    pack) "$PY" -B "$W/decoder.py" pack "$pub" "$NAME" ;;
  esac
  sha256sum "$@" > "$receipt.part"
  mv "$receipt.part" "$receipt"
}

run_step fetch "${SOURCE_FILES[@]/#/$src/}" "$pub" \
  externalizer/litert/tools/externalize_tflite_flatbuffer.py externalizer/litert/python/schema_py_generated.py
run_step float float/model.tflite float/executor_metadata.pb
run_step quant model.tflite
run_step pack "$NAME"
echo "### sections"
sha256sum "$NAME" "$REF"
"$PY" -B "$R/nemotron_bolt_work/sections.py" "$PWD/$NAME" "$REF"

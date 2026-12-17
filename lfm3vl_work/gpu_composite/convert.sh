#!/usr/bin/env bash
# convert.sh OUTDIR [STEP...] - LFM3-VL-2B_int4_gpu_composite_v0210.litertlm of litert-community/LFM3-VL-2B-LiteRT:
# LFM3-VL-2B_int4.litertlm with its text decoder exported again with LiteRT's GPU composite ops, for the GPU of
# LiteRT-LM 0.21 nightly builds of 2026-12-03 or later. Everything but the decoder is copied from the published int4 file.
# Steps (a finished step leaves OUTDIR/.done/<step> and is skipped on a re-run; name steps to run only those):
#   fetch     the source checkpoint at its pinned revision and the published int4 file, checked against the Hub's record;
#             LiteRT's externalizer at a pinned commit (tools/externalize/fetch_tools.sh)
#   text      OUTDIR/src_lfm3: the language model of the checkpoint as a plain lfm3 checkpoint
#   float     the float32 export (litert-torch's own lfm3 extension, apply_gpu_composites)
#   quant     int4 in blocks of 32, the output projection int8 per channel, block scales under 2^-14 raised to 2^-14
#   pack      the decoder's weights moved out of the graph, then both put into a copy of the published file
#   sections  sha256 of every section; with REF set (the published GPU composite file), compared one by one
# PY (env, required): Python 3.12 with
#   pip install litert-torch==0.11.1 torch==2.14.1 transformers==5.20.2 litert-quantizer==0.12.0 litert-converter==0.6.0 \
#     ai-edge-litert==2.4.1 litert-lm-builder==0.20.1
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=$(cd "$W/../.." && pwd)
[ $# -ge 1 ] || { echo "usage: $0 OUTDIR [STEP...]"; exit 2; }
: "${PY:?set PY}"
mkdir -p "$1/.done"; OUT=$(cd "$1" && pwd); shift
STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(fetch text float quant pack sections)
REPO=LiquidAI/LFM3-VL-2B; REV=f83d2b0a2296aaa277f394990a9b8b949ddf9691
FILES=(LICENSE chat_template.jinja config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors)
PUB=litert-community/LFM3-VL-2B-LiteRT; PUB_REV=e0accfbbf7263a3f6c5c64699952e8a59bbd5bfd
NAME=LFM3-VL-2B_int4_gpu_composite_v0210.litertlm
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
snap() { echo "$OUT/hf_cache/models--${1//\//--}/snapshots/$2"; }
cd "$OUT"
for step in "${STEPS[@]}"; do
  [ -f ".done/$step" ] && { echo "skip $step (done)"; continue; }
  echo "### $step"
  case $step in
    fetch)
      bash "$R/dory_work/fetch_pinned.sh" "$REPO" "$REV" "$OUT/hf_cache" "${FILES[@]}"
      "$PY" "$R/dory_work/verify_pinned.py" "$REPO" "$REV" "$OUT/hf_cache" "$OUT/fetch_source.json" "${FILES[@]}"
      bash "$R/dory_work/fetch_pinned.sh" "$PUB" "$PUB_REV" "$OUT/hf_cache" LFM3-VL-2B_int4.litertlm
      "$PY" "$R/dory_work/verify_pinned.py" "$PUB" "$PUB_REV" "$OUT/hf_cache" "$OUT/fetch_published.json" LFM3-VL-2B_int4.litertlm
      XR_PY="$PY" bash "$R/tools/externalize/fetch_tools.sh" "$OUT/externalizer"
      ;;
    text|float|quant) HF_HUB_OFFLINE=1 "$PY" -B "$W/decoder.py" "$step" "$(snap "$REPO" "$REV")" ;;
    pack) "$PY" -B "$W/decoder.py" pack "$(snap "$PUB" "$PUB_REV")/LFM3-VL-2B_int4.litertlm" "$NAME" ;;
    sections) "$PY" -B "$R/nemotron_bolt_work/sections.py" "$OUT/$NAME" ${REF:+"$REF"} ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
  [ "$step" = sections ] || touch ".done/$step"
done

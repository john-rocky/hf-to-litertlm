# Shared fetch, shim, int4 and section steps for the pinned Bolt entry points.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); W=$R/nemotron_bolt_work
[ $# -ge 1 ] || { echo "usage: $0 OUTDIR [STEP...]"; exit 2; }
mkdir -p "$1"; OUT=$(cd "$1" && pwd); shift
: "${PY:?set PY}"
# litert-torch writes the LlmMetadata stop tokens in the iteration order of a set of strings
export PYTHONHASHSEED=0
FILES=(config.json generation_config.json model.safetensors.index.json model-00001-of-00001.safetensors
  model-frozen-shared-kv.safetensors tokenizer.json tokenizer_config.json chat_template.jinja processor_config.json)
prefill_lengths=128,512,1024
cache_length=2048
if [[ $REPO == google/cellgemma-e4b ]]; then
  FILES=(config.json generation_config.json model.safetensors.index.json model-0000{1,2,3}-of-00003.safetensors
    tokenizer.json tokenizer_config.json)
  prefill_lengths=$cell_prefill
  cache_length=$cell_cache
fi
SNAP=$OUT/hf_cache/models--${REPO//\//--}/snapshots/$REV
STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(fetch shim "${quant:-int4}" sections)
mkdir -p "$OUT/.done"
LOG=$OUT/recipe.log
run() { echo "### CMD: $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }
done_or() { [ -f "$OUT/.done/$1" ] && { echo "skip $1 (done)"; return 0; }; return 1; }
model_dir() { if [ -n "${MODEL_DIR:-}" ]; then (cd "$MODEL_DIR" && pwd); else echo "$SNAP"; fi; }

export_quantized() {  # export_quantized <file name> [extra export_hf flags...]
  local dest=$1; shift
  local work=$OUT/work_${dest%.litertlm}
  rm -rf "$work"; mkdir -p "$work"
  local recipe="$W/recipe_int4_b32_emb4cw.json"
  local source_dir exporter="$W/export_clamped_hf.py"
  source_dir=$(model_dir)
  if [[ $REPO == google/cellgemma-e4b ]]; then
    exporter="$W/export_cellgemma_hf.py"
    if [[ $quant == int8 ]]; then recipe="$R/recipes/lfm25_int8_linears_only.json"; fi
    if [[ -n $ring ]]; then set -- "$@" --sliding_window_ring_buffer_size="$ring"; fi
    set -- "$@" --sampler_temperature=0.7 --jinja_chat_template_override="$W/cellgemma_turn.jinja" --tokenizer_path_override="$source_dir/tokenizer.json"
  fi
  run env RESOURCE_CONSTANT_NUMEL_THRESHOLD=30000000 PYTHONPATH="$OUT/tfstub" "$PY" "$exporter" \
    --model="$source_dir" --output_dir="$work" --task=text_generation \
    --prefill_lengths="$prefill_lengths" --cache_length="$cache_length" \
    --externalize_embedder=True \
    --export_vision_encoder=False --export_audio_encoder=False \
    --bundle_litert_lm=True --use_rope_composite="${gpu_ops:-True}" --experimental_lightweight_conversion=True \
    --quantization_recipe="$recipe" "$@"
  mv "$work/model.litertlm" "$OUT/$dest"
  rm -rf "$work"
  ls -l "$OUT/$dest" | tee -a "$LOG"
}

for step in "${STEPS[@]}"; do
  done_or "$step" && continue
  case $step in
    fetch)
      if [ -n "${MODEL_DIR:-}" ]; then
        mkdir -p "$SNAP"
        for f in "${FILES[@]}"; do ln -sf "$(model_dir)/$f" "$SNAP/$f"; done
      else
        run bash "$R/dory_work/fetch_pinned.sh" "$REPO" "$REV" "$OUT/hf_cache" "${FILES[@]}"
      fi
      run "$PY" "$R/dory_work/verify_pinned.py" "$REPO" "$REV" "$OUT/hf_cache" "$OUT/fetch_manifest.json" "${FILES[@]}"
      ;;
    shim)
      mkdir -p "$OUT/tfstub/tensorflow/lite/python"
      : > "$OUT/tfstub/tensorflow/__init__.py"
      : > "$OUT/tfstub/tensorflow/lite/__init__.py"
      : > "$OUT/tfstub/tensorflow/lite/python/__init__.py"
      echo "from ai_edge_litert.schema_py_generated import *  # noqa: F401,F403" > "$OUT/tfstub/tensorflow/lite/python/schema_py_generated.py"
      ;;
    int4|int8)
      [[ $step == "${quant:-int4}" ]] || { echo "step and quantization must match" >&2; exit 2; }
      # --apply_gpu_composites=True also turns every GPU option that is not given on (litert-torch 0a81bf6f,
      # core/exportable_module_config.py); the ones this file does not use are passed False
      export_quantized "${NAME}_${step}.litertlm" --apply_gpu_composites="${gpu_ops:-True}" --use_qkv_norm_rope_composite=False \
        --use_sdpa_composite=False --fuse_gate_up=False --fuse_qkv=False --use_swiglu_composite=False \
        --use_short_conv_composite=False --use_bool_mask=False --enable_gpu_dynamic_cache=False
      ;;
    sections)
      run "$PY" "$W/sections.py" "$OUT/${NAME}_${quant:-int4}.litertlm"
      ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
  touch "$OUT/.done/$step"
done

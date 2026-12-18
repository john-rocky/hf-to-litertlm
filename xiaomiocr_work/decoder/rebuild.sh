#!/usr/bin/env bash
# Rebuild the external-weight GPU decoder and run the OCR cases on CPU.
set -euo pipefail
[[ $# == 1 && -n $1 ]] || { echo "Usage: $0 OUTDIR" >&2; exit 2; }
d=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$d/../.." && pwd -P)
mkdir -- "$1"
cd -- "$1"
out=$PWD
target=Xiaomi-OCR-0_int8_gpu_composite_litert-lm-0.20.1.litertlm
hub=https://huggingface.co/litert-community/Xiaomi-OCR-0/resolve
source_url=https://huggingface.co/xiaomi-research/Xiaomi-OCR-0/resolve/bbd8cf8d21f256b3644b44cb860f3a7cecb93c30
mkdir records source source/example_pics export tmp
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONHASHSEED=0 MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=65536
export MALLOC_TRIM_THRESHOLD_=65536 RESOURCE_CONSTANT_NUMEL_THRESHOLD=100000000
export HF_HUB_OFFLINE=1
unset PYTHONOPTIMIZE PYTHONPATH
py="$out/build/bin/python"
cpu="$out/cpu/bin/python"
uv venv -p python3.12 build
uv pip install -p "$py" -r "$d/requirements.txt"
uv venv -p python3.12 cpu
uv pip install -p "$cpu" litert-lm==0.20.1
export XR_PY="$py" XR_TOOLS_PATH="$out/litert-tools"
bash "$root/tools/externalize/fetch_tools.sh" "$XR_TOOLS_PATH"

fetch() {
    echo "Fetching $1"
    curl -qfsSL --retry 3 "$2" -o "$1"
}

fetch base.litertlm "$hub/600eb75246eea99c23a4ff5e418a919b8f20332b/Xiaomi-OCR-0_int8.litertlm"
for file in config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors; do
    fetch "source/$file" "$source_url/$file"
done
sha256sum -c - <<'HASHES'
abefa73d81b2dcb880db6909ccf04413867f14b8b4e3abd368b9340442564e5d  base.litertlm
d4551e9f6127ac9e35cff7b4f7a72a90410e03e6c8676a36f0e2b7eaeb5d5348  source/model.safetensors
06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523  source/tokenizer.json
HASHES

"$py" "$root/tools/vlm_text_ckpt/make_text_ckpt.py" source text \
    --prefix model.language_model. --drop model.visual. mtp. --model-type qwen3_5_text \
    --architectures Qwen3_5ForCausalLM --report records/text.json
"$py" -u "$d/export_decoder.py" text export
"$py" "$d/census.py" --require-composites records/raw.json export/model.tflite
PYTHONPATH="$XR_TOOLS_PATH" "$py" -u "$d/quantize.py" export
inline=export/prefill_decode_wi8.tflite
"$py" "$d/weights.py" base.litertlm "$inline"
bash "$d/externalize.sh" "$inline" external
"$py" "$d/layout.py" base.litertlm external/model.tflite aligned
"$py" "$d/pack.py" base.litertlm aligned/model.tflite "$target" aligned/tflite_weights
sha256sum "$target"
"$py" "$d/census.py" --require-composites records/graph.json "$target"
"$py" "$d/weights.py" base.litertlm "$target"
"$py" "$d/padding.py" "$target"

# Fetch the released GPU file after packing, for the comparison below.
fetch reference.litertlm "$hub/fe314d4a11bdd15d458cb6776aca1393bfcaee54/$target"
echo '5ed8ab74ec36d2c78267c1e676eb32d888d826df469df78955e42cec46fb5b94  reference.litertlm' | sha256sum -c -
"$py" "$root/qwen35_work/bundle_sections.py" records/sections.json base.litertlm reference.litertlm "$target"
"$py" "$root/tools/tfl_compare/tfl_diff.py" reference.litertlm "$target" 4 records/decoder-diff.json

for file in README.md processor_config.json example_pics/{dense-equations,handwrite-formula,receipt}.{jpg,md} \
            example_pics/qianziwen.{jpeg,md}; do
    fetch "source/$file" "$source_url/$file"
done
photos=https://huggingface.co/datasets/huggingface/documentation-images/resolve/8d04c5b37984c76e594293aab2d610490dae8ec4
fetch ocr_receipt.jpeg "$photos/transformers/model_doc/ocr_receipt.jpeg"
fetch ocr_suggestion_form.jpg "$photos/transformers/model_doc/ocr_suggestion_form.jpg"
fetch zh.otf https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
"$py" "$root/minicpmocr_work/make_fixtures.py" fixtures --zh-font zh.otf
"$py" "$root/xiaomiocr_work/make_set.py" source fixtures dataset --forms p1344x768 \
    --extra doc_receipt=ocr_receipt.jpeg --extra doc_form=ocr_suggestion_form.jpg
"$cpu" "$d/check_cpu.py" "$target" dataset/set.json records/ocr
cmp reference.litertlm "$target"
echo "Rebuilt file matches the release byte for byte."

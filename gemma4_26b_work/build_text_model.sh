#!/usr/bin/env bash
set -euo pipefail

fail() { echo "$*" >&2; exit 1; }
[[ $# == 1 && -n $1 ]] || fail "Usage: $0 <empty-workdir>"
[[ $(uname -sm) == 'Linux x86_64' ]] || fail 'Use an x86_64 Linux host.'
recipe=$(cd -- "$(dirname -- "$0")" && pwd -P)
mkdir -p -- "$1"
cd -- "$1"
work=$(pwd -P)
[[ -z $(find . -mindepth 1 -maxdepth 1 -print -quit) ]] || fail "Use an empty work directory: $work"
free_bytes=$(df -B1 --output=avail . | tail -1)
(( free_bytes >= 420 * 1024**3 )) || fail 'The work directory needs 420 GiB free.'
mkdir logs
trap 'echo "Build stopped at line $LINENO. See $work/logs." >&2' ERR
mkdir -p tmp ckpt-bf16 out-full out
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" UV_CACHE_DIR="$work/cache/uv"
export UV_PYTHON_INSTALL_DIR="$work/python" PYTHONDONTWRITEBYTECODE=1

# Bootstrap uv into the work directory on a fresh Ubuntu installation.
echo "Installing the pinned Python environment"
uv_version=0.9.18
curl -q -fsSL --retry 5 -o tmp/uv.tar.gz \
  "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz"
echo 'c2def3db178ade63933fa15ffc96e882c196ce53e06173dcee05b36c5f6f68f5  tmp/uv.tar.gz' | sha256sum --check
tar -xzf tmp/uv.tar.gz -C tmp uv-x86_64-unknown-linux-gnu/uv
uv="$work/tmp/uv-x86_64-unknown-linux-gnu/uv"
py="$work/.venv/bin/python"
"$uv" venv --python 3.12 .venv >logs/venv.log 2>&1
"$uv" pip install --python "$py" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$recipe/requirements.txt" >logs/install.log 2>&1
"$uv" pip freeze --python "$py" >logs/freeze.txt
# Package names are case insensitive and may use dots, underscores or hyphens.
normalize_freeze() {
  awk '{split($0, a, /[= ]/); n=tolower(a[1]); gsub(/[-_.]+/, "-", n); print n substr($0, length(a[1])+1)}' "$1" | LC_ALL=C sort
}
diff -u <(normalize_freeze "$recipe/requirements.txt") <(normalize_freeze logs/freeze.txt)

revision=f1e06dc520982d9b9edd76859fdb7ab209449949
url="https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized/resolve/$revision"
while IFS=$'\t' read -r name size digest; do
  echo "Downloading $name"
  file="ckpt-bf16/$name"
  curl -q -fLsS --retry 5 --retry-delay 5 -o "$file" "$url/$name"
  [[ $(stat -c %s "$file") == "$size" ]] || fail "Unexpected size for $name"
  printf '%s  %s\n' "$digest" "$file" | sha256sum --check >>logs/download.log
done < "$recipe/download.tsv"

guard() {
  local limit=$1 stage=$2
  shift 2
  echo "Running $stage (logs/$stage.log)"
  "$py" "$recipe/memguard.py" "$limit" "logs/mem-$stage.tsv" "$@" >"logs/$stage.log" 2>&1
}

guard 46 hollow "$py" "$recipe/hollow_fp32.py" ckpt-bf16 ckpt-hollow logs/hollow.json
grep -q '^PASS:' logs/hollow.log
flags=(
  "--model=$work/ckpt-hollow"
  --task=text_generation --prefill_lengths=128,512,1024 --cache_length=2048
  --externalize_embedder=False --export_vision_encoder=False --export_audio_encoder=False
  --bundle_litert_lm=True --use_rope_composite=True --experimental_lightweight_conversion=True
  --quantization_recipe=dynamic_wi4b32_moe_afp32 --apply_gpu_composites=True
  --use_qkv_norm_rope_composite=True --use_sdpa_composite=True --fuse_gate_up=True --fuse_qkv=True
  --use_swiglu_composite=False --use_short_conv_composite=False --use_bool_mask=False
  --enable_gpu_dynamic_cache=True --moe_exports_implementation=litert_moe --externalize_weights=False
)
export PYTHONHASHSEED=0 OMP_NUM_THREADS=16
guard 46 export env BF16_DIR="$work/ckpt-bf16" FLAT_EXPECT="$recipe/flat-expect.tsv" \
  DELETE_BF16=1 FLAT_REUSE=0 STOP_AT_DECODER_QUANT=1 RESOURCE_CONSTANT_NUMEL_THRESHOLD=30000000 \
  "$py" "$recipe/export_g26_kveqv.py" "${flags[@]}" "--output_dir=$work/out-full"
float="$work/out-full/float/model.tflite"
grep -aq ' STOP_AT_DECODER_QUANT ' logs/export.log
[[ $(stat -c %s "$float") == 101009934480 ]] || fail 'Unexpected float decoder size.'
"$py" "$recipe/check_export.py" ckpt-bf16/config.json logs/export.log
rm -- ckpt-hollow/*.safetensors flat/*.f32

# Allow up to eight hours for other processes to release memory.
for ((minute=0; ; minute++)); do
  available=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  (( available >= 58 * 1024**2 )) && break
  (( minute < 480 )) || fail 'Requantization needs 58 GiB available.'
  sleep 60
done
decoder="$work/decoder_quantized.tflite"
guard 46 requant "$py" "$recipe/requant3.py" --form R8 "$float" "$decoder"
grep -aq '^RECIPE .*Gemma4TextRouter_router' logs/requant.log
guard 16 pack env PACK_DECODER="$decoder" "$py" "$recipe/pack_bundle_t.py" \
  "${flags[@]}" "--output_dir=$work/out"

bundle="$work/out/model.litertlm"
echo "Checking decoder signatures, weights and section hashes"
"$py" "$recipe/const_check.py" "$bundle" 0 >logs/const_check.jsonl
grep -qx 'PASS' logs/const_check.jsonl
"$py" "$recipe/graph_ops.py" "$bundle" decode >logs/graph-ops.jsonl
"$py" "$recipe/fc_shapes.py" "$bundle" decode >logs/fc.jsonl
"$py" "$recipe/inspect_bundle.py" "$bundle" ckpt-bf16/tokenizer.json >logs/structure.json
"$py" "$recipe/check_bundle.py" "$bundle" logs | tee logs/result.txt

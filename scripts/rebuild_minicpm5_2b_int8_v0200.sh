#!/usr/bin/env bash
# Rebuild MiniCPM5-2B int8 with two prefill lengths and external weights.
set -Eeuo pipefail
trap 'echo "Build failed at line $LINENO ($BASH_COMMAND)" >&2' ERR
die() { echo "$*" >&2; exit 1; }
[[ $# == 1 && -n $1 ]] || die "Usage: $0 OUTDIR"
for tool in python3.12 curl tar sha256sum; do
    command -v "$tool" >/dev/null || die "Missing command: $tool"
done
[[ $(uname -sm) == 'Linux x86_64' ]] || die "The wheel locks require Linux x86-64"
scripts=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$scripts/.." && pwd -P)
here="$root/minicpm5_work/int8_v0200"

mkdir -p -- "$1"
out=$(cd -- "$1" && pwd -P)
target="$out/MiniCPM5-2B_int8_v0200.litertlm"
[[ ! -e $target && ! -e $out/build ]] || die "Use a fresh output directory"
mkdir "$out/build"
cd "$out/build"
work=$PWD
mkdir tmp cache model exporter cwd
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE SOURCE_DATE_EPOCH
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME="$work/cache/hf"
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

fetch() {
    echo "Fetching $1"
    curl -q -fsSL --retry 4 --retry-all-errors --connect-timeout 30 "$3" -o "$1.part"
    echo "$2  $1.part" | sha256sum -c -
    mv "$1.part" "$1"
}

# Bootstrap pip from a verified wheel. Both locks contain only direct wheel URLs.
fetch pip.whl 382ff9f685ee3bc25864f820aa50505825f10f5458ffff07e30a6d96e5715cab \
    https://files.pythonhosted.org/packages/5d/95/6b5cb3461ea5673ba0995989746db58eb18b91b54dbf331e72f569540946/pip-26.1.2-py3-none-any.whl
# The builders depend on backports.strenum even on Python 3.12. Its wheel declares <3.11.
for env in export pack; do
    python3.12 -m venv --without-pip "$env"
    PYTHONPATH="$work/pip.whl" "$env/bin/python" -m pip --isolated install \
        --no-index --ignore-requires-python --no-deps --no-cache-dir --no-compile --only-binary=:all: --require-hashes \
        --disable-pip-version-check --timeout 120 -r "$here/$env.lock"
done
py="$work/pack/bin/python"
XR_PY="$py" bash "$root/tools/externalize/fetch_tools.sh" "$work/litert"

fetch exporter.tar.gz 440188edd769e0b1fec27fc593367c6b268bb2d8cf72396b7b7c06663f14009a \
    https://codeload.github.com/google-ai-edge/ai-edge-torch/tar.gz/b242d0582827d96b996073b8bb6c738d6b3cee1b
tar -xzf exporter.tar.gz --strip-components=1 -C exporter
fetch LlmMetadataProto.pbtext 4c2eafb5407c7d7367a8f5e88148e9f298932bb1f05bcde0693989c39f066639 \
    https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/d5077e4e9809a4a993440f73af7285f0b3678a68/models/minicpm5/LlmMetadataProto.pbtext
checkpoint=https://huggingface.co/openbmb/MiniCPM5-2B/resolve/42433e90dad95123ab87729fd7011e7110629556
while read -r sha name; do
    fetch "model/$name" "$sha" "$checkpoint/$name"
done <<'PINS'
bc1f78ef8a86b6bdf64a056cf89dd0ac506db4f198ab363d85168e2500ab44dd  chat_template.jinja
59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180  config.json
9ac4f32e5f32358697a9f438a3ea89ef80e6ba786c72c49e932f9f21c122fdb1  generation_config.json
14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c  model-00000-of-00001.safetensors
6d839cd76e8395de548a0e6cc310386f66d1ecbb2c75d198a8dfd3d70892b756  model.safetensors.index.json
82d96d7a9e6ced037f12394b7ea6a5b02e6ca87e0d11edaa8d60d9be857ce7db  special_tokens_map.json
3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81  tokenizer.json
e9b1064649e771d7a8e15637c68b2d2749724877ba3648bd74a4ece31c26303b  tokenizer_config.json
PINS
fetch published.litertlm 61dafe884025d29019302ef27ffb8c677c13eab5c2eb5efd34873ff7cb35c36e \
    https://huggingface.co/litert-community/MiniCPM5-2B/resolve/ad9c1b589c56dd3f442788ac4271d43983de6fb3/MiniCPM5-2B_int8.litertlm

echo "Exporting both prefills on CPU"
(
    cd cwd
    PYTHONPATH="$work/exporter" "$work/export/bin/python" -u -m litert_torch.generative.export_hf \
        --model="$work/model" --output_dir="$work/exported" --target=cpu_gpu \
        --cache_length=4096 '--prefill_lengths=[128,1024]' --quantization_recipe=dynamic_wi8_afp32 \
        --litert_lm_llm_metadata_override="$work/LlmMetadataProto.pbtext"
)

echo "Moving published weights and merging graphs"
export PYTHONPATH="$root/tools/gpu_graph"
"$py" "$here/merge.py" extract
"$py" -I "$root/tools/externalize/lib/run_tool.py" "$work/litert" \
    litert.tools.externalize_tflite_flatbuffer --input_model published.tflite \
    --output_dir external --group_name tflite_weights --num_elements_threshold 256
"$py" -u "$here/merge.py" pack
for graph in external/model.tflite merged.tflite; do
    "$py" "$root/scripts/check_gpu_graph.py" "$graph" > "$graph.txt" || {
        grep '^ERROR' "$graph.txt" >&2 || true
        die "Graph check failed. See $graph.txt"
    }
    tail -1 "$graph.txt"
    sed -n '/^subgraph 1 decode$/,/^counts /p' "$graph.txt" > "$graph.decode"
done
echo 'b49e548a1d3aff4cd739af8f05b3d34b2c75a91bb18c7c42a87f58f0a2855350  merged.tflite.decode' | sha256sum -c -
cmp external/model.tflite.decode merged.tflite.decode
mv result.litertlm "$target"
sha256sum "$target"

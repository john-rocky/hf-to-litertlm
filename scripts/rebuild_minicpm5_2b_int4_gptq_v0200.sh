#!/usr/bin/env bash
# Rebuild MiniCPM5-2B int4 with fused projections and the published GPTQ weights.
set -Eeuo pipefail
trap 'echo "Build failed at line $LINENO ($BASH_COMMAND)" >&2' ERR
die() { echo "$*" >&2; exit 1; }
[[ $# == 1 && -n $1 ]] || die "Usage: $0 OUTDIR"
for tool in python3.12 curl tar sha256sum; do
    command -v "$tool" >/dev/null || die "Missing command: $tool"
done
[[ $(uname -sm) == 'Linux x86_64' ]] || die "The wheel locks require Linux x86-64"
grep -qw avx2 /proc/cpuinfo || die "The locked jaxlib requires a CPU with AVX2"
scripts=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$scripts/.." && pwd -P)
here="$root/minicpm5_work/int4_gptq_v0200"

mkdir -p -- "$1"
out=$(cd -- "$1" && pwd -P)
target="$out/MiniCPM5-2B_int4_gptq_v0200.litertlm"
[[ ! -e $target && ! -e $out/build ]] || die "Use a fresh output directory"
mkdir "$out/build"
cd "$out/build"
work=$PWD
mkdir tmp cache model exporter
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE SOURCE_DATE_EPOCH
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME="$work/cache/hf"
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

fetch() {
    echo "Fetching $1"
    curl -q -fsSL --http1.1 --retry 4 --retry-all-errors --connect-timeout 30 "$3" -o "$1.part"
    echo "$2  $1.part" | sha256sum -c -
    mv "$1.part" "$1"
}

install() {
    python3.12 -m venv --without-pip "$1"
    PYTHONPATH="$work/pip.whl" "$1/bin/python" -m pip --isolated install \
        --no-index --ignore-requires-python --no-deps --no-cache-dir --no-compile --only-binary=:all: --require-hashes \
        --disable-pip-version-check --timeout 120 -r "$2"
}

# Bootstrap pip from a verified wheel.
fetch pip.whl 382ff9f685ee3bc25864f820aa50505825f10f5458ffff07e30a6d96e5715cab \
    https://files.pythonhosted.org/packages/5d/95/6b5cb3461ea5673ba0995989746db58eb18b91b54dbf331e72f569540946/pip-26.1.2-py3-none-any.whl
# ai-edge-litert and litert-converter require backports.strenum even on Python 3.12. Its wheel declares <3.11.
for env in export pack; do
    install "$env" "$root/minicpm5_work/int4_v0200/$env.lock"
done

fetch exporter.tar.gz 440188edd769e0b1fec27fc593367c6b268bb2d8cf72396b7b7c06663f14009a \
    https://codeload.github.com/google-ai-edge/ai-edge-torch/tar.gz/b242d0582827d96b996073b8bb6c738d6b3cee1b
tar -xzf exporter.tar.gz --strip-components=1 -C exporter
published=https://huggingface.co/litert-community/MiniCPM5-2B/resolve/e3e9d26e21d7a8d9a8a7c42c6db73b2072d25da0
fetch v0200.litertlm 62a9dc341c76d8714928775be3df072fd48aafb64527bc0d56ac86053efa3d28 \
    "$published/MiniCPM5-2B_int4_v0200.litertlm"
fetch published.litertlm 11252e0fae6ac0bdad7ad66417bd46fc361ffc9c8134dd66d5558c7e220cd063 \
    "$published/MiniCPM5-2B_int4_gptq_v0200.litertlm"
checkpoint=https://huggingface.co/openbmb/MiniCPM5-2B/resolve/42433e90dad95123ab87729fd7011e7110629556
while read -r sha name; do
    fetch "model/$name" "$sha" "$checkpoint/$name"
done <<'PINS'
bc1f78ef8a86b6bdf64a056cf89dd0ac506db4f198ab363d85168e2500ab44dd  chat_template.jinja
59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180  config.json
9ac4f32e5f32358697a9f438a3ea89ef80e6ba786c72c49e932f9f21c122fdb1  generation_config.json
82d96d7a9e6ced037f12394b7ea6a5b02e6ca87e0d11edaa8d60d9be857ce7db  special_tokens_map.json
3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81  tokenizer.json
e9b1064649e771d7a8e15637c68b2d2749724877ba3648bd74a4ece31c26303b  tokenizer_config.json
PINS

echo "Exporting the two composites on CPU"
# Constants of at least this many bytes are stored and named in another way.
export RESOURCE_CONSTANT_NUMEL_THRESHOLD=100000000
export PYTHONPATH="$root/tools/gpu_graph:$root/minicpm5_work/int8_v0200"
for name in qkv swiglu; do
    PYTHONPATH="$work/exporter" "$work/export/bin/python" -u "$here/composites.py" "$name"
done

echo "Fusing the graph and packing the published codes"
"$work/pack/bin/python" -u "$here/build.py"
"$work/pack/bin/python" "$root/scripts/check_gpu_graph.py" result.litertlm > graph.txt || {
    grep '^ERROR' graph.txt >&2 || true
    die "Graph check failed. See $work/graph.txt"
}
tail -1 graph.txt
mv result.litertlm "$target"
sha256sum "$target"

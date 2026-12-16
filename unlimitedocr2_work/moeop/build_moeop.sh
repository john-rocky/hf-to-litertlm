#!/usr/bin/env bash
# Rebuild Unlimited-OCR-2 with LiteRT's routed-expert operator on Linux x86-64.
set -euo pipefail

if [[ $# != 1 || -z $1 ]]; then
  echo "Usage: bash unlimitedocr2_work/moeop/build_moeop.sh EMPTY_OUTPUT_DIR" >&2
  exit 2
fi

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
public=$(dirname -- "$scripts")
for file in export_ring.py uocr_ring.py uocr_decoder.py uocr_dash.py quant_decoder.py readback.py uocr2_fixed.jinja; do
  if [[ ! -f "$public/$file" ]]; then
    echo "Missing unlimitedocr2_work/$file in the converter checkout" >&2
    exit 1
  fi
done

mkdir -p -- "$1"
output=$(cd -- "$1" && pwd -P)
shopt -s dotglob nullglob
entries=("$output"/*)
if (( ${#entries[@]} )); then
  echo "Output directory must be empty: $output" >&2
  exit 2
fi
shopt -u dotglob nullglob

mkdir -- "$output/work"
cd -- "$output/work"
mkdir tmp cache hf
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" TORCH_HOME="$PWD/cache/torch"
export UV_CACHE_DIR="$PWD/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/cache/python"
export MODEL="$PWD/hf" PYTHONPATH="$public" PYTHONNOUSERSITE=1 PYTHONOPTIMIZE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1

echo "### 0. Python 3.12 and the export, quantization, and bundle tools"
uv --no-config venv --python 3.12 .venv
py="$PWD/.venv/bin/python"
litert_lm="$PWD/.venv/bin/litert-lm"
uv --no-config pip install --no-cache --python "$py" \
  'https://download-r2.pytorch.org/whl/cpu/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=4ca4a9394b0c771238a4f73590fdbbc4debad85ed0fa63d026ae1b085da7d6e2' \
  litert-lm==0.20.1 litert-lm-builder==0.20.1 ai-edge-litert==2.4.1 litert-quantizer==0.12.0 litert-torch==0.11.1
uv --no-config pip install --no-cache --python "$py" --target original --no-deps \
  litert-torch==0.9.3 litert-converter==0.4.0 ai-edge-litert==2.2.0 \
  ai-edge-quantizer==0.8.0 torchao==0.17.0 sentencepiece==0.2.3

echo "### 1. Source checkpoint and published 0.19.0 bundle"
b=0480966938291445591f69f08a13b041c073a96a
p=4974d814117239b25e9120621f5c014001e49253
f=Unlimited-OCR-2_int8.litertlm
download() {
  curl -fsSL --http1.1 --retry 10 --retry-all-errors "$1" -o "$2"
}
download "https://huggingface.co/api/models/baidu/Unlimited-OCR-2/revision/$b?blobs=true" checkpoint.json
files=(config.json model.safetensors.index.json model-0000{1,2}-of-00002.safetensors)
for file in "${files[@]}"; do
  download "https://huggingface.co/baidu/Unlimited-OCR-2/resolve/$b/$file" "hf/$file"
done
"$py" - "${files[@]}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

siblings = {item["rfilename"]: item for item in json.loads(Path("checkpoint.json").read_text())["siblings"]}
for name in sys.argv[1:]:
    entry = siblings[name]
    path = Path("hf") / name
    with path.open("rb") as source:
        if "lfs" in entry:
            got = hashlib.file_digest(source, "sha256").hexdigest()
            expected = entry["lfs"]["sha256"]
        else:
            header = f"blob {path.stat().st_size}\0".encode()
            got = hashlib.sha1(header + source.read()).hexdigest()
            expected = entry["blobId"]
    if got != expected:
        raise SystemExit(f"Checkpoint checksum mismatch: {name}")
    print(f"{got}  {name}")
PY
download "https://huggingface.co/litert-community/Unlimited-OCR-2/resolve/$p/$f" "$f"
printf '%s  %s\n' 91157398dae0dec0cda80f029c0cf0ce4b667589c9506f18d1daaf132523d57a "$f" | sha256sum -c -
"$litert_lm" unpack "$f" --output-dir published < /dev/null

echo "### 2. Check the expert operator on layer 1"
"$py" -u "$scripts/export_moe.py" probe
for kind in float int8; do
  "$py" -u "$scripts/graft.py" probe_stub.tflite "probe_$kind.tflite" "--$kind"
  "$py" -u "$scripts/check_probe.py" "$kind"
done

echo "### 3. Export the decoder and quantize its weights"
"$py" -u "$scripts/export_moe.py" full
"$py" "$scripts/rank3_prelint.py" ring_stub.tflite --fail-on-findings
"$py" -u "$scripts/quant_fc.py" ring_stub.tflite ring_q.tflite
"$py" -u "$scripts/graft.py" ring_q.tflite ring_int8.tflite

echo "### 4. Pack the bundle and verify the stored sections"
if [[ -v SOURCE_DATE_EPOCH ]]; then
  echo "Packing with the builder's default UUID and creation time (ignoring SOURCE_DATE_EPOCH)."
fi
env -u SOURCE_DATE_EPOCH "$py" -u "$scripts/pack.py" pack
"$py" -u "$scripts/pack.py" verify
"$py" -u "$scripts/audit.py"

echo "### 5. Read back the bundle with LiteRT-LM 0.20.1"
bundle=Unlimited-OCR-2_int8_litert-lm-0.20.1.litertlm
"$py" "$public/readback.py" "$bundle" --unpack-dir readback \
  --tok-sha c55c165e32c5a67830362a53e1f548c8930dcc8469efa30ff3252a982799c589 \
  --template "$public/uocr2_fixed.jinja" --kv 12 --kv-type local \
  --kv-shapes '1,11,416,128;1,10,128,416' --mask-ctx 4096 --image 1024 \
  --litert-lm "$litert_lm" --tflite-python "$py" --out readback.json < /dev/null

mv -- "$bundle" sections.json "$output/"
cd -- "$output"
rm -rf -- "$output/work"
echo "### SHA-256 and size"
cat sections.json

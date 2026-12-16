#!/usr/bin/env bash
# bash qwen35_work/export_qwen35_2b_gpu_composite.sh WORK
# Build the channels-first file WORK/model_fp32act.litertlm.
# The graph and exact dependency versions match the 0.8B recipe. Only the packaging
# module comes from the second commit, for compatibility with builder 0.19.0.
set -euo pipefail
[ "$#" -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
Q=$(cd "$(dirname "$0")" && pwd)
LITERT_TORCH_COMMIT=65aafa499fb696587c7e9abfc9ee15c5a87eda84
BUILDER_COMMIT=fe5c2bd87e53b0c99b1dfef9a55ca68b7022a096
BUILDER_FILE=litert_torch/generative/export_hf/core/litert_lm_builder.py
MODEL_REPO=Qwen/Qwen3.5-2B
MODEL_REVISION=15852e8c16360a2fea060d615a32b45270f8a8fc
OFFICIAL_URL=https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/771b06e1a2c7f70a399a718599109facf37e38fd/models/qwen3_5/LlmMetadataProto.pbtext
OFFICIAL_SHA256=2bdb4bcbd0f61abd4bddeb3c32e76d172b9049281eff9b692aa4b4b965b44229
PACK_CLI=(uvx --python 3.12 --from litert-lm-nightly==0.20.0.dev20261103 litert-lm)
mkdir -p "$1"
WORK=$(cd "$1" && pwd)
cd "$WORK"
mkdir raw
export PYTHONHASHSEED=0
git clone -q --filter=blob:none --no-checkout https://github.com/google-ai-edge/litert-torch litert-torch
git -C litert-torch checkout -q --detach "$LITERT_TORCH_COMMIT"
git -C litert-torch checkout -q "$BUILDER_COMMIT" -- "$BUILDER_FILE"

V=${QWEN35_EXPORT_VENV:-$WORK/venv}
if [ ! -e "$V" ]; then uv venv --python 3.12 "$V"; fi
PY=$V/bin/python
"$PY" -I -c 'import sys; assert sys.version_info[:2] == (3, 12)'
backend=()
if [ "$(uname -s)" = Linux ]; then backend=(--torch-backend cpu); fi
uv pip install --python "$PY" "${backend[@]}" -r "$Q/qwen35_08b_gpu_composite.lock.txt"
uv pip install --python "$PY" --no-deps -e "$WORK/litert-torch"
HF_HUB_DISABLE_XET=1 "$PY" - "$MODEL_REPO" "$MODEL_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir="model")
PY
curl -fsSL --retry 3 -o official.pbtext "$OFFICIAL_URL"
echo "$OFFICIAL_SHA256  official.pbtext" | shasum -a 256 -c -

(cd raw && HF_HUB_OFFLINE=1 "$PY" -c "from litert_torch.cli import main; main()" export_hf "$WORK/model" --output_dir="$WORK/raw" \
  --quantization_recipe=dynamic_wi8_afp32 --apply_gpu_composites=True --externalize_weights=False --cache_length=4096 \
  '--prefill_lengths=[1024,512,256,128,64,32,16,8,4,2,1]' --litert_lm_llm_metadata_override="$WORK/official.pbtext")

"${PACK_CLI[@]}" unpack "$WORK/raw/model.litertlm" --output-dir "$WORK/unpacked" </dev/null
cp "$Q/qwen35_2b_gpu_composite.pbtext" unpacked/LlmMetadataProto.pbtext
"$PY" -I - <<'PY'
from pathlib import Path
import struct, zlib
data = Path("model/tokenizer.json").read_bytes()
Path("unpacked/Section2_HF_Tokenizer_Zlib.zlib").write_bytes(struct.pack("<Q", len(data)) + zlib.compress(data, 6))
PY
inline=$("$V/bin/python" "$Q/../scripts/inline_weights.py" pack "${PACK_CLI[@]}")
"${PACK_CLI[@]}" pack "$WORK/unpacked" --output "$WORK/model.litertlm" ${inline:+"$inline"} </dev/null
test -s model.litertlm
printf '#!/bin/sh\nexec %s "$@"\n' "${PACK_CLI[*]}" > packer.sh
chmod +x packer.sh
"$PY" -I "$Q/../scripts/set_activation_type.py" "$WORK/model.litertlm" "$WORK/model_fp32act.litertlm" \
  --type fp32 --litert-lm "$WORK/packer.sh"
shasum -a 256 model_fp32act.litertlm
"$PY" -I "$Q/bundle_sections.py" export.json model.litertlm model_fp32act.litertlm
"$PY" -I - <<'PY'
import hashlib, json
from pathlib import Path
data = json.loads(Path("export.json").read_text())
before, after = data["model.litertlm"], data["model_fp32act.litertlm"]
assert after["size"] == 2042627696
assert after["tokenizer"]["inflated_sha256"] == hashlib.sha256(Path("model/tokenizer.json").read_bytes()).hexdigest()
for a, b in zip(before["sections"], after["sections"], strict=True):
    assert (a["type"], a["bytes"], a["sha256"]) == (b["type"], b["bytes"], b["sha256"])
    if b["type"] == "TFLiteModel":
        assert b["prefer_activation_type"] == "fp32"
PY

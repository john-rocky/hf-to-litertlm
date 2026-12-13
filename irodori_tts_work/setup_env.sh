#!/usr/bin/env bash
# setup_env.sh ROOT -- builds the export environment and fetches the pinned inputs under ROOT.
#   ROOT/venv     Python 3.12 environment with the pinned packages (requirements_export.txt)
#   ROOT/src      Aratako/Irodori-TTS at commit 671c62b0 (MIT)
#   ROOT/model    Aratako/Irodori-TTS-v5-Small at 4d96f8a7: model.safetensors and tokenizer/ (MIT)
#   ROOT/codec    Aratako/Semantic-DACVAE-Japanese-32dim at 47376ee2: weights.pth (MIT)
# Needs uv, git and network access; no Hugging Face token (all inputs are public).
set -euo pipefail
ROOT="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UPSTREAM_COMMIT=671c62b078acc6477662488d12da8e5814029e45
MODEL_REV=4d96f8a7c51ae62c70b89ee34b735e521eb074c6
CODEC_REV=47376ee24834d7a05a48ebabfe3cde29b3c5e214
MODEL_SHA256=2f586748437a555f8d319b4c9b80c17563a50542715a6565ac351022c35ba718
CODEC_SHA256=db120339c5ee7eca1912cdf29bc612b947a0808e69c3cebfb4936b45a762c1d5
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export UV_CACHE_DIR="$ROOT/uv_cache" UV_LINK_MODE=copy HF_HOME="$ROOT/hf_home"

run() { echo "### CMD: $*"; "$@"; }

run git clone -q https://github.com/Aratako/Irodori-TTS.git "$ROOT/src"
run git -C "$ROOT/src" checkout -q "$UPSTREAM_COMMIT"

run uv venv --python 3.12 "$ROOT/venv"
run uv pip install --python "$ROOT/venv/bin/python" --no-deps \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    -r "$HERE/requirements_export.txt"
"$ROOT/venv/bin/python" - <<'PY'
import torch, transformers, litert_torch, ai_edge_litert
from importlib.metadata import version
for name in ("torch", "transformers", "litert-torch", "litert-converter", "ai-edge-litert", "numpy", "flatbuffers"):
    print("###", name, version(name))
assert torch.__version__ == "2.10.0+cpu" and transformers.__version__ == "5.12.1"
assert version("litert-torch") == "0.11.1" and version("ai-edge-litert") == "2.4.1"
PY

run "$ROOT/venv/bin/hf" download Aratako/Irodori-TTS-v5-Small --revision "$MODEL_REV" \
    --include model.safetensors --include 'tokenizer/*' --local-dir "$ROOT/model"
run "$ROOT/venv/bin/hf" download Aratako/Semantic-DACVAE-Japanese-32dim --revision "$CODEC_REV" \
    --include weights.pth --local-dir "$ROOT/codec"
echo "$MODEL_SHA256  $ROOT/model/model.safetensors" | sha256sum -c -
echo "$CODEC_SHA256  $ROOT/codec/weights.pth" | sha256sum -c -

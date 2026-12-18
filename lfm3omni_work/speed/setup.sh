#!/usr/bin/env bash
# Prepare a job directory for launch.sh: two Python environments, the pinned source model, the published file, the test
# prompts with their media, and LiteRT's external-weights tool. Run it from an empty directory on x86-64 Linux with AVX2:
#   bash /path/to/hf-to-litertlm/lfm3omni_work/speed/setup.sh
# Needs python3.12 with venv, curl, flock, free and GNU time (/usr/bin/time).
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$code/../.." && pwd)
src_rev=ce2458cbce4ad970f92032ed94e3d18d30b04f9c
pub=litert-community/LFM3-Omni-2B-LiteRT
pub_rev=ea75754fc2ccbd9573b66ff64b16c3774c53bbaa
mkdir -p build runtime src media records smooth reference
ln -sfn "$repo" repo
cp "$code/launch.sh" .
python3.12 -m venv build/.venv
python3.12 -m venv runtime/.venv
build/.venv/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cpu \
    'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu' 'torchao==0.18.0+cpu' litert-torch==0.11.1 transformers==5.20.2 \
    litert-quantizer==0.12.0 litert-converter==0.6.0 ai-edge-litert==2.4.1 litert-lm-builder==0.20.1 huggingface_hub==1.33.0
runtime/.venv/bin/pip install -q litert-lm-api==0.21.0 litert-lm==0.21.0 jiwer==4.0.0
hf=build/.venv/bin/hf
"$hf" download LiquidAI/LFM3-Omni-2B --revision "$src_rev" --local-dir src LICENSE config.json generation_config.json \
    tokenizer.json tokenizer_config.json chat_template.jinja configuration_lfm3.py modeling_lfm3.py lfm3_conv.py model.safetensors
"$hf" download "$pub" --revision "$pub_rev" --local-dir pub LFM3-Omni-2B_int8.litertlm fixtures/fixtures.json
mv pub/LFM3-Omni-2B_int8.litertlm published.litertlm
cp pub/fixtures/fixtures.json records/fixtures-fixtures.json
build/.venv/bin/python - "https://huggingface.co/$pub/resolve/$pub_rev/fixtures/media/" <<'PY'
import hashlib, json, sys, urllib.request
from pathlib import Path
for name, info in json.loads(Path("records/fixtures-fixtures.json").read_text())["media"].items():
    data = urllib.request.urlopen(info.get("url") or sys.argv[1] + name).read()
    assert hashlib.sha256(data).hexdigest() == info["sha256"], name
    Path("media", name).write_bytes(data)
    print("media", name, len(data))
PY
XR_PY=$PWD/build/.venv/bin/python bash repo/tools/externalize/fetch_tools.sh reference/external
echo "ready: bash launch.sh prepare, then export, quant, pack, cpu"

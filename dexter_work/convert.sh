#!/usr/bin/env bash
# Rebuild the three graphs and the table file of mlboydaisuke/Dexter-1-0.8B-LiteRT from the author's code and weights.
#   bash dexter_work/convert.sh WORK
# Needs uv, git and curl on Linux x86-64. WORK must not exist yet; it ends up with about 20 GB.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${1:?usage: convert.sh WORK}
mkdir "$WORK"
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CODE=959f53a545d23359ad28ee374ba9b7fcd1718692      # Steelman-Labs/dexter
WEIGHTS=145b45ae6225c1623f0da38c93705b7cb0a6a4c6   # SteelmanLabs/Dexter-1-0.8B
TORCH=b242d0582827d96b996073b8bb6c738d6b3cee1b     # google-ai-edge/litert-torch

echo "== sources"
get() { mkdir -p "$(dirname "$2")"; curl -fsSL --retry 3 -o "$2" "$1"; }
get "https://codeload.github.com/Steelman-Labs/dexter/tar.gz/$CODE" source.tgz
while read -r _ path; do
  case $path in weights/*) get "https://huggingface.co/SteelmanLabs/Dexter-1-0.8B/resolve/$WEIGHTS/${path#weights/}" "$path" ;; esac
done < "$HERE/SOURCES.sha256"
sha256sum -c "$HERE/SOURCES.sha256"
mkdir author && tar xzf source.tgz --strip-components=1 -C author
git init -q litert-torch
git -C litert-torch fetch -q --depth 1 https://github.com/google-ai-edge/litert-torch "$TORCH"
git -C litert-torch checkout -q FETCH_HEAD

echo "== environment"
uv venv -q --python 3.12 .venv
uv pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
uv pip install -q --no-deps -r "$HERE/requirements.txt"
run() { echo "== $1"; .venv/bin/python -u "$HERE/$@"; }

run make_screens.py
PYTHONPATH="$PWD/author/interfaces/src:$PWD/author/server/src" run reference.py
run export_graphs.py
run expose_states.py
run promote_rank4.py vision_frame_fp16.tflite vision_frame.tflite frame
run promote_rank4.py vision_fovea_fp16.tflite vision_fovea.tflite fovea
run promote_rank4.py backbone_states.tflite backbone.tflite backbone
run make_tables.py
echo "== compare with the published files"
sha256sum -c "$HERE/SHA256SUMS"

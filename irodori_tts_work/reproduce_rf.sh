#!/usr/bin/env bash
# reproduce_rf.sh OUT_DIR -- rebuilds the files of litert-community/Irodori-TTS-v5-Small
# (Hub commit e9434734a60999fba12ed343c2191dee234e0488) from the upstream checkpoint, codec and code.
# Needs: Linux x86-64, uv, git, 16 GB of RAM (the runs peaked at 8.4 GB = 7.8 GiB), about 30 GB of free disk (an allowance, not measured), network; no Hugging Face token.
# Result: OUT_DIR/ship holds the files; the last step checks every sha256 against SHA256SUMS.published.
# Expected: 11 of the 12 lines say OK; dit_velocity.tflite says FAILED (its tensor names carry another module name; see
# the Irodori-TTS-v5-Small section of REPRODUCE.md) and the script then exits 1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$1"
ROOT="$(cd "$1" && pwd)"
mkdir -p "$ROOT/logs" "$ROOT/work/out/graphs"
exec > >(tee -a "$ROOT/logs/reproduce.log") 2>&1
ulimit -c 0
export IRODORI_ROOT="$ROOT" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY="$ROOT/venv/bin/python"

run() { echo "### CMD: $*"; "$@"; }

# 1. environment and pinned inputs
run bash "$HERE/setup_env.sh" "$ROOT"

# 2. the six graphs other than the DiT: fp32 export, one process each, then fp16 constants
for part in text_encoder caption_encoder duration_predictor speaker_encoder dacvae_encoder; do
    run "$PY" "$HERE/export_shared_graphs.py" "$part"
done
run "$PY" "$HERE/export_shared_graphs.py" dacvae_decoder --frames 250
for part in text_encoder caption_encoder duration_predictor speaker_encoder dacvae_encoder dacvae_decoder_250; do
    run "$PY" "$HERE/graph_tools.py" "$part"
done
run "$PY" "$HERE/export_tokenizer.py"

# 3. the DiT: one process per frame bucket, merge into one file with three signatures, fp16 constants
for frames in 250 750 1500; do
    run "$PY" "$HERE/export_dit.py" "$frames"
done
run "$PY" "$HERE/export_dit.py" fp32
run "$PY" "$HERE/export_dit.py" fp16

# 4. ship folder and checksums
run bash "$HERE/assemble_ship.sh" "$ROOT"

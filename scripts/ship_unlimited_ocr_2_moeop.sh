#!/bin/bash
# baidu/Unlimited-OCR-2 -> Unlimited-OCR-2_int8_litert-lm-0.20.1.litertlm
# Decoder: a LiteRT moe op per mixture-of-experts layer, with six routed experts
# per token and int8 weights with one scale per expert and output row.
# Bundle: takes the other sections from the published 0.19.0 file.
# Environment: Linux x86-64 with uv and curl. The build installs Python dependencies.
#
#   bash scripts/ship_unlimited_ocr_2_moeop.sh [OUT]
# OUT defaults to out/unlimitedocr2_moeop and must be empty.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )); then
  echo "Usage: bash scripts/ship_unlimited_ocr_2_moeop.sh [OUT]" >&2
  exit 2
fi
exec bash unlimitedocr2_work/moeop/build_moeop.sh "${1:-out/unlimitedocr2_moeop}"

#!/usr/bin/env bash
# Usage: OCR_READER_DIR=... phone_check.sh SERIAL OUT_DIR [cpu|gpu] [f32|int8|fp16]
set -euo pipefail
exec python3 "$(dirname "$0")/phone_check.py" "$@"

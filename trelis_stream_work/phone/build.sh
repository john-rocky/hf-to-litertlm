#!/usr/bin/env bash
# Build the CPU-only arm64 runner with an installed Android NDK r29.
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the NDK root}"
case "$(uname -s)" in
  Linux) host=linux-x86_64 ;;
  Darwin) host=darwin-x86_64 ;;
  *) echo "Linux or macOS required" >&2; exit 1 ;;
esac
cxx="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin/clang++"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fetch() {
    curl -fsSL --retry 3 "$1" -o "$work/$2"
    python3 - "$work/$2" "$3" <<'PY'
import hashlib, sys
with open(sys.argv[1], "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != sys.argv[2]:
        raise SystemExit("SHA-256 mismatch for " + sys.argv[1])
PY
}
fetch https://codeload.github.com/google-ai-edge/LiteRT/tar.gz/refs/tags/v2.4.1 headers.tar.gz \
    ffaf23e40ca9b687b268c898d5dd560817c637ef176fe87055a4d983592c6d53
fetch https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert/2.4.1/litert-2.4.1.aar litert.aar \
    0d49ab9546289cba4fd3124fcb4fdec000b782735e666bed4941968e26e73373
tar -C "$work" -xzf "$work/headers.tar.gz" LiteRT-2.4.1/litert/{c,build_common,cc,core,runtime,tools}
ln -sf config/build_config_gpu_npu.h "$work/LiteRT-2.4.1/litert/build_common/build_config.h"
python3 - "$work/litert.aar" <<'PYTHON'
from pathlib import Path
import sys
import zipfile
with zipfile.ZipFile(sys.argv[1]) as aar:
    Path("libLiteRt.so").write_bytes(aar.read("jni/arm64-v8a/libLiteRt.so"))
    for name in ("LICENSE", "THIRD_PARTY_NOTICE.txt"):
        Path("LiteRT-" + name).write_bytes(aar.read(name))
PYTHON
"$cxx" --target=aarch64-linux-android24 -static-libstdc++ -fPIE -pie -Wl,-z,max-page-size=16384 -s \
    -std=c++17 -O3 -Wall -Wextra -ffp-contract=off -I"$work/LiteRT-2.4.1" runner.cpp -L. -lLiteRt -o runner

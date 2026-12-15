#!/usr/bin/env bash
# Build the arm64 Android CLI against Google's LiteRT C API. API level 28+.
set -euo pipefail
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the installed Android NDK}"
out=${1:?Usage: build.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
tmp=$(mktemp -d "$out/.build-XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
aar="$tmp/litert.aar"
curl --fail --location --silent --show-error \
  https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert/1.4.1/litert-1.4.1.aar -o "$aar"
echo "815ef39f7d40f579adda1c7bcb7ce090685fb286777ffd8283f33202f67da1b4  $aar" | sha256sum --check
unzip -q "$aar" 'headers/*' 'jni/arm64-v8a/*' LICENSE -d "$tmp"
bin="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
"$bin/aarch64-linux-android28-clang++" -std=c++17 -O2 -ffp-contract=off -static-libstdc++ \
  -I"$tmp/headers" -I"$tmp/headers/external/org_tensorflow" "$(dirname "$0")/speak.cc" \
  -L"$tmp/jni/arm64-v8a" -ltensorflowlite_jni -o "$tmp/kokoro"
"$bin/llvm-strip" "$tmp/kokoro"
cp "$tmp/kokoro" "$tmp/jni/arm64-v8a/libtensorflowlite_jni.so" "$out"
cp "$tmp/LICENSE" "$out/LICENSE-LiteRT"

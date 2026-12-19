#!/usr/bin/env bash
# Build the same C API client on Linux and Android. All downloads are hash checked.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${1:?pass an output directory}
mkdir -p "$build"/{downloads,android/libs,linux/libs}
cd "$build"
fetch() {
    local file="downloads/${1##*/}"
    if [[ ! -f $file ]]; then
        curl -fsSL --retry 3 "$1" -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "$2  $file" | shasum -a 256 -c -
}
maven=https://dl.google.com/android/maven2/com/google/ai/edge/litert
fetch https://github.com/google-ai-edge/LiteRT/releases/download/v2.4.1/litert_cc_sdk.zip \
    80e0151c7787874f9c990757de74387d662141fe7a9e8e09bc1a7750297ff0b4
fetch "$maven/litert/2.4.1/litert-2.4.1.aar" \
    0d49ab9546289cba4fd3124fcb4fdec000b782735e666bed4941968e26e73373
fetch "$maven/litert-gpu/2.4.1/litert-gpu-2.4.1.aar" \
    6364a5376c5e5634730dd3b937fc15826e3942ef5ceb7587be2a8b4b06fe6481
unzip -oq downloads/litert_cc_sdk.zip -d .
cfg=litert_cc_sdk/litert/build_common/build_config.h
sed -E 's/^#cmakedefine01 ([A-Z_]+)/#define \1 0/' "$cfg.in" >"$cfg"
unzip -oqj downloads/litert-2.4.1.aar jni/arm64-v8a/libLiteRt.so -d android/libs
unzip -oqj downloads/litert-gpu-2.4.1.aar jni/arm64-v8a/libLiteRtClGlAccelerator.so -d android/libs
flags=(-std=c++17 -O2 -Wall -Werror -I litert_cc_sdk "$here/haas_asr_runner.cc")
if [[ $(uname -s) == Linux ]]; then
    cp "$here"/../.venv/lib/python3.12/site-packages/ai_edge_litert/libLiteRt.so linux/libs/
    g++ "${flags[@]}" -L linux/libs -lLiteRt -o linux/haas_asr_runner
fi
compiler=("${NDK:?set NDK to the Android NDK directory}"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android28-clang++)
"${compiler[0]}" "${flags[@]}" -static-libstdc++ -L android/libs -lLiteRt -o android/haas_asr_runner

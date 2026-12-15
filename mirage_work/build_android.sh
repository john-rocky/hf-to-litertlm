#!/usr/bin/env bash
# Build the CPU test runner in a separate output folder. Requires NDK r29.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: NDK=/absolute/path/to/ndk build_android.sh OUT}
mkdir -p "$out"
cd "$out"
fetch() {
    curl -fsSL --retry 2 "$1" -o "$2"
    printf '%s  %s\n' "$3" "$2" | sha256sum -c -
}
fetch https://github.com/google-ai-edge/LiteRT/releases/download/v2.3.0/litert_cc_sdk.zip sdk.zip \
    44ebb188ae1a510f233639fa499928fdaaba46436a153a2dbfbb9d87d59728d2
fetch https://dl.google.com/android/maven2/com/google/ai/edge/litert/litert/2.3.0/litert-2.3.0.aar litert.aar \
    9508c6e9142646f0f2bc1fe68b3925fb470ee7ddd29114540339a04a8ab189dc
unzip -oq sdk.zip 'litert_cc_sdk/litert/c/*' 'litert_cc_sdk/litert/build_common/*'
sed -E 's/^#cmakedefine01 ([A-Z_]+)/#define \1 0/' litert_cc_sdk/litert/build_common/build_config.h.in \
    >litert_cc_sdk/litert/build_common/build_config.h
unzip -oqj litert.aar jni/arm64-v8a/libLiteRt.so
unzip -oq litert.aar LICENSE THIRD_PARTY_NOTICE.txt -d litert-notices
cxx=("${NDK:?set NDK}"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android28-clang++)
"${cxx[0]}" -std=c++17 -O2 -Wall -Werror -static-libstdc++ -I litert_cc_sdk \
    "$src/phone.cc" -L . -lLiteRt -o mirage

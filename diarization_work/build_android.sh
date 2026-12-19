#!/usr/bin/env bash
# Based on mirage_work/build_android.sh. Use LINUX_LIBS for a native CPU build.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?output directory}"
cd "$1"
fetch() {
    [[ -e "$2" ]] || curl -fsSL --retry 2 "$1" -o "$2"
    printf '%s  %s\n' "$3" "$2" | sha256sum -c -
}
fetch https://github.com/google-ai-edge/LiteRT/releases/download/v2.4.1/litert_cc_sdk.zip sdk.zip \
    80e0151c7787874f9c990757de74387d662141fe7a9e8e09bc1a7750297ff0b4
unzip -oq sdk.zip 'litert_cc_sdk/litert/c/*' 'litert_cc_sdk/litert/build_common/*'
sed -E 's/^#cmakedefine01 ([A-Z_]+)/#define \1 0/' litert_cc_sdk/litert/build_common/build_config.h.in \
    >litert_cc_sdk/litert/build_common/build_config.h
if [[ -n ${LINUX_LIBS:-} ]]; then
    cp "$LINUX_LIBS/libLiteRt.so" .
    fetch https://codeload.github.com/tensorflow/tensorflow/tar.gz/refs/tags/v2.14.0 tf.tar.gz \
        ce357fd0728f0d1b0831d1653f475591662ec5bca736a94ff789e6b1944df19f
    fetch https://codeload.github.com/google/flatbuffers/tar.gz/refs/tags/v23.5.26 flat.tar.gz \
        1cce06b17cddd896b6d73cc047e36a254fb8df4d7ea18a46acf16c4c0cd3f3f3
    fetch https://files.pythonhosted.org/packages/8f/a6/02d68cb62cd221589a0ff055073251d883936237c9c990e34a1d7cecd06f/tflite_runtime-2.14.0-cp311-cp311-manylinux2014_x86_64.whl tfl.zip \
        195ab752e7e57329a68e54dd3dd5439fad888b9bff1be0f0dc042a3237a90e4d
    unzip -oqj tfl.zip '*.so'
    tar xzf flat.tar.gz flatbuffers-23.5.26/include
    tar xzf tf.tar.gz --wildcards 'tensorflow-2.14.0/tensorflow/lite/*.h' 'tensorflow-2.14.0/tensorflow/compiler/mlir/lite/*.h'
    cxx=(g++ -isystem tensorflow-2.14.0 -isystem flatbuffers-23.5.26/include)
    extra=(-l:_pywrap_tensorflow_interpreter_wrapper.so -Wl,--no-as-needed -l:libpython3.12.so.1.0)
else
    base=https://dl.google.com/android/maven2/com/google/ai/edge/litert
    fetch "$base/litert/2.4.1/litert-2.4.1.aar" litert.aar \
        0d49ab9546289cba4fd3124fcb4fdec000b782735e666bed4941968e26e73373
    fetch "$base/litert-gpu/2.4.1/litert-gpu-2.4.1.aar" gpu.aar \
        6364a5376c5e5634730dd3b937fc15826e3942ef5ceb7587be2a8b4b06fe6481
    for f in litert gpu; do
        unzip -oqj "$f.aar" 'jni/arm64-v8a/*.so'
        unzip -oq "$f.aar" LICENSE THIRD_PARTY_NOTICE.txt -d "$f-notices"
    done
    compiler=("${NDK:?set NDK}"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android28-clang++)
    cxx=("${compiler[0]}" -static-libstdc++)
fi
"${cxx[@]}" -std=c++17 -O2 -Wall -Werror -I litert_cc_sdk "$src/phone.cc" -L . -lLiteRt "${extra[@]}" -o diarization

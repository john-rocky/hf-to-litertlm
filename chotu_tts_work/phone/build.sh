#!/usr/bin/env bash
# build.sh linux|android LITERT_SOURCE LITERT_LIB_DIR OUTPUT_DIR
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$2 libs=$3 out=$4
mkdir -p "$out/include/litert/build_common"
cfg=litert/build_common/build_config.h
if [[ -f $src/$cfg.in ]]; then
    sed -E 's/^#cmakedefine01 (.*)/#define \1 0/' "$src/$cfg.in" >"$out/include/$cfg"
else
    cp "$src/litert/build_common/config/build_config_gpu_npu.h" "$out/include/$cfg"
fi
case "$1" in
  linux) cxx=${CXX:-c++}; flags=(-pthread -ldl -lm) ;;
  android)
    bin="${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
    cxx="$bin/aarch64-linux-android28-clang++"
    flags=(-static-libstdc++ -llog -ldl -lm -Wl,-z,max-page-size=16384 -Wl,-s) ;;
  *) echo "expected linux or android" >&2; exit 2 ;;
esac
"$cxx" -std=c++17 -O2 -I"$out/include" -I"$src" "$here/stream.cc" -L"$libs" -lLiteRt "${flags[@]}" -o "$out/stream"

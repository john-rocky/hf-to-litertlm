#!/bin/sh
# SDK contains the v2.3.2 LiteRT headers and generated build_config.h.
set -eu
usage() { echo 'usage: build.sh linux|android OUTPUT' >&2; exit 2; }
[ "$#" = 2 ] || usage
case "$1" in
  android)
    : "${NDK:?Set NDK to the Android NDK root}"
    cxx=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++
    identifier=xnnpack
    set -- "$2" -static-libstdc++
    ;;
  linux)
    cxx=${CXX:-c++}
    identifier=${CPU_OPTIONS_ID:-cpu_options}
    set -- "$2" -pthread
    ;;
  *) usage ;;
esac
output=$1
shift
source_dir=$(dirname "$0")
exec "$cxx" -O2 -std=c++17 "$@" "-DCPU_OPTIONS_IDENTIFIER=\"$identifier\"" \
  -I "${SDK:?Set SDK to the LiteRT header root}" "$source_dir/once.cc" "$source_dir/lrt_path.cc" -ldl -o "$output"

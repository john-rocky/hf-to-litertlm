#!/usr/bin/env bash
# build.sh linux|android LITERT_CHECKOUT LIB_DIR OUTPUT_DIR [--check]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
common="$here/../../phonon_tts_work/phone"
src=$(realpath "$2")
libs=$(realpath "$3")
out=$(realpath -m "$4")
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/cargo-target}"
args=(--release --locked --manifest-path "$common/tokenizer/Cargo.toml")
case "$1" in
  linux)
    arch=linux_x86_64
    cxx=${CXX:-c++}
    rustlib="$CARGO_TARGET_DIR/release/libphonon_tokenizer.a"
    flags=(-pthread -ldl -lm)
    ;;
  android)
    arch=android_arm64
    bin="${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
    export CC_aarch64_linux_android="$bin/aarch64-linux-android26-clang"
    export AR_aarch64_linux_android="$bin/llvm-ar"
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
    cxx="$bin/aarch64-linux-android26-clang++"
    args+=(--target aarch64-linux-android)
    rustlib="$CARGO_TARGET_DIR/aarch64-linux-android/release/libphonon_tokenizer.a"
    flags=(-static-libstdc++ -llog -ldl -lm -Wl,-z,max-page-size=16384)
    ;;
  *) echo "expected linux or android" >&2; exit 2 ;;
esac
python3 - "$common/runtime.json" "$src" "$libs/libLiteRt.so" "$arch" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
manifest, src, lib, arch = sys.argv[1:]
pins = json.loads(Path(manifest).read_text())
if subprocess.check_output(["git","-C",src,"rev-parse","HEAD"],text=True).strip() != pins["revision"]:
    raise SystemExit("Wrong LiteRT checkout")
subprocess.run(["git","-C",src,"diff","--quiet","HEAD","--","litert/c","litert/build_common"],check=True)
if hashlib.sha256(Path(lib).read_bytes()).hexdigest()!=pins["files"][f"litert/prebuilt/{arch}/libLiteRt.so"]:
    raise SystemExit("Wrong LiteRT shared library")
PY
mkdir -p "$out/include/litert/build_common"
cp "$src/litert/build_common/config/build_config_gpu_npu.h" "$out/include/litert/build_common/build_config.h"
if [[ ${5-} == --check ]]; then
    "$cxx" -std=c++17 -O2 -s -I"$src" -I"$out/include" "$here/check.cc" \
        -L"$libs" -lLiteRt "${flags[@]}" -o "$out/voxcpm2-check"
    exit 0
fi
cargo build "${args[@]}"
"$cxx" -std=c++17 -O2 -s -I"$src" -I"$out/include" "$here/phone.cc" "$rustlib" \
    -L"$libs" -lLiteRt "${flags[@]}" -o "$out/voxcpm2"

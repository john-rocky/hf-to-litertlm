#!/usr/bin/env bash
# Usage: build.sh linux|android LITERT_SOURCE LITERT_LIB_DIR OUTPUT
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
platform=$1
src=$(realpath "$2")
libs=$(realpath "$3")
out=$(realpath -m "$4")
python3 - "$here/runtime.json" "$platform" "$src" "$libs/libLiteRt.so" <<'PYCODE'
import hashlib, json, subprocess, sys
from pathlib import Path
manifest, platform, source, library = sys.argv[1:]
pins = json.loads(Path(manifest).read_text())
revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
if revision != pins["revision"]:
    raise SystemExit(f"LiteRT headers require {pins['revision']}")
subprocess.run(["git", "-C", source, "diff", "--quiet", "HEAD", "--", "litert/c", "litert/build_common"], check=True)
arch = {"android": "android_arm64", "linux": "linux_x86_64"}[platform]
if hashlib.sha256(Path(library).read_bytes()).hexdigest() != pins["files"][f"litert/prebuilt/{arch}/libLiteRt.so"]:
    raise SystemExit("LiteRT shared library checksum differs from runtime.json")
PYCODE
mkdir -p "$out/include/litert/build_common"
cp "$src/litert/build_common/config/build_config_gpu_npu.h" "$out/include/litert/build_common/build_config.h"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/cargo-target}"
rust_args=(--manifest-path "$here/tokenizer/Cargo.toml" --release --locked)
flags=()
case "$platform" in
  linux)
    cxx=${CXX:-c++}
    rustlib="$CARGO_TARGET_DIR/release/libphonon_tokenizer.a"
    flags=(-pthread -ldl -lm)
    ;;
  android)
    bin="${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
    export CC_aarch64_linux_android="$bin/aarch64-linux-android26-clang"
    export AR_aarch64_linux_android="$bin/llvm-ar"
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
    cxx="$bin/aarch64-linux-android26-clang++"
    rust_args+=(--target aarch64-linux-android)
    rustlib="$CARGO_TARGET_DIR/aarch64-linux-android/release/libphonon_tokenizer.a"
    flags=(-static-libstdc++ -llog -ldl -lm -Wl,-z,max-page-size=16384)
    ;;
  *) echo "expected linux or android" >&2; exit 2 ;;
esac
cargo build "${rust_args[@]}"
"$cxx" -std=c++17 -O2 -s -I"$src" -I"$out/include" "$here/synthesize.cc" "$rustlib" \
    -L"$libs" -lLiteRt "${flags[@]}" -o "$out/phonon"

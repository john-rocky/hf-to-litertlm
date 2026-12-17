#!/usr/bin/env bash
# Build against the official LiteRT-LM v0.20.1 C API archive.
set -euo pipefail
if [[ $# != 3 || ( $1 != linux && $1 != android ) ]]; then
    echo "Usage: $0 linux|android litert_lm_c_api-1.1.0.zip OUTPUT_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$3
mkdir -p "$out"
sdk=$(mktemp -d)
trap 'rm -rf "$sdk"' EXIT
cc=${CC:-cc}
arch=linux_x86_64
flags=()
if [[ $1 == android ]]; then
    arch=android_arm64
    bin="${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
    cc="$bin/aarch64-linux-android28-clang"
    flags=(-Wl,-z,max-page-size=16384)
fi
python3 - "$2" "$arch" "$sdk" <<'PY'
import hashlib, sys, zipfile
archive, arch, sdk = sys.argv[1:]
with open(archive, "rb") as f:
    if hashlib.sha256(f.read()).hexdigest() != "0868ebc7862bd75dba0199458b03f6cf8daeffb64024ecaef29c763ab1a5157d":
        sys.exit("Expected the LiteRT-LM v0.20.1 C API archive")
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        if name.startswith("include/") or name == f"lib/{arch}/liblitert-lm.so":
            z.extract(name, sdk)
PY
cp "$sdk/lib/$arch/liblitert-lm.so" "$out/"
"$cc" -std=c11 '-DLITERT_LM_RELEASE="0.20.1"' -O2 -Wall -Wextra -Werror "$here/page.c" -I"$sdk/include" -L"$out" \
    -llitert-lm -Wl,-rpath,'$ORIGIN' "${flags[@]}" -o "$out/page"
python3 - "$here/page.c" "$out" "$arch" <<'PY'
import hashlib, json, pathlib, sys

source, out, arch = sys.argv[1:]
out = pathlib.Path(out)
files = [pathlib.Path(source), out / "page", out / "liblitert-lm.so"]
digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(out / "build.json").write_text(
    json.dumps(dict(version="0.20.1", arch=arch, sha256=digests), indent=2) + "\n", encoding="utf-8", newline="\n")
PY

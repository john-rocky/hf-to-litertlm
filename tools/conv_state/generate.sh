#!/usr/bin/env bash
# Generate both Python object APIs in a fresh directory.
set -euo pipefail
[ "$#" -eq 1 ] || { echo "usage: $0 DIR" >&2; exit 2; }
mkdir -p "$(dirname "$1")"
mkdir "$1"
cd "$1"
fetch() {
  curl -fsSL --retry 3 "$1" -o "$2"
  echo "$3  $2" | shasum -a 256 -c -
}
raw=https://raw.githubusercontent.com/google-ai-edge
fetch "$raw/LiteRT/8761012bb42439f0ac1df55f144d6ace47c2b35c/tflite/converter/schema/schema.fbs" \
  schema.fbs e4739320658d85923286a2dedf1dd0c77387170c470ad7da2f3c22082edd9c4f
fetch "$raw/LiteRT-LM/771b06e1a2c7f70a399a718599109facf37e38fd/schema/core/litertlm_header_schema.fbs" \
  header.fbs 365dc2116134d76e91f23cafe91b3a081176141ea908feda0d014b9d406e6c60
case "$(uname -sm)" in
  'Linux x86_64') asset=Linux.flatc.binary.g%2B%2B-13.zip
    sha=97dc397fd2ea57241a2419030299b66dc880ba0016abe6070dce3754b6ac44f9 ;;
  'Darwin arm64') asset=Mac.flatc.binary.zip
    sha=ab257bb0afb60c92548e725a3a70f7005bc78aff64d3e94f6687a0b10370b61c ;;
  *) echo 'Need Linux x86_64 or macOS arm64' >&2; exit 2 ;;
esac
fetch "https://github.com/google/flatbuffers/releases/download/v26.12.11/$asset" flatc.zip "$sha"
unzip -q flatc.zip flatc
[ "$(./flatc --version)" = 'flatc version 26.12.11' ]
./flatc --python --gen-object-api schema.fbs header.fbs

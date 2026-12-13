#!/usr/bin/env bash
# assemble_ship.sh ROOT -- gathers the exported files into ROOT/ship, writes ROOT/ship/SHA256SUMS and
# compares it with SHA256SUMS.published (the sums of the files in litert-community/Irodori-TTS-v5-Small).
set -euo pipefail
ROOT="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$ROOT/work/out"
SHIP="$ROOT/ship"
rm -rf "$SHIP"
mkdir -p "$SHIP/tokenizer"
for part in text_encoder caption_encoder speaker_encoder duration_predictor dacvae_decoder_250 dacvae_encoder; do
    cp "$OUT/fp16/$part.tflite" "$SHIP/$part.tflite"
done
cp "$OUT/dit/fp16/dit_velocity.tflite" "$SHIP/dit_velocity.tflite"
cp "$OUT/graphs/duration_layout.npz" "$SHIP/duration_layout.npz"
cp "$OUT/tokenizer/tokenizer.json" "$OUT/tokenizer/tokenizer_config.json" "$SHIP/tokenizer/"
cp "$HERE/irodori_tts_litert.py" "$SHIP/irodori_tts_litert.py"
cp "$ROOT/src/LICENSE" "$SHIP/LICENSE"
(cd "$SHIP" && sha256sum caption_encoder.tflite dacvae_decoder_250.tflite dacvae_encoder.tflite \
    dit_velocity.tflite duration_predictor.tflite speaker_encoder.tflite text_encoder.tflite \
    duration_layout.npz tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
    irodori_tts_litert.py LICENSE > SHA256SUMS)
echo "### CMD: sha256sum -c SHA256SUMS.published (in $SHIP)"
cd "$SHIP"
cp "$HERE/SHA256SUMS.published" "$ROOT/SHA256SUMS.published"
sha256sum -c "$ROOT/SHA256SUMS.published"

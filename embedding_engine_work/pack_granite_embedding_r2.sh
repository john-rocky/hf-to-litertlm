#!/bin/bash
# Pack the split granite artifacts into an EmbeddingEngine bundle (litert-lm-builder >= 0.17.0).
#   granite_embed_work/engine/pack_bundle.sh <out_dir> <embedder.tflite> <encoder.tflite> <tokenizer.json> <bundle.litertlm> [textproto]
set -euo pipefail
OUT=$1; EMB=$2; ENC=$3; TOK=$4; BUNDLE=$5; TP=${6:-}
PY=${BUILDER_PY:-python}   # a venv with litert-lm-builder >= 0.17.0
inline=$("$PY" "$(dirname "$0")/../scripts/inline_weights.py" output "$PY" -m litert_lm_builder.litertlm_builder_cli)
"$PY" - "$inline" <<'PYV'
import importlib.metadata as m, re, sys
v = m.version("litert-lm-builder")
t = tuple(int(re.match(r"\d*", p).group() or 0) for p in v.split(".")[:3])
if t < (0, 17, 0) or (t >= (0, 19, 2) and not sys.argv[1]):
    sys.exit(f"litert-lm-builder {v}: need >= 0.17.0 with inline weight support")
PYV
if [ -z "$TP" ]; then
  TP=$OUT/embedding_metadata.textproto
  # CLS pooling reads position 0, which the HF tokenizer fills with <bos> (id 2,
  # add_bos_token: true). Declare it so the engine's insert_special_tokens can
  # prepend it when the bundled tokenizer does not.
  cat > "$TP" <<'TXT'
embedding_model_type { generic_model {} }
bos_token { token_ids { ids: 2 } }
TXT
fi
rm -f "$BUNDLE"
"$PY" -m litert_lm_builder.litertlm_builder_cli \
  embedding_metadata --path "$TP" \
  tflite_model --path "$EMB" --model_type embedder \
  tflite_model --path "$ENC" --model_type text_encoder \
  hf_tokenizer --path "$TOK" \
  output --path "$BUNDLE" ${inline:+"$inline"}
ls -la "$BUNDLE"

#!/bin/bash
# LFM2.5-Embedding-350M -> EmbeddingEngine bundle. CLS = position 0 = <|startoftext|> (id 1),
# which the HF tokenizer's post-processor prepends and the runtime's tokenizer does NOT — so
# declare it as bos and let the engine's insert_special_tokens (default true) add it.
set -euo pipefail
OUT=$1; EMB=$2; ENC=$3; TOK=$4; BUNDLE=$5
PY=${BUILDER_PY:-python}   # a venv with litert-lm-builder >= 0.17.0
inline=$("$PY" "$(dirname "$0")/../scripts/inline_weights.py" output "$PY" -m litert_lm_builder.litertlm_builder_cli)
"$PY" - "$inline" <<'PYV'
import importlib.metadata as m, re, sys
v = m.version("litert-lm-builder")
t = tuple(int(re.match(r"\d*", p).group() or 0) for p in v.split(".")[:3])
if t < (0, 17, 0) or (t >= (0, 19, 2) and not sys.argv[1]):
    sys.exit(f"litert-lm-builder {v}: need >= 0.17.0 with inline weight support")
PYV
TP=$OUT/embedding_metadata.textproto
printf 'embedding_model_type { generic_model {} }\nbos_token { token_ids { ids: 1 } }\n' > "$TP"
rm -f "$BUNDLE"
"$PY" -m litert_lm_builder.litertlm_builder_cli \
  embedding_metadata --path "$TP" \
  tflite_model --path "$EMB" --model_type embedder \
  tflite_model --path "$ENC" --model_type text_encoder \
  hf_tokenizer --path "$TOK" \
  output --path "$BUNDLE" ${inline:+"$inline"}
ls -la "$BUNDLE"

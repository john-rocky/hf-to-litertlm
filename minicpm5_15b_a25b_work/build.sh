#!/bin/bash
# build.sh WORK_DIR OUT.litertlm [IDS_FROM]
# The GPU file of MiniCPM5-15B-A2.5B from the author's LiteRT-LM file, without a re-export: the weights, the tokenizer
# and the embedder keep their bytes; the prefill / decode graph and one metadata field change.
#   1. the author's file at a fixed revision, checked by sha256
#   2. the tf_lite_prefill_decode section as a .tflite (extract_section.py)
#   3. the KV cache cut from 4,096 to 2,048 entries (cache_variant.py through gpu_graph_moe.py)
#   4. the KV composites odml.cache_update and odml.runtime_bmm (gpu_graph_retrofit.py)
#   5. a prefill_1024 signature copied from prefill_128 (prefill_bucket_clone.py through gpu_graph_moe.py)
#   6. the new graph packed in place of the old section (litertlm_section_swap.py)
#   6b. with INT4_GROUPS: those FCs as int4 blocks of 32 with fp16 scales, quantized from the bf16 checkpoint
#      (int4_fc_quant.py, then int4_fc_write.py over a copy of step 6's file); INT4_ATTN_LAYERS=A-B[,C-D] keeps the attention
#      FCs of the other layers int8
#   7. odml.rope and odml.sdpa_transposed (graph_forms.py), written in place over a copy of the file before it
#   8. max_num_tokens 4096 -> 2048 in its LlmMetadata (the litert-lm CLI's unpack and pack of step 7's file; step 3 cut the
#      KV cache to 2,048 entries). Last, so the header the CLI writes (one sha256 item per section) describes the final
#      bytes; header_hashes.py stops the build when a sha256 item in the header differs from its section's bytes. The
#      pack runs with SOURCE_DATE_EPOCH unset, so every build gets a new uuid and creation time. The author's metadata
#      carries a tool_call_config; an unpack and pack with the litert-lm 0.18.0 CLI lost it without an error, so the step
#      stops when it is missing. The step ran with the CLI of requirements-cli.txt
# OUT must not exist yet: run from a script without --allow-overwrite, the CLI's pack does not overwrite an existing file
# and returns without an error.
# IDS_FROM: a .litertlm, or its first 64 KiB, whose uuid and creation_timestamp step 6 writes (the builder writes new
# ones otherwise); step 8's pack writes a new header, so IDS_FROM decides the whole-file sha256 only with SKIP_META=1.
# PY: the Python with requirements.txt installed. LITERT_LM: the litert-lm CLI of requirements-cli.txt
# (litert-lm-nightly 0.21.0.dev20261203). SKIP_META=1 leaves out step 8 (the file then keeps max_num_tokens 4096).
# INT4_GROUPS: a comma list of attn, lm_head, shared, dense0 (the published file is built without it); the checkpoint
# (openbmb/MiniCPM5-15B-A2.5B at BF16_REV, about 30 GB) is downloaded into WORK_DIR/bf16 for it.
# Needs about 50 GB free in WORK_DIR (80 GB with INT4_GROUPS); each intermediate is deleted once the next step has read it.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
T=$HERE/../tools/gpu_graph
W=${1:?WORK_DIR}; OUT=${2:?OUT.litertlm}; IDS=${3:-}
[ ! -e "$OUT" ] || { echo "$OUT exists: remove it or name another output" >&2; exit 2; }
PY=${PY:-python3}
LITERT_LM=${LITERT_LM:-litert-lm}
REPO=openbmb/MiniCPM5-15B-A2.5B-LiteRT
REV=45c328c9800281b7d342430ef6d97326d99df559
NAME=sparse_mixed/minicpm5-sparse_mixed.litertlm
SHA=8f460a005b4e335bbced99aface5d72a4245100d5074050e0ce7f603e6aa0fed
mkdir -p "$W/reports"
AUTHOR=$W/author/$NAME
if [ ! -f "$AUTHOR" ]; then
  "$PY" -c "from huggingface_hub import hf_hub_download as d; d('$REPO', '$NAME', revision='$REV', local_dir='$W/author')"
fi
echo "$SHA  $AUTHOR" | sha256sum -c -
"$PY" -I -B "$HERE/extract_section.py" "$AUTHOR" tf_lite_prefill_decode "$W/author_pd.tflite" | tee "$W/reports/extract.json"
"$PY" -I -B "$HERE/gpu_graph_moe.py" cache "$W/author_pd.tflite" "$W/c2048_pd.tflite" --cache 2048 \
  --report "$W/reports/cache.json"
rm -f "$W/author_pd.tflite"
"$PY" -I -B "$T/gpu_graph_retrofit.py" "$W/c2048_pd.tflite" "$W/kv_pd.tflite" --mask add_bcast --decomp exporter \
  --report "$W/reports/retrofit.json"
rm -f "$W/c2048_pd.tflite"
"$PY" -I -B "$HERE/gpu_graph_moe.py" clone tflite "$W/kv_pd.tflite" "$W/kv1024_pd.tflite" --lengths 1024 \
  --source prefill_128 --report "$W/reports/clone.json"
rm -f "$W/kv_pd.tflite"
"$PY" -I -B "$T/litertlm_section_swap.py" "$AUTHOR" "$W/kv1024.litertlm" \
  --section "tf_lite_prefill_decode=$W/kv1024_pd.tflite" ${IDS:+--ids-from "$IDS"} --json "$W/reports/swap.json"
rm -f "$W/kv1024_pd.tflite"
G=$W/kv1024.litertlm
if [ -n "${INT4_GROUPS:-}" ]; then
  BF16_REV=7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6
  [ -f "$W/bf16/config.json" ] || "$PY" -c "from huggingface_hub import snapshot_download as d; d('openbmb/MiniCPM5-15B-A2.5B', revision='$BF16_REV', local_dir='$W/bf16')"
  # every group is quantized (each FC on its own, so the bytes do not depend on the list); only INT4_GROUPS is written
  [ -f "$W/q4/map.json" ] || "$PY" -I -B "$HERE/int4_fc_quant.py" "$AUTHOR" "$W/bf16" "$W/q4" \
    --groups attn,lm_head,shared,dense0 > "$W/reports/int4_quant.log" 2>&1
  "$PY" -I -B "$HERE/int4_fc_write.py" "$W/kv1024.litertlm" "$W/kv1024_int4.litertlm" "$W/q4" --groups "$INT4_GROUPS" \
    ${INT4_ATTN_LAYERS:+--attn-layers "$INT4_ATTN_LAYERS"} --report "$W/reports/int4_write.json"
  rm -f "$W/kv1024.litertlm"
  G=$W/kv1024_int4.litertlm
fi
if [ "${SKIP_META:-0}" = 1 ]; then F=$OUT; else F=$W/gpu_4096.litertlm; fi
"$PY" -I -B "$HERE/graph_forms.py" "$G" "$F" --kinds rope,sdpa --theta 5000000 \
  --report "$W/reports/graph_forms.json"
rm -f "$G"
if [ "${SKIP_META:-0}" != 1 ]; then
  # the grep counts and the diffs below are the checks (the CLI's exit status is not relied on)
  rm -rf "$W/meta" "$W/meta_chk"
  "$LITERT_LM" unpack "$F" --output-dir "$W/meta" --chat-template "$W/meta.jinja"
  [ "$(grep -c '^max_num_tokens: 4096$' "$W/meta/LlmMetadataProto.pbtext")" = 1 ]
  [ "$(grep -c '^tool_call_config {$' "$W/meta/LlmMetadataProto.pbtext")" = 1 ]
  cp "$W/meta/LlmMetadataProto.pbtext" "$W/reports/LlmMetadataProto.before.pbtext"
  sed -i.bak 's/^max_num_tokens: 4096$/max_num_tokens: 2048/' "$W/meta/LlmMetadataProto.pbtext"
  rm -f "$W/meta/LlmMetadataProto.pbtext.bak"
  [ "$(grep -c '^max_num_tokens: 2048$' "$W/meta/LlmMetadataProto.pbtext")" = 1 ]
  env -u SOURCE_DATE_EPOCH "$LITERT_LM" pack "$W/meta" --output "$OUT" --weights-in-model-graph true
  [ -f "$OUT" ]
  "$LITERT_LM" unpack "$OUT" --output-dir "$W/meta_chk" --chat-template "$W/meta_chk.jinja"
  diff "$W/meta_chk.jinja" "$W/meta.jinja"
  diff -r -x LlmMetadataProto.pbtext -x model.toml "$W/meta" "$W/meta_chk"
  diff "$W/reports/LlmMetadataProto.before.pbtext" "$W/meta_chk/LlmMetadataProto.pbtext" \
    > "$W/reports/LlmMetadataProto.diff" || true
  cat "$W/reports/LlmMetadataProto.diff"
  [ "$(grep -c '^[<>]' "$W/reports/LlmMetadataProto.diff")" = 2 ]
  [ "$(grep -c '^tool_call_config {$' "$W/meta_chk/LlmMetadataProto.pbtext")" = 1 ]
  rm -rf "$W/meta" "$W/meta_chk"
  "$PY" -I -B "$HERE/../scripts/section_identity.py" "$F" "$OUT" | tee "$W/reports/section_identity.txt"
  "$PY" -I -B "$HERE/header_hashes.py" "$OUT" | tee "$W/reports/header_hashes.txt"
  rm -f "$F"
fi
sha256sum "$OUT"

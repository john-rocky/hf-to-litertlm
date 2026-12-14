#!/usr/bin/env bash
# convert_bolt_e4b.sh OUTDIR [STEP...] - nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (pinned 49843eed8db1f1c616c47af75cfd36e07aec0667,
# OpenMDW-1.1; post-trained by NVIDIA from google/gemma-4-E4B-it) -> the int4 file of
# litert-community/NVIDIA-Nemotron-3.5-Bolt-E4B, text only, a 2,048-token KV cache:
#   OUTDIR/NVIDIA-Nemotron-3.5-Bolt-E4B_int4.litertlm  GPU composites (odml.cache_update, odml.runtime_bmm), prefill
#                                                      signatures of 128, 512 and 1024 tokens
# Steps (in order; a finished step leaves OUTDIR/.done/<step> and is skipped on a re-run; name steps to run only those):
#   fetch     the files the export reads, curl into OUTDIR/hf_cache (dory_work/fetch_pinned.sh), checked against the Hub's
#             record of the commit (dory_work/verify_pinned.py: sha256 for LFS files, git blob sha1 for the others). With
#             MODEL_DIR set to a local copy of the revision, its files are linked into OUTDIR/hf_cache instead and checked
#             the same way, and the export reads MODEL_DIR
#   shim      a stub `tensorflow` package in OUTDIR/tfstub: litert-torch at 0a81bf6f imports
#             tensorflow.lite.python.schema_py_generated (model_ext/bonsai_flux2); the stub re-exports ai_edge_litert's
#             schema module under that name (a full TensorFlow install clashes with litert-converter at process start)
#   int4      export_clamped_hf.py = litert-torch's export_hf with the int4 block scales floored at 2^-14; recipe
#             recipe_int4_b32_emb4cw.json (int4 blockwise-32 min-max FULLY_CONNECTED weights, int4 channelwise embedding
#             tables); prefill 128 / 512 / 1024, cache 2048, embedder externalized, no vision or audio encoder,
#             --use_rope_composite=True, lightweight conversion (RESOURCE_CONSTANT_NUMEL_THRESHOLD=30000000), and
#             --apply_gpu_composites=True with the GPU options that flag would also turn on passed False
#   sections  sha256 of every section of the file (sections.py)
# Interpreter (env, required):
#   PY = Python 3.12 with litert-torch 0.10.0 installed editable from a checkout at
#        0a81bf6f3243a6f7c846d05d62afeff4008f2542, torch 2.12.0, transformers 5.19.0, ai-edge-quantizer-nightly
#        0.10.0.dev20261013, ai-edge-litert-nightly 2.4.0.dev20261011, litert-converter 0.5.0, litert-lm-builder 0.18.0
# Memory: an export peaked at 74.1-74.3 GB footprint and 84-87 GB resident on a 128 GB Mac; run one export at a time.
REPO=nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
REV=49843eed8db1f1c616c47af75cfd36e07aec0667
NAME=NVIDIA-Nemotron-3.5-Bolt-E4B
source "$(dirname "$0")/convert_bolt_common.sh"

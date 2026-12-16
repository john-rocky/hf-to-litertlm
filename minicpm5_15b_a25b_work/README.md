# MiniCPM5-15B-A2.5B on LiteRT-LM's GPU: OpenBMB's LiteRT-LM file with a new graph, the weights unchanged by default

[openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) is a mixture-of-experts model, and OpenBMB publishes its own LiteRT-LM file of it: `sparse_mixed/minicpm5-sparse_mixed.litertlm` in [openbmb/MiniCPM5-15B-A2.5B-LiteRT](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-LiteRT). `build.sh` makes `MiniCPM5-15B-A2.5B_gpu.litertlm` from that file without exporting the model again. Run with the commands under Run below, it keeps the bytes of every weight, the tokenizer and the embedder, changes the prefill / decode graph and one LlmMetadata field, and writes the container header anew. On 2026-12-09 (UTC), those commands wrote a file whose four sections each had the same sha256 as those of the file of that name in [mlboydaisuke/MiniCPM5-15B-A2.5B-GPU-LiteRT](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-GPU-LiteRT); the whole-file sha256 differed, as explained under Run. Running the file and its checks: [the model card](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-GPU-LiteRT).

## Steps

1. OpenBMB's file at revision `45c328c9`, downloaded into `WORK` unless it is there, and checked by sha256.
2. The `tf_lite_prefill_decode` section copied out as a `.tflite`.
3. The KV cache cut from 4,096 to 2,048 entries.
4. The KV cache update and the attention matmuls rewritten as LiteRT-LM's GPU composite ops `odml.cache_update` and `odml.runtime_bmm` (`../tools/gpu_graph/gpu_graph_retrofit.py`).
5. A `prefill_1024` signature copied from `prefill_128`.
6. The new graph packed in place of the old section (`../tools/gpu_graph/litertlm_section_swap.py`).
7. Each matching rotate-half chain of q and k rewritten as an `odml.rope` composite, and each matching attention core, its two `odml.runtime_bmm` included, as one `odml.sdpa_transposed`.
8. `max_num_tokens` 4096 → 2048 in the LlmMetadata, with the litert-lm CLI's unpack and pack of step 7's file. It runs last, so the sha256 entry the CLI writes into the header for each section describes the final bytes.

## Run

`build.sh` was checked on Linux x86_64 ([`../REPRODUCE.md`](../REPRODUCE.md)) and calls `sha256sum`. From the repository root, with Python 3.12 and about 50 GB free for `WORK` (build.sh's estimate):

```bash
python3.12 -m venv venv && venv/bin/pip install -r minicpm5_15b_a25b_work/requirements.txt
python3.12 -m venv venv-cli && venv-cli/bin/pip install -r minicpm5_15b_a25b_work/requirements-cli.txt
PY=$PWD/venv/bin/python LITERT_LM=$PWD/venv-cli/bin/litert-lm \
  bash minicpm5_15b_a25b_work/build.sh WORK MiniCPM5-15B-A2.5B_gpu.litertlm
```

`build.sh` prints the sha256 of the file it wrote, and it stops at the start if the output file already exists. Step 8's pack writes a random uuid and the current time into the header, so compare two builds that ran step 8 by their sections. From the repository root, run `venv/bin/python scripts/section_identity.py A B`. It pairs the sections of `A` and `B` in the order of each header's section table; for each pair it prints the type of `A`'s section, the two sizes and `SAME` or `DIFF` (`SAME` means the same type, size and content sha256; the header is not compared). It then prints `metadata-only: True` and exits 0 when every pair whose `A` section is not LlmMetadataProto is `SAME`, which includes the case where all pairs are `SAME`; otherwise it prints `metadata-only: False` and exits 1. When the two files have different numbers of sections, it prints one `<section count>` row with the two counts and `DIFF` instead, then `metadata-only: False`, and exits 1. `PY` and `LITERT_LM` default to `python3` and `litert-lm`. Options:

- A third argument, a `.litertlm` or its first bytes through the end of its header: step 6 writes that file's uuid and creation time into the header; step 8 replaces them, so they reach the output only with `SKIP_META=1`.
- `SKIP_META=1` leaves out step 8 and its checks: the file then declares `max_num_tokens` 4096 while its KV cache holds 2,048 entries, so pass `max_num_tokens=2048` to `litert_lm.Engine`.
- `INT4_GROUPS`, a comma list of `attn`, `lm_head`, `shared` and `dense0`, adds an optional int4 step between steps 6 and 7; `INT4_ATTN_LAYERS=A-B[,C-D]` limits `attn` to those layers. It downloads the BF16 checkpoint (about 30 GB) into `WORK/bf16` unless `WORK/bf16/config.json` resolves to a regular file, and needs about 80 GB free (build.sh's estimates). `MiniCPM5-15B-A2.5B_gpu.litertlm` in the model repository is built without it. `MiniCPM5-15B-A2.5B_gpu_int4-fc.litertlm`, the second file for that repository, is built with `INT4_GROUPS=attn,lm_head,shared,dense0 INT4_ATTN_LAYERS=0-6,14-27`.

## Files

| file | what it does |
|---|---|
| `build.sh` | runs the steps above with `set -e`: a failed check stops it. |
| `extract_section.py` | step 2: copies the TFLiteModel section with a given `model_type` out of a `.litertlm` and stops unless the sha256 of the bytes it copied equals the section's. |
| `gpu_graph_moe.py` | steps 3 and 5: runs `../tools/gpu_graph/cache_variant.py` or `prefill_bucket_clone.py` with what this graph needs and those tools do not handle: the MoE layers' `TOPK_V2`, `ONE_HOT` and custom `moe` ops in the length propagation and, for the cache, composites whose inputs never carry the cache length (in this graph, OpenBMB's `odml.rms_norm`). It changes their rules in memory when it loads them; the tool files stay unchanged. |
| `rope_composite.py` | the `odml.rope` pass of step 7: each matching rotate-half chain of q and k becomes one composite whose decomposition is a copy of the old ops and their constants. |
| `graph_forms.py` | step 7: runs the `odml.rope` pass and rewrites each matching attention core as one `odml.sdpa_transposed`; it writes graph structure only, and every weight keeps its bytes. |
| `header_hashes.py` | step 8: for every section whose header entries carry a sha256, compares it with the sha256 of the section's bytes; it prints one line per section (a section without a sha256 entry is printed as such and does not stop it) and exits 1 when one differs. |
| `int4_fc_quant.py` | optional int4 step: matches the int8 fully connected weights of OpenBMB's file to the BF16 checkpoint's tensors and quantizes the fully connected weights of all four groups (`attn`, `lm_head`, `shared`, `dense0`) to int4 blocks of 32 with fp16 scales, whichever groups `INT4_GROUPS` names. |
| `int4_fc_write.py` | optional int4 step: writes the int4 weights of the groups `INT4_GROUPS` names into a copy of step 6's file, each at its old weight's offset. |
| `requirements.txt` | the Python 3.12 environment `build.sh` ran in (`PY`). |
| `requirements-cli.txt` | the environment of step 8's litert-lm CLI (`LITERT_LM`), litert-lm-nightly 0.21.0.dev20261203. |

## What it checks

- Steps 3 and 4 check that the weight bytes of their output equal their input's, and stop when they differ.
- Step 5: in each op output the length propagation reaches, the dimension that holds the length must match the stored shape at 128 tokens, and the whole output shape must match the stored one where the op's rule computes it; the new signature shares the weight buffers of `prefill_128`.
- Step 6: every section of the new file is hashed; the tokenizer, the embedder and the metadata must equal the input's, and the graph section the new `.tflite`.
- Step 7: before writing, the graph's inverse frequencies must be within a relative 1e-6 of 1 / θ^(2i/d) rounded to float32, for `--theta 5000000`, the θ the `odml.rope` attributes carry. After writing, it reads the file back and renames it into place only when all its checks pass, among them: the size, the section table and every byte outside the rewritten graph structure equal the input's, every old buffer still has the same bytes, each signature has as many `odml.sdpa_transposed` as were rewritten and at least as many `odml.rope`, and every `odml.rope` position input has rank 2, 3 or 4.
- Step 8 checks what the CLI wrote, because the CLI's pack can print an error and return normally; a nonzero exit status stops the build as well. Before the edit, the unpacked metadata must hold `max_num_tokens: 4096` and a `tool_call_config`. After the pack, the output file must exist, a second unpack must give the same chat template and the same files apart from the metadata and `model.toml`, the metadata's diff against its state before the edit must have exactly two lines marked `<` or `>` (in the builds of the two files, `max_num_tokens: 4096` out and `max_num_tokens: 2048` in), and the `tool_call_config` must still be there. Then `../scripts/section_identity.py` must find the same number of sections in step 7's file and the output, and every section other than LlmMetadataProto the same; `header_hashes.py` then stops the build when a sha256 entry in the header differs from its section's bytes. An unpack and pack with the litert-lm 0.18.0 CLI lost OpenBMB's `tool_call_config` without an error, so the step stops when it is missing.

How the two files were built: [`../REPRODUCE.md`](../REPRODUCE.md).

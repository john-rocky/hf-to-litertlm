# Granite 4.2 30B and K2 Horizon 0.9B for LiteRT-LM

This folder rebuilds two published files from the original checkpoints, with one command each. Both rebuilds ended with the same bytes as the published files. Only the header, the first 16,384 bytes, is taken from the published file. The build exports the full graph with the weights of one layer, then quantizes the real weights shard by shard and writes them into the container.

| Build choice | Checkpoint | Published file |
|---|---|---|
| `granite` | [ibm-granite/granite-4.2-30b at `9e668ce1`](https://huggingface.co/ibm-granite/granite-4.2-30b/tree/9e668ce1c538387ef24d3644e9b0606647762636) | `granite-4.2-30b_mixed_int4.litertlm` on [Hugging Face](https://huggingface.co/litert-community/granite-4.2-30b) |
| `k2xs` | [IFM/K2-Horizon-0.9B at `d667db32`](https://huggingface.co/IFM/K2-Horizon-0.9B/tree/d667db32e733f611f7451679bda97bbd1baa710f) | `K2-Horizon-0.9B_int8.litertlm` on [Hugging Face](https://huggingface.co/litert-community/K2-Horizon-0.9B) |

Both checkpoints use Apache 2.0. Both files take text and hold 4,096 tokens for input, thought and answer together.

## Build from a fresh clone

Use Linux x86-64 with Git, uv and the Linux `flock`, `fallocate` and coreutils commands. Use an ext4 or XFS work filesystem that supports `fallocate --insert-range` with 4 KiB alignment. The toolchain comes from the repository's [lock file](../uv.lock). It includes litert-torch 0.11.1, litert-converter 0.6.0 and litert-quantizer 0.12.0. The downloads use anonymous access.

- Disk space and memory. The Granite build used up to 50 GB of disk space and 46 GB of memory. The K2 build used up to 15.4 GB and 5.1 GB. The disk figures include the clone, its Python environment and uv's download cache. The memory figures are those of the largest process.
- Downloads. The build reads the weights in three passes and downloads the shards it needs anew for each: about 128 GB in all for Granite and 6.5 GB for K2.
- Build time. On a Linux server with two Intel Xeon E5-2620 v2 processors (12 cores) the Granite build took 4 hours 23 minutes and the K2 build 18 minutes, the checkpoint download included. Take the times as a rough guide.

The K2 export runs Python code from the pinned checkpoint repository.

```bash
git clone https://github.com/john-rocky/hf-to-litertlm.git
cd hf-to-litertlm
uv sync --frozen --python 3.12
cd dense_30b_work

# Try each model with three layers and 512 token embeddings.
TINY=1 bash build.sh k2xs work-tiny-k2xs
TINY=1 bash build.sh granite work-tiny-granite

# Rebuild the published files.
bash build.sh k2xs work-k2xs
bash build.sh granite work-granite
```

A finished work folder holds the `.litertlm` file and a `.litertlm.audit.json` report. Use a separate work folder for each model and mode. To resume an interrupted build, repeat the same command with the same folder.

The full build prints the file's SHA-256 and compares it with the published one, which `verify.py` holds. A rebuilt file never matches by itself: its header holds a random ID and the build time. The check therefore requests the published file's header from the Hub. You can instead set `PUBLISHED_FILE` to the path of a download you already have. Everything after the header is built on your machine. The script applies that header only if the resulting SHA-256 matches the published value. A mismatch leaves the built file and audit report available and returns an error.

## How the models differ

- **Granite 4.2 30B.** The layers use int4 with a scale per 32 weights. The token table and output head use int8 with one scale per token. Prefill takes embeddings and decode takes token IDs. One rewrite combines the split, rotation and scaling of the attention projection in decode. Another splits the gate, up and down projections in prefill and decode. The Granite trial skips this split because its matrices are smaller.
- **K2 Horizon 0.9B.** The linear weights use int8 per output channel, the token table int8 with one scale per token. Prefill and decode take token IDs. The decode rewrite uses the YaRN cosine and sine tables to rotate the query and key. Each thinking effort has its own channel. The template retains earlier thoughts in a chat.
- **Sampling.** Granite uses top-k 50, top-p 0.95 and temperature 1.0. K2 uses top-k 64, top-p 0.95 and temperature 0.6. The packer writes these values into the file.
- **Runtime.** Use LiteRT-LM 0.21.0, the version used on both model pages. The files declare minimum versions of 0.20.0 for Granite and 0.19.0 for K2. Granite supports turning thinking off. K2 offers three thinking efforts.

Each int8 scale comes from the largest absolute weight it covers. OCTAV estimates the clipping range for int4 weights. The norms stay in float32. The build uses no calibration data.

## Files

| File | Purpose |
|---|---|
| `build.sh` | Runs the build and checks the result. |
| `common.py`, `fetch.py`, `source.py` | Define the pinned checkpoints and shapes. Download and check files and read shards. |
| `f32copy.py`, `export.py`, `lean.py`, `tied.py` | Build and export the shared float32 graph. |
| `granite_ext.py`, `granite_t.py`, `k2_ext.py`, `rotary.py` | Implement each model's export operations. |
| `policy.py`, `policy_block.py`, [`quantizer_compat.py`](../scripts/quantizer_compat.py) | Set the quantizer and its options. |
| `quant.py`, `quant_layers.py` | Quantize the graph and each checkpoint layer. |
| `pack.py`, `fill.py`, `once.py` | Write the container with each layer's real weights. |
| `meta.py` | Set the prompt, stop tokens, sampler, thought channels and tool-call format. |
| `granite30.jinja`, `granite42_think.jinja` | Supply Granite's runtime template (IBM's, changed; Apache 2.0) and its export template. |
| `k2h09.jinja`, `k2_template.py` | Supply K2's runtime template (IFM's, changed; Apache 2.0) and adapt a checkpoint template. |
| [`decode_form.py`](../tools/gpu_graph/decode_form.py), `table_form.py`, `halves_form.py` | Rewrite the graphs in the packed file. |
| `audit.py`, `lmfile.py`, `positions.py` | Check section digests, tokenizer, weights and position handling. |
| `verify.py` | Check the published size and whole-file SHA-256. |
| `tiny.py`, `mkl_warm.py` | Make the random checkpoint and initialize vector math. |
| `tiny_reply.py` | Test a short reply from the random checkpoint with LiteRT-LM 0.21.0. |

## Adapt it to another checkpoint

Start with a checkpoint of one of these architectures. Update the repository, revision and dimensions in `common.py`. Review the template, stop IDs and sampler in `meta.py`. To adapt K2's template, run `k2_template.py` with the checkpoint's template and an output path, then name the new file in `meta.py`. The last steps of `build.sh` fit these two models only: `halves_form.py` takes Granite 4.2 30B's matrix sizes and `table_form.py` K2 0.9B's YaRN tables. For another model, change or remove those steps first. The published hashes in `verify.py` apply to the two files above.

## What ran

The trial uses random weights with the real tokenizer. Its token table has only 512 entries, too few for a normal chat. `tiny_reply.py` picks an input that fits and asks for a short reply. The reply is random text and only shows that the runtime can load the file and generate.

```bash
uv venv --python 3.12 runtime
uv pip install --python runtime/bin/python litert-lm==0.21.0
runtime/bin/python -B tiny_reply.py work-tiny-k2xs/tiny-K2-Horizon-0.9B_int8.litertlm
runtime/bin/python -B tiny_reply.py work-tiny-granite/tiny-granite-4.2-30b_mixed_int4.litertlm
```

On December 24, 2026 all four builds ran in fresh clones of this repository. Both full builds ended with the published file, byte for byte, its header taken from the Hub as described above. Both trial files gave a short reply with LiteRT-LM 0.21.0 on a CPU.

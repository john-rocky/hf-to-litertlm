# Fewer GPU operations per token in a finished file: `decode_form.py`

[`tools/gpu_graph/decode_form.py`](../tools/gpu_graph/decode_form.py) changes the decode graph of a `.litertlm` file so that the GPU runs fewer operations for each new token. The weights stay as they are, and nothing is exported again. It was written for two files with int8 weights:

| File | Operations in `decode`, before | after |
|---|---:|---:|
| Granite 4.2 8B, 40 layers | 894 | 534 |
| K2 Horizon 7B, 36 layers | 989 | 628 |

Fewer operations is not yet a speed. Time the file on your GPU before and after the change; `--back` undoes it.

## Use it

The script is one file and needs four packages. They have wheels for Python 3.10 to 3.14 on Apple silicon Macs, Linux and Windows. The script was run on Linux and on a Mac; on Windows it was not tried.

```sh
curl -LO https://raw.githubusercontent.com/john-rocky/hf-to-litertlm/main/tools/gpu_graph/decode_form.py
pip install numpy flatbuffers ai-edge-litert==2.4.1 litert-lm-builder==0.20.1
```

`--check` says what the script would change and writes nothing:

```sh
python decode_form.py model.litertlm --check
```

`--keep` changes the file in place and keeps the old graph:

```sh
python decode_form.py model.litertlm --keep old.graph
```

`--back` puts the old graph back:

```sh
python decode_form.py model.litertlm --back old.graph
```

The file keeps its name and its size. After `--back` it is the old file again, byte for byte.

- **Time and memory.** On one thread, the 9.07 GB K2 Horizon file took 18 to 26 seconds and 0.6 GB of memory (`--check`, Intel Xeon E5-2620 v3, with other programs running). The 8.97 GB Granite file took 23 seconds and 1.4 GB (`--keep`, AMD Ryzen 7 5800X).
- **Exit code.** 0: done. The file is in the new form (written now, or it was already); after `--check` it is unchanged, and after `--back` it has its old graph. 3: this graph is not one that the script takes, and nothing was written; the message says why.
- **A run that was cut off.** While it writes, the script keeps the old graph in `model.litertlm.before`. The next run without `--check` restores it first.
- **Caches.** You do not need to delete anything. LiteRT-LM 0.19.0, 0.20.1 and 0.21.0 put the file's modification time into the names of their cache files (read in the source), so they build new ones.

### If you downloaded the first version of one of the two files

The script gives it the new graph, and the file then has this sha256:

| File | sha256 before | sha256 after |
|---|---|---|
| `granite-4.2-8b_int8.litertlm`, [revision 6ae9c80](https://huggingface.co/mlboydaisuke/granite-4.2-8b-LiteRT/tree/6ae9c80f956e80e55a0d63fe0648f9b44679f6c9) | `886d04aabec7715438189ff64f62b489b033e072bcc0fbdfd9f484d57f52ae3e` | `9c12bf93c23b3999a72154c2c29374f4504354b358e52d95ebfdac19c88f4c1f` |
| `K2-Horizon-7B_int8.litertlm`, [revision a0b16b0](https://huggingface.co/mlboydaisuke/K2-Horizon-7B-LiteRT/tree/a0b16b0380e0a970638ae39a74b80ac09240656f) | `f09a238b612ad58a69eff00ac498ab97bf10f9b28eab61a760ce127c7dbab2d1` | `8fc4121e41d27a02fb8fc3c9f936c2e427306f734c6a5f0642b57fa26987175a` |

`shasum -a 256 FILE` on a Mac, or `sha256sum FILE` on Linux, tells you which version you have. A newer file on the model page can have other metadata too, and then another sha256. The script changes only the graph.

## What it changes

In these models, one matrix computes the queries, keys and values (q, k and v) of a layer. The exported decode graph then cuts that row into three parts, reshapes them, rotates q and k (`odml.rope`) and scales q: nine or ten operations in every layer. LiteRT's GPU delegate has one operation that does all of it, `odml.qkv_norm_rope`. The script puts that one in their place.

`odml.qkv_norm_rope` also normalizes: it divides each head of q and k by sqrt(mean(x²) + epsilon). These two models do not normalize q and k, so the script makes the division a constant. It sets epsilon to 36,928². Next to that, mean(x²) is too small to matter, and the divisor is 36,928 for every head. The weights that the operation multiplies by afterwards take the constant out again: 36,928 for k, and 36,928 times the model's scale of q for q. The script picks the constant so that both weights keep their value as 16-bit floats, to within 0.002 %, because a GPU often computes with those.

K2 Horizon 7B also normalizes its hidden values in four groups, before the attention and before the feed-forward part of each layer, and once after the last layer. There the script uses the same operation with a rotation of zero, which saves one more operation for each of these norms.

Nothing else changes: not the weights, the tokenizer, the metadata, the prompt graphs (`prefill_*`), or the inputs and outputs of `decode`. In the file, only the bytes of the graph and its sha256 in the header are different.

## Which files it takes

The script reads the layer count, the heads, the rotation and the scale from the graph. It takes a file when:

- litert-torch exported its text model with GPU composites, so that the graph has `odml.rope`, `odml.cache_update` and `odml.sdpa_transposed`
- q, k and v come from one matrix. litert-torch 0.11.1 writes three matrices for many architectures; the script refuses those files
- one head has 8 × a power of two values, such as 32, 64 or 128

A file that already has `odml.qkv_norm_rope` stays as it is.

Both files above have int8 weights. With int4 weights in blocks of 32, the new graph was run only on pieces of two layers.

## How it is checked

**By the script, before it writes.** It compares the new graph with the old one. The prompt graphs, the weights that `decode` reads, and its inputs and outputs must be the same. It then reads the new graph back, and after writing it compares the sha256.

**On a small random model.** This test writes its own two-layer decoder, so it downloads nothing. It needs a clone of this repository. On the CPU:

```sh
python tools/gpu_graph/test_decode_form.py
```

With `--gpu` it also runs the decoder in LiteRT-LM on your GPU (Python 3.11 or newer):

```sh
pip install litert-lm==0.21.0
python tools/gpu_graph/test_decode_form.py --gpu
```

On an Apple M4 Max it passed: in 32-bit floats, no token's log-likelihood differed by more than 1.4e-6 between the old graph and the new one. The test asks LiteRT-LM for the GPU alone. If the GPU cannot take an operation, the test fails; it does not use the CPU instead.

**On the two real files.** `decode` computed one token at positions 700, 1,500 and 2,000 of a text, with the old graph and with the new one, on the same KV cache. This ran on a CPU, with every matrix product in float32. The largest difference between two logits, divided by the largest logit, was 1.1e-6 for Granite and 1.3e-6 for K2 Horizon. The check can fail: with a deliberately wrong scale of q (`--form ctrl`) it gave 0.50 and 0.39.

A CPU does not run the GPU's own operation. It runs the plain operations that the file carries for that case. So ask the changed file a few questions on your GPU as well. On an Apple M4 Max with LiteRT-LM 0.21.0, both changed files above repeated a 48-digit number correctly from 12 of 12 prompts of about 1,200 to 3,600 tokens.

## Limits

- **Version of LiteRT-LM.** On a GPU, `odml.qkv_norm_rope` needs 0.19.0 or newer: with 0.18.1, the GPU could not run other files that have it. Apart from that, the change does not move the oldest release that runs a file. The Granite file needs 0.20.0 or newer. With 0.19.0 and 0.19.2 the first message fails, and the log says `Input tensor not found: tokens`, because its prompt graphs take `embeddings` and its `decode` takes `tokens` (tried on a CPU with two of the model's layers; on 0.19.0 only the old graph was tried). Its first version names 0.19.0 in its metadata; that number was too low. Two layers of the K2 Horizon file ran with 0.19.0 and 0.20.0 on a CPU, and the whole changed file ran with 0.21.0 on a Mac GPU.
- **On a CPU, expect no gain.** The change is for GPUs, and the CPU was not timed.
- **`--form B` is for tests.** It also gives the attention operation the query heads of one key head as rows. It has not been timed. The default is `--form A`.

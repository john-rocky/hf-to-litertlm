# KLM-1.6 GPU export

The source is MinimaLabs/KLM-1.6 at `9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6`. The original writer line numbers below refer to `ecda4dd`. Op ordinals are zero-based in the regenerated original int8 bundle.

| Original form | Author's modeling_klm.py | Original klm_work/klm_ext.py and exported site | Rewrite |
|---|---|---|---|
| Rank-five RESHAPE and ADD | Lines 167 and 333–334 apply the causal document mask to grouped-query attention. | Lines 347–348 split scores into [1, KV heads, groups, T, cache], expand the mask, add and flatten again. Prefill ops 2380–2383 show the two reshapes, ADD and reshape back. Five attention layers survive prefill pruning and six survive decode. | In `Attention.forward`, view the same contiguous scores as [1, query heads, T, cache]. The supplied [1, 1, T, cache] mask broadcasts over heads. Each row gets the same mask before the same softmax. |
| GATHER_ND | Lines 92–93 search and read the sorted bank. Lines 121–122 call the lookup for each n-gram order. | Lines 116, 131–132, 166 and 172–173 use axis-zero index_select for binary-search probes and final hits. LiteRT Torch 0.9.4 lowers index_select to jnp.take in `backend/lowerings/_jax_lowerings/torchax_ops.py` lines 104–107. Each dynamic read becomes a bounds check and a one-coordinate GATHER_ND, e.g. prefill op 89. | `NgramMemory.rows` uses the pinned exporter's axis-zero tfl_gather on a flat int32 index. The 49 dynamic reads in each signature are ordinary GATHER. |
| Constant-first LESS | The lower-bound search at line 92 compares a sorted key with the current query. | The first midpoint is constant. Lines 117 and 133 compare its bigram key or its two trigram components on the left. Prefill ops 67, 535 and 537 and decode ops 57, 525 and 527 have this form. | Compare query > key. The first probe can fold to a constant on the right. |

The search builds the clamped lower bound from the largest possible stride down to one. A candidate position p greater than zero is at or below the lower bound exactly when key[p − 1] is smaller than the query. Clamping the candidate to the last row keeps every read in bounds. A final equality check yields the first matching row plus one, or zero on a miss. The trigram comparison uses the existing int32 quotient and remainder in lexicographic order. All strides are Python constants during export.

The GPU recipe keeps the 1 × 512 block-residual queries and the token, bigram and trigram lookup tables in float32. The quantizer matches FC output names. The query scores have the bare Prefill or Decode scope, while the other FCs have a submodule scope or the decode logits output name. These other FCs use direct symmetric rowwise int8 weights with float32 activations, including the 16 × 16 triangular constant and the logits projection tied to the token embedding. The quantizer gives the logits FC its own int8 representation. The GPU export checks weight placement before packaging. From the repository directory, build the pinned bundle and list every op, tensor, type and shape with

```bash
uv run --frozen python scripts/convert.py MinimaLabs/KLM-1.6 --revision 9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6 --recipe gpu --source-check --out ../out-gpu
uv run --frozen python klm_work/check_gpu.py --gpu-weights ../out-gpu/KLM-1.6_gpu.litertlm
```

To compare the actual float32 signatures against the reviewed author's code on three prompts, run the following before removing the build intermediates. It compares all logits after a padded prefill of each prefix and a decode of its last token.

```bash
uv run --frozen python klm_work/prompt_parity.py "$SNAPSHOT" ../out-gpu/klm_fp32.tflite
```

# Olala GPU graph

The writer line numbers in the second column refer to `olala_work/olala_model.py` at converter commit `6088fc1ff99aa1e497568f85d919da815f32d99e`. The author line numbers refer to `modeling_olala.py` at the pinned model revision. Operator numbers are zero-based in the two-layer int8 `prefill_4` subgraph unless the row specifies the separate layer-4 attention export. [Author's source](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7/modeling_olala.py)

| Refused form | Source and exported operation | GPU rewrite in the current writer |
|---|---|---|
| INT64 `CAST`, `RESHAPE` | Author lines 1520–1525 rank biased routing scores and gather the original sigmoid scores. Writer lines 50–51 and 55 flatten the PyTorch top-k indices. LiteRT Torch 0.9.4 returns native INT32 from `TOPK_V2`, then restores the PyTorch INT64 index dtype. Ops 407–408 show the top-k and cast. Op 428 flattens the INT64 result. | Lines 61–64 use the native INT32 indices. For token t and expert e, one axis-0 `GATHER` reads element t × number of experts + e from the original score table. The expert bias affects ranking only. |
| `LESS`, `ADD`, INT64 `SELECT`, `GATHER_ND`, `SELECT_V2` | Writer line 51 lowers through `_jax_lowerings/torchax_ops.py:1363`. Ops 409–418 construct row coordinates, compare the expert ID with zero, add the extent, select the wrapped index and gather. Writer line 29 independently lowers each expert scale's `index_select` through `torchax_ops.py:104` and `jnp.take`. Ops 434–444 include another index correction, bounds mask, gather and select. Prefill op 409 has a constant BOOL condition and INT64 branches. Ops 444 and 451 select floating-point scales using broadcast predicates. | The native score gather removes both coordinate construction and signed-index correction. Lines 29–33 select each expert's consecutive output rows by `EMBEDDING_LOOKUP` and apply the original batched matrix multiply. The quantizer stores each row's scale with its table. Lines 326–330 flatten the bank once at load time so prefill and decode share its buffer. |
| INT64 `CAST` and `SUM` | Author lines 615–619 retain the last raw key and value. The fixed-width writer at lines 236–237 counts real positions in a padded prefill. The pinned `torchax_ops.py:706` integer sum widens the input. In the attention export, ops 4–6 cast BOOL to INT64, sum, then cast to INT32. The first two layers have no attention and dead-code elimination removes this count there. | Lines 259–269 form INT32 position offsets and add the 0/1 flags in INT32. The final index remains the number of valid tokens minus one. |
| Attention `GATHER_ND` and `SELECT_V2` | Writer line 185 uses `raw.index_select(0, last)` for the key and the value, implementing author line 619. In layer-4 prefill, ops 32–34 and 53–54 gather the last valid raw row and handle out-of-range indices. | Line 221 uses axis-0 `GATHER` with the same one-element INT32 index. The first position in each block always satisfies the valid-position test. |
| `BROADCAST_TO` with INT64 shape | Writer line 54 replicates each projected token six times. The author's expert grouping at lines 1450–1469 sends the same input to each selected expert. Op 426 broadcasts the token dimension with a four-element INT64 shape tensor. | Line 72 concatenates six copies along the selection axis, then flattens in token-major order. The flattened order still matches the IDs and probabilities. |
| `L2_NORMALIZATION` | Author lines 1601–1613 normalize the geodesic tangent and restore the radius. Writer line 88 divides the tangent by its clamped length. The converter recognizes the division and emits prefill ops 399 and 484 inside the mixer and MLP geodesics. Author line 2021 also normalizes token embeddings. The baseline inventory places both fused ops in the geodesics. | Line 111 multiplies the tangent by the radius before dividing by its length. This preserves the formula and the two independent clamps, with float32 rounding from the new multiplication order. |
| Constant-first binary arithmetic | Writer line 136 and author line 795 use the complement of the Mamba trapezoid coefficient. Writer line 186 and author lines 639–640 use the token-shift complement. The old graphs contain scalar-first `SUB`. Writer line 154 also raises a constant base of two to a variable exponent to reproduce the author's BF16 attention casts at lines 721–723. | Lines 161 and 222 negate the variable and add one. Lines 177–190 look up the same exact power of two by integer exponent and retain round-to-nearest-even. The lookup covers the writer's original exponent floor and handles nonfinite inputs. |

The phone diagnostic for the original graph reported constant parsing failures for ADD and LESS without node IDs. The two-layer trace identifies constant operands in the routing correction at ops 410–411. They occupy the second input in the serialized graph. The phone diagnostic alone cannot identify the exact delegate-internal nodes. The rewritten export eliminates those corrections. Other float arithmetic, float reductions and BOOL-conditioned `SELECT` operations still implement softplus and the recurrent state updates.

## Building and checking

The GPU recipe uses dynamic-range INT8 fully connected weights and INT8 token and expert lookup tables with per-row scales. The pinned model has separate embedding and output weights. Decode reads the output projection directly as an FC weight. Both signatures use the same token table.

```sh
uv run --frozen python scripts/convert.py OVHaiLLM/Olala-v1.0-mini-7A1B \
  --revision 8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7 --recipe gpu --source-check --out "$PWD/out-gpu"
uv run --frozen python scripts/check_gpu_graph.py --olala out-gpu/*.litertlm
```

The graph check lists each tensor and operator in every TFLite model section and subgraph. It also accepts standalone TFLite files. For the two-layer float32 comparison, set `SOURCE` to the pinned snapshot with the author's Python files. Source mode verifies the code blobs and template before loading the model and needs `einops`.

```sh
uv run --frozen python olala_work/olala_parity.py source "$SOURCE" reference.pt --layers 2
uv run --frozen python olala_work/olala_parity.py writer "$SOURCE" reference.pt --layers 2 --gpu
uv run --frozen python olala_work/olala_parity.py float-graph "$SOURCE" float.tflite --layers 2 --gpu --prefill 4
uv run --frozen python olala_work/olala_parity.py tflite float.tflite reference.pt
```

On Linux, the two-layer serialized float32 decoder matched the author's top token at 22/22 prompt positions and the packed two-layer GPU recipe passed the graph check. A separate export of the first attention mixer, layer 4, passed the same graph check and reproduced all four cache outputs and the mixer output on full and padded prefill and decode. The full-model build and Galaxy S26 GPU run are pending.

Routing parity is unresolved when scores tie. The author's `torch.topk` can select expert 10 from a tie across experts 1–10 for six slots. LiteRT's `TOPK_V2` selects experts 1–6 on that input.

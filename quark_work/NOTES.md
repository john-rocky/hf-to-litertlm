# Quark GPU export sources

The original writer is hf-to-litertlm commit `ecda4ddadfa840da88abfcade823534cf0bc7f44`. Original line numbers below refer to that commit. The author line numbers refer to the pinned Quark-150M-128K-Zero revision. Both recipes use the shared exporter in `nanbeige_work/convert_nanbeige.py:18–26` to trace separate decode and prefill signatures. [Author's modeling_quark.py](https://huggingface.co/empero-ai/Quark-150M-128K-Zero/blob/eafc2089d4634b3d7adc37e5b5e7dd7f7c745aeb/modeling_quark.py)

| Original graph form | Author and original writer | Rewrite |
|---|---|---|
| INT64 `CAST` and `SUM` | The author masks padded convolution inputs at lines 449–451 and retains the last real inputs at lines 250–259. The static writer counts real positions in `quark_model.py:191–192` so a padded prefill advances the history correctly. LiteRT Torch 0.9.4's `backend/lowerings/_jax_lowerings/torchax_ops.py:705–709` calls `jnp.sum` without forwarding the dtype. Prefill ops 26–28 cast the match flags to INT64, sum them, then cast back to INT32. Decode ops 23–24 sum an INT64 constant and cast the result. | `quark_model.py:58–70` adds the same 0/1 flags pairwise in INT32. Zero padding also handles odd widths. The count and history indices stay in INT32. |
| Rank-five `SLICE` | The author's local and global attention split the packed KV projection at lines 396 and 499. `quark_model.py:86` copied the five-dimensional view and unbind. Each layer yielded one rank-five projection view and two rank-five slice outputs. | `quark_model.py:102–104` splits the contiguous output channels into the K half and the V half first, then reshapes each half to four dimensions. Channel order is identical. |
| `GATHER_ND` for rotary positions | The author constructs rotary rows for the supplied positions at lines 131–136. The static writer precomputes the same rows and uses `index_select(0, input_pos)` at `quark_model.py:182–183`. The pinned lowerer's `torchax_ops.py:102–107` implements this as `jnp.take`, which exports bounds handling and one `GATHER_ND` per table. | `quark_model.py:202–203` selects rows using TFLite `GATHER` on axis 0 with the signature's INT32 positions. |
| `GATHER_ND` for convolution history | The author's last-three-input update is at lines 250–259 and 452–455. `ShortConv.forward` at `quark_model.py:122` uses `z.index_select(1, tail)` once per local layer. The same lowering accounts for the other 12 gathers in each signature. | `quark_model.py:142` uses `GATHER` on axis 1. The three consecutive indices still start at the number of real input tokens. |
| `DEQUANTIZE → FULLY_CONNECTED` | The author's projections are at lines 160–161, 184, 395–396, 413, 448, 457, 498–499 and 515. The corresponding static calls are in `quark_model.py:51,85–86,106,117,122,141–142`. The explicit dequantization came from `add_weight_only_config` in `convert_quark.py:29–32` after float export. | `convert_quark.py:23–32` configures dynamic-range int8 for the GPU recipe. The INT8 weight is the direct FC operand. The token lookup and the decode output projection both read the same FLOAT32 table. The int8 recipe retains weight-only quantization. |
| INT64 shape input to `BROADCAST_TO` | The author expands the per-head sink over query positions at line 219. `quark_model.py:100` used `expand`, which exported an INT64 shape vector for 12 prefill broadcasts. | `quark_model.py:118–120` selects column zero for every query using constant INT32 indices. The converter folds the sink columns into constants. |

The original SELECTs around the rotary gathers handled bounds. The sliding-window mask uses a separate `SELECT_V2`. The final graph retains that mask operation with a boolean condition and FLOAT32 branches.

Run the inventory from the converter checkout. The script also accepts a standalone TFLite file. It prints each tensor's type, rank and shape, each operator's input and output tensor IDs, and per-subgraph counts.

```sh
uv run --frozen python quark_work/check_gpu_graph.py /path/to/Quark-150M-128K-Zero_gpu.litertlm
```

## Quark-150M-1M-RL at 09fc28cd

In the eight-question check on the Linux x86-64 LiteRT-LM CPU backend, the author’s float32 model and the weight-only int8 bundle scored 6/8. Both answered “0.11 is larger” and completed the rhyme with “yellow.” The all-dynamic GPU recipe scored 5/8. In the French reply, after “bonjour” it chose the token `sal` where the author chose `mer`. Only the latter continuation contains the scorer’s “merci.”

Keeping `model.layers.7.mixer.mgvr.w_z` in float32 restores all eight greedy texts and all 87 next-token choices on the author’s reply prefixes, including stops. The two signatures share this 52 × 768 value-residual projection. The recipe identifies its folded float32 bytes because the exporter gives the two FC outputs different names. The resulting bundle adds 118,512 bytes and passes the GPU graph check.

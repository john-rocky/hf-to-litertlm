# min-spark 1.6 and 1.7

Both checkpoints are raw-text causal language models. The default `medium` effort runs one prelude block, five distinct body blocks three times, and one coda block. The body shares its base weights across passes. Each pass has a learned loop embedding and its own rank-33 LoRA adapters for the QKV, attention output, FFN input and FFN output projections of each body block. The adapters read the input to the projection they modify.

Each block uses width 288, six query heads, two KV heads, interleaved RoPE (head width 48, base 10,000), RMSNorm and an 832-wide SwiGLU. Prelude and coda use additive residuals. In the body, each sublayer normalizes the residual plus the loop embedding. Its output supplies a direction for a Deep Delta residual update. Two learned scalar projections control the update strength and target. The loop embedding enters both sublayers and stays outside the residual stream. Final RMSNorm and the tied token embedding produce the logits.

## Loading and generation

`meiosis.py` defines the actual decoder, the document mask, rotary tables, adapters and KV cache. The Transformers wrapper constructs `Meiosis` from the config and loads the saved tensors. On the first forward it rebuilds the nonpersistent sine and cosine tables and clears the loop RMS diagnostic. The initialization and optimizer helpers in `meiosis.py` belong to training. Inference uses the saved weights directly.

Both the wrapper's generation path and the standalone `generate.py` start a raw prompt with EOS (ID 2). The exclusive EOS scan assigns EOS to the document it ends. Later tokens can attend only within their own document. The source stores KV per attention invocation, including a separate slot for every body pass. After 512 positions the author recomputes the most recent 512-token window. The bundle supports a 512-token session at fixed medium effort, with 17 KV pairs and one buffer of EOS flags. Its start and stop IDs are both 2.

## Differences between the pinned revisions

| Checkpoint | Output rows | Named efforts in body passes | Generation |
| --- | ---: | --- | --- |
| 1.6 | 4,096 | low 2, medium 3, high 4 | All output rows are text vocabulary |
| 1.7 | 4,160 | low 2, medium 3, high 4, max 5 | Suppresses IDs 4,096 through 4,159 |

The two releases have identical tokenizer files and neither supplies a chat template. Their model configs differ only in vocabulary size. Both generation configs specify top-k 50 and temperature 0.8. The 1.7 generation config also lists the reserved rows to suppress. In the standalone generator, 1.7 slices the logits to the text vocabulary before sampling.

All five reviewed Python files have different Git blob IDs. Their decoder computation at medium effort is shared. The only `meiosis.py` diff adds a vocabulary-size CLI flag and propagates it through the shape helper. The Transformers config changes the default vocabulary size. The model wrapper, standalone generator and evaluation driver add the fifth pass in 1.7. Passes beyond the third reuse the third pass's embedding and adapters. The recipe pins a separate set of five blobs and a separate measured reference for each revision.

[1.6 source tree](https://huggingface.co/MinimaLabs/min-spark-1.6/tree/0c3ba1aaf90da7df0ae25e52a97f0fd81e18417f) · [1.7 source tree](https://huggingface.co/MinimaLabs/min-spark-1.7/tree/6164d39ccb2b0070d140cceb0ab66486ef1dbfbe)

## Reproducing the measurements

Use a local snapshot of the pinned revision containing the reviewed Python files, weights and tokenizer. The parity script loads the author's model in float32, records its 12-token greedy continuations for the eight standard openings, and compares the exported LiteRT decode signature with the author's forward at every position in three prompts. One prompt contains an interior EOS. `reference.json` contains the author's results and `parity.json` records both sets of top IDs.

```sh
uv run --frozen python minspark_work/minspark_parity.py "$SNAPSHOT" "$MODEL@$REVISION" "$MEASUREMENTS"
uv run --frozen python scripts/convert.py "$MODEL" --revision "$REVISION" --recipe int8 --source-check --out "$OUT"
```

| Revision | Matching float32 top IDs by prompt | Maximum absolute logit difference | Int8 continuation check |
| --- | --- | ---: | --- |
| 1.6 | 14/14, 21/21, 11/11 | 0.000153 | 8/8 |
| 1.7 | 14/14, 21/21, 11/11 | 0.000136 | 8/8 |

Both int8 runs used `dynamic_wi8_afp32`, a 16-token prefill signature and a one-token decode signature. The runtime's prompt IDs and prefill counts matched the author's inputs on all eight openings in both runs.

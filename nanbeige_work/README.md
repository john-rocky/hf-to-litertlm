# Nanbeige 4.3 text generation on LiteRT-LM

Nanbeige4.3-3B (Apache-2.0) runs 22 physical decoder layers twice for each token. The second pass starts from the first pass's final RMSNorm. The 48 query heads share eight KV heads, with 128 values per head and a RoPE base of 120,000,000. Each pass reads the same projection, feed-forward and norm weights. Its keys and values depend on the input to that pass, so the graph has 44 logical cache slots. [Pinned model and license](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/963be8dceaa1c122bf76d50bbc56c5eaff3c0e23)

```bash
uv sync --frozen
uv run --frozen python scripts/convert.py Nanbeige/Nanbeige4.3-3B \
  --revision 963be8dceaa1c122bf76d50bbc56c5eaff3c0e23 --recipe int8 --source-check --out out/nanbeige4.3-3b
```

The converter checks the Hub pipeline tag, architecture, configuration, both Python blob IDs and the author's chat template before calling this recipe. Only the exact measured revision has a bundled float32 reference. The conversion process loads local JSON and safetensors. The separate reference measurement is the only step that imports the author's Python.

| File | Purpose |
|---|---|
| `nanbeige_ext.py` | PyTorch decoder, strict checkpoint loading and runtime cache signatures |
| `convert_nanbeige.py` | Export, dynamic int8 quantization, metadata and packing. It reads back the compressed tokenizer section and compares every decompressed byte with the snapshot's `tokenizer.json`. |
| `chat_template.lite.jinja` | Author's template with native map lookups, reverse iteration and MiniJinja string filters. The template supplies the leading `<\|im_start\|>`. |
| `check_template.py` | Byte comparison for text and content parts, custom and default system messages, thinking on and off, and assistant history. With `--bundle`, also checks the CPU engine's render and tokenizer. |
| `nanbeige_reference.py` | Author's greedy IDs and prompt logits. Requires the pinned source Python and transformers 4.51.1. |
| `reference_8q.json` | Messages, prompt IDs, complete greedy reply IDs and decoded replies for the gate |
| `nanbeige_parity.py` | Independent greedy decode with the static writer. Checks prompt logits and reply IDs, including EOS. |

## Repeating the measurements

`SNAP` below is a local checkout of the pinned Hub revision with both Python files, the tokenizer, both weight shards and configuration. The reference environment uses transformers 4.51.1 (the version in the source configuration) and the converter's torch 2.13.0. The author disables its eager cache by default. The measurement proposes replies using its eager forward and a separate cache per visit to a layer, then computes the original cache-free forward over each complete causal sequence. Only the author's argmax at each prefix enters the reference. A disagreement resumes cache-free greedy decoding from the first differing token.

```bash
"$REF_PYTHON" nanbeige_work/nanbeige_reference.py "$SNAP" out/nanbeige-reference --max-new-tokens 3200
uv run --frozen python nanbeige_work/nanbeige_parity.py "$SNAP" out/nanbeige-reference out/nanbeige-parity.json
uv run --frozen python nanbeige_work/check_template.py "$SNAP" --bundle out/nanbeige4.3-3b/Nanbeige4.3-3B_int8.litertlm
```

The export uses `prefill_128`, one-token `decode` and a 4,096-token cache. The source configuration allows 524,288 positions. The bundle packs the source stop ID 166101, pad ID 0 and sampler settings. The exit check uses greedy decoding.

On Linux CPU, the author's float32 model answered 8/8 correctly with a 3,200-token allowance. Every reply reached EOS in 26–128 tokens. Independent writer decoding matched all 447 reply IDs, including the eight stops. The prompt argmax matched at 354/354 positions. The maximum absolute difference over all prompt logits was 0.00007581710815429688. The template passed 36 byte comparisons in MiniJinja, and nine renders and their token IDs matched in the packed CPU engine. These include thinking on and off, assistant history, and preserving or dropping previous reasoning. Every step and refill in the three-turn prefix table passed.

The int8 CPU exit gate scored 8/8 correct and found zero degenerate replies. The 4,199,815,744-byte bundle of that build has SHA-256 `2498635d7ff3f992dc7e9ef46ed0a5649be06f3fb5a9085299eb65c70a6f77cf`; the header's uuid and creation time change at every build. The decompressed tokenizer section equals the Hub file (SHA-256 `1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f`).

The bundle declares `<think>` and `</think>` as the delimiters of its reasoning channel. On the separate echo prompt, both float32 and int8 ended with exactly `pineapple`. The first int8 build delivered the reasoning before that word as visible text and the echo check flagged it as repetitive. With the channel declaration the command exited 0, the echo check read exactly `pineapple`, and the arithmetic probe read `42`. This changed only the LLM metadata section. The 4,196,407,872-byte TFLite section, executor metadata and compressed tokenizer were byte-identical across the two builds.

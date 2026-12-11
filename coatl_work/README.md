# Coatl-1 text generation on LiteRT-LM

Coatl-1 (Apache-2.0) is a 2.89B decoder with 40 layers of Wall Attention and no position encoding. Each of its 4 KV heads carries a forget gate per channel. A query scores a key through the product of the gates between them, inside a softmax over the whole context. The 20 query heads have per-head RMS norms and sigmoid output gates. Each layer normalizes before and after both attention and the feed-forward block. The repo has no `tokenizer.json` and no chat template file: its Python tokenizer marks case and word boundaries before BPE, and renders the Harmony chat format in code. [Pinned model and license](https://huggingface.co/Recension/Coatl-1/tree/f479fd5eee0bde941bcf6ba5b76d3cc308556dd4)

```bash
uv sync --frozen
uv run --frozen python scripts/convert.py Recension/Coatl-1 \
  --revision f479fd5eee0bde941bcf6ba5b76d3cc308556dd4 --recipe int8 --source-check --out out/coatl-1
```

Use `--recipe gpu` to write `Coatl-1_gpu.litertlm` with rank-four Wall Attention and int32 gathers. Both recipes use direct int8 projection weights and a quantized embedding table. [Operator trace and checks](NOTES.md)

The converter checks the Hub pipeline tag, architecture, configuration and the blob IDs of the three Python files before calling this recipe. Only the exact measured revision has a bundled float32 reference. The conversion process loads local JSON and safetensors. The reference, parity, tokenizer and template checks can load the author's Python separately.

| File | Purpose |
|---|---|
| `coatl_ext.py` | PyTorch decoder, strict checkpoint loading and runtime cache signatures |
| `coatl_tokenizer.py` | Writes `tokenizer.json` from the repo's `vocabulary.json` |
| `convert_coatl.py` | Tokenizer, export, dynamic int8 quantization, metadata and packing. It reads back the compressed tokenizer section and compares every decompressed byte with the written `tokenizer.json`. |
| `chat_template.lite.jinja` | The author's Harmony render (system message, developer instructions, user and assistant turns, reasoning history, thinking on and off, `reasoning_effort="none"`) without tools |
| `check_tokenizer.py` | Token IDs of the written `tokenizer.json` against the author's tokenizer on the eight test prompts, their chat renders and other text |
| `check_template.py` | Byte comparison with the author's render for text and content parts. With `--bundle`, also checks the CPU engine's render and token IDs. |
| `coatl_reference.py` | Author's greedy IDs and prompt logits |
| `reference_8q.json` | Messages, prompt IDs, complete greedy reply IDs and final answers for the check |
| `coatl_parity.py` | Independent greedy decode with the static writer. Checks prompt logits and reply IDs, including the stop. |

# KLM (remote code) → LiteRT-LM

[MinimaLabs/KLM-1.6-Chat](https://huggingface.co/MinimaLabs/KLM-1.6-Chat) (Apache-2.0, 99M parameters) ships its
architecture as Python (`model_type klm`, `auto_map`): 24 blocks, 18 of them Gated DeltaNet-2 and 6 attention
(every fourth), learned bigram / trigram rows found by key lookup, and Block Attention Residuals (every mixer and
FFN reads a softmax mix of all earlier block outputs). transformers has no `klm` class, so the stock exporter
cannot load it. This directory writes the model again for litert-torch, without the repo's code.

```bash
uv run python scripts/convert.py MinimaLabs/KLM-1.6-Chat --revision 8fb7672abf4334913d92627c1bd2b568e0c7e5c1
```

`scripts/convert.py` routes `klm` here (`scripts/remote_code.py`) when the repo's `modeling_klm.py` and
`configuration_klm.py` match reviewed blobs. For Chat the CPU check uses eight questions and takes
its passing score from the author's float32 answers (`reference_8q.json`).

The int8 recipe also converts MinimaLabs/KLM-1.6 at
`9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6`. Its attention uses plain RoPE, its cache holds 2,048 tokens
and its tokenizer has no chat template. The CPU check compares eight raw-text continuations with the author's
float32 greedy token IDs in `reference_continuations.json`. To reproduce those IDs, run
`klm_parity.py SNAPSHOT OUT_DIR` on the pinned base snapshot. It writes them to `OUT_DIR/reference.json`.

For the pinned KLM-1.6 base, `--recipe gpu` keeps the one-output residual queries and three embedding tables in float32. All other
fully connected weights use dynamic-range int8. The recipe checks every subgraph before packing `KLM-1.6_gpu.litertlm`. The op mapping and commands for inspecting the bundle and checking
float32 parity are in [NOTES.md](NOTES.md).

On LiteRT-LM 0.18.0, successive sessions on one CPU engine can reuse the previous session's state buffers.
At position zero the writer clears the n-gram history, convolution windows and recurrent state in both
prefill and decode. The base int8 bundle then matched 8 of 8 continuations on the shared engine, up from 5 of 8.
With state buffers reused between prompts, float32 parity gave identical greedy IDs on all eight prompts
for each checkpoint (96 base tokens and 1,496 Chat tokens). The largest absolute logit differences were
5.53e-05 for base and 7.15e-05 for Chat. Every prompt position had the same argmax.

| file | what it does |
|---|---|
| `klm_ext.py` | the static writer: signatures `prefill_128` and `decode`, the state buffers, the weight loader |
| `convert_klm.py` | export (fp32) → int8 weights (`dynamic_wi8_afp32`), or with `--recipe int4` int4 weights on the SwiGLU projections (`recipes/klm_int4_ffn_block32_octav.json`) → `.litertlm` (metadata, state buffers, tokenizer) |
| `chat_template.lite.jinja` | the author's template with LiteRT-LM's `format_content` on each content read, its `split` written for the runtime's minijinja, and the think block dropped from every assistant turn that carries one (the author drops it only once a newer user turn follows; LiteRT-LM needs each turn to render the same wherever it sits) |
| `check_template.py` | the runtime's render of the lite template against transformers' render of the author's, byte for byte |
| `klm_parity.py` | the writer against the author's model (loads the repo's code: run it only where that is meant to run) |
| `reference_8q.json` | the author's float32 greedy answers to the 8 questions, from `klm_parity.py` |

The graph keeps every computation of the author's model but one: the document resets after `<eos>` inside one
sequence (a chat context holds no `<eos>`: turns end with `<|im_end|>`, generation stops at `<eos>`). The
n-gram lookup's reset after `<eos>` is kept.

Checks (2026-12-08, transformers 5.14.1, torch of this repo's `uv.lock`, CPU, float32):

- `klm_parity.py`: on the 8 chat-rendered questions the writer's greedy ids equal the author's `generate` on
  every question (47 to 520 new tokens), argmax agreement 1.000 on every prompt position, largest logit
  difference 9.35e-05.
- `check_template.py`: equal on user; system + user; user / assistant / user; thinking on and off; an assistant
  turn with a closed think block before a newer user turn — as text parts and as strings.
- `tools/chat_template_prefix/desk_prefix.py table` on the lite template: every cell passes (every message form,
  thinking unset / on / off, messages 2 and 3, the step and the refill check).
- The 8 questions on litert-lm 0.18.0 (CLI, CPU, greedy): the int8 file 6 of 8 (the author's float32 model 5 of
  8), 4 final answers equal to the author's; the same graph with float32 weights (`--recipe fp32`) gives the
  author's final answer on all 8.
- `--recipe int4` (2026-12-09, the same runtime and questions): int4 blockwise-32 weights on the SwiGLU gate, up
  and down projections (52 M of the 99 M parameters) and int8 channelwise weights elsewhere, as in the int8 file,
  86,565,664 B against the int8 file's 111,127,616 B: 7 of 8, not degenerate (the French answer, `"Je suis plus
  grand merci" or "Je t'aime"`, counts by its keyword), the int8 file built from the same commit on the same
  machine 6 of 8; each gives the author's final answer on 4 questions. With the stock `--recipe int4` recipe
  (int4 on every fully connected weight, embedding rows int8) the quantizer stops on the prefill's 16 x 16 chunk
  constant, whose input dimension of 16 blocks of 32 cannot cut; with every weight under 1,024 values left in
  float32 (that constant and the 1 x 512 queries of the block-residual mixes) the file scores 3 of 8. int4 on the
  gate and up projections only (7 of 8) and on the SwiGLU and the q / k / v / o projections (6 of 8) each had one
  answer the check counts as degenerate (a five-word phrase three times or more), which fails it.
- The int8 file through litert-lm 0.18.0's `Conversation` on CPU with its own sampler (top-k 50, top-p 0.9,
  temperature 0.7): three turns with thinking on and three with it off, no error. Without a top-k the runtime's
  top-p sampler refuses every message (`k must be positive`); the author's `generation_config.json` has none,
  so the file carries transformers' default, 50, which the author's `generate()` uses.

## KLM-1.5

```bash
uv run --frozen python scripts/convert.py MinimaLabs/KLM-1.5 --revision 2abc9157ca3ac36177ff76bbfcfe82d8a569b0d5 --recipe int8 --source-check
```

KLM-1.5 uses the same forward pass, plain RoPE and 2,048-token context as KLM-1.6 base.
The 1.6 base modeling file adds an optional GPU generation method. The configuration classes differ
only in their module docstrings. Both tokenizers take raw text. The KLM-1.5 int8 bundle passed the
continuation check on all eight openings against the author's greedy IDs in `reference_1_5_continuations.json`.

On CPU, the float32 LiteRT `decode` signature matched all 94 greedy IDs across the eight openings.
After padded prefill, the largest absolute difference from the author's float32 logits was 0.000112
(2026-12-10). To reproduce this measurement, use a local snapshot containing the reviewed
`modeling_klm.py` and `configuration_klm.py` as well as the checkpoint and tokenizer.

```bash
uv run --frozen python klm_work/convert_klm.py "$SNAPSHOT" "$OUT" --name KLM-1.5 --recipe fp32
uv run --frozen python klm_work/klm_parity.py "$SNAPSHOT" "$OUT" --graph "$OUT/klm_fp32.tflite"
```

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
`configuration_klm.py` are the blobs the writer was written from; it then gates the bundle on CPU with the 8
questions, the bar taken from the author's own float32 answers (`reference_8q.json`).

| file | what it does |
|---|---|
| `klm_ext.py` | the static writer: signatures `prefill_128` and `decode`, the state buffers, the weight loader |
| `convert_klm.py` | export (fp32) → int8 weights (`dynamic_wi8_afp32`) → `.litertlm` (metadata, state buffers, tokenizer) |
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
- The int8 file through litert-lm 0.18.0's `Conversation` on CPU with its own sampler (top-k 50, top-p 0.9,
  temperature 0.7): three turns with thinking on and three with it off, no error. Without a top-k the runtime's
  top-p sampler refuses every message (`k must be positive`); the author's `generation_config.json` has none,
  so the file carries transformers' default, 50, which the author's `generate()` uses.

# Raon-1-nano (remote code) → LiteRT-LM

[KRAFTON/Raon-1-nano](https://huggingface.co/KRAFTON/Raon-1-nano) (Apache-2.0, 3.13B parameters with the output head
tied to the embedding, thinking by default) ships its architecture as Python (`model_type raon1_nano`, `auto_map`): 24 layers, 18 of them RDA (a gated
delta rule with short convolutions and a write gate) and 6 NoPE multi-head latent attention, a residual of 4 streams
mixed at every site (Raon_mHC), and per-layer token embeddings. transformers has no `raon1_nano` class, so the
stock exporter cannot load it. This directory writes the model again for litert-torch, without the repo's code.

```bash
uv run python scripts/convert.py KRAFTON/Raon-1-nano --revision b2ad9e4ba2e3462e903b9b60cb2068c5ecd63bbb
```

| file | what it does |
|---|---|
| `raon_ext.py` | the static writer: signatures `prefill_128` and `decode`, the state buffers, the weight loader (the delta rule is `klm_work/klm_ext.py`'s) |
| `convert_raon.py` | export (fp32) → int8 weights (`dynamic_wi8_afp32`) → `.litertlm` (metadata, state buffers, tokenizer) |
| `chat_template.lite.jinja` | the author's template without its two `{%- generation %}` training markers, which the runtime's minijinja cannot parse |
| `check_template.py` | the lite template rendered in minijinja set up as the runtime (its rewrites) against transformers' render of the author's, byte for byte |
| `raon_parity.py` | the writer against the author's float32 records from `raon_reference.py` (logits and greedy ids) |
| `raon_reference.py` | the author's model in float32, greedy on the 8 questions (loads the repo's code: run it only where that is meant to run) |

The author's `generation_config.json` asks for temperature 0.1 and a presence penalty of 1.5. LlmMetadata has no
presence penalty, so the file carries the sampler without it (temperature 0.1, top-k 50 and top-p 1.0, transformers'
defaults where the file is silent).

Checks (2026-12-08, transformers 5.14.1, torch of this repo's `uv.lock`, CPU, float32):

- `raon_parity.py`: on the 8 chat-rendered questions the writer's greedy ids equal the author's on every question,
  the argmax agrees at every prompt position, largest logit difference 9.27e-05.
- `check_template.py`: equal on user; system + user; user / assistant / user; thinking on and off; an assistant
  turn with a closed think block before a newer user turn — as text parts and as strings.
  `tools/chat_template_prefix/desk_prefix.py table` passes every cell.
- `scripts/convert.py KRAFTON/Raon-1-nano --revision b2ad9e4b…` on a rented Linux host: `converted_pass`, the exit
  gate 8 of 8 on the litert-lm 0.18.0 CLI (bar 6; the author's float32 answers in `reference_8q.json` also score
  8 of 8), the final answers the author's on 7 of 8 (the French one differs in wording); three turns through
  `Conversation` with the file's own sampler, thinking on and off, raise no error.

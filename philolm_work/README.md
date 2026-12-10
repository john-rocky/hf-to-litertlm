# PhiloLM (remote code) → LiteRT-LM

[gustavecortal/PhiloLM](https://huggingface.co/gustavecortal/PhiloLM/tree/0fa265bce2b06f898ff86df36c28c0205d448345) (Apache-2.0 on its model card, 112M parameters) is a base model trained on philosophy text. It ships its architecture as Python (`model_type philolm`, `auto_map`). It has 16 blocks of width 576. Three of every four blocks attend to the last 256 positions with 9 key-value heads. Every fourth block attends to every earlier position of the current document with 3 key-value heads. A hashed bigram embedding is added to the first 128 residual dimensions before every block. transformers has no `philolm` class, so the stock exporter cannot load it. This directory writes the model again for litert-torch, without the repo's code.

```bash
uv sync --frozen
uv run --frozen python scripts/convert.py gustavecortal/PhiloLM \
  --revision 0fa265bce2b06f898ff86df36c28c0205d448345 --recipe int8 --source-check --out out/philolm
```

`scripts/convert.py` routes `philolm` here (`scripts/remote_code.py`) when the repo's `modeling_philolm.py`, `configuration_philolm.py`, `model.py` and `decode.py` are the blobs the writer was written from. The repo has no chat template, so the exit gate compares eight raw-text continuations with the author's float32 model (`scripts/verify_continuation.py`, bar 6 of 8). The gate does not load the repo's code: it reads the author's greedy continuations measured for this exact revision (`reference_continuation.json`). Another revision is refused until its continuations are measured and added to the recipe.

| File | Purpose |
|---|---|
| `philolm_ext.py` | The static writer: signatures `prefill_128` and `decode`, the state buffers, the weight loader |
| `convert_philolm.py` | Export (float32), int8 weights (`dynamic_wi8_afp32`), `.litertlm` (metadata, state buffers, the repo's `tokenizer.json`) |
| `philolm_parity.py` | The writer against the author's model. It imports the repo's `model.py` and `decode.py`: run it only where that is meant to run. |
| `reference_continuation.json` | The author's float32 greedy continuations of the gate's eight openings, from `philolm_parity.py` |

The bundle starts every text with token 0 (`<|endoftext|>`), as the author's `generate.py` does, and stops at token 0. The sampler is the one in `generation_config.json` (temperature 0.7, top-k 20, top-p 0.8). Its presence penalty of 2.0 has no field in the bundle metadata and is left out.

Token 0 also starts a new document inside the author's model. The graph keeps the two per-token effects: the bigram row and the key offset of the global blocks start again after token 0. It leaves out the attention reset after token 0 inside one sequence. A prompt holds token 0 only at its start, and generation stops at token 0.

The hash XOR of the bigram embedding is written as int32 arithmetic on the bits (division, remainder and sum). Every operand stays below 2^31.

## Repeating the measurements

`SNAP` below is a local checkout of the pinned Hub revision with its Python files, configuration and `model.safetensors`.

```bash
uv run --frozen python philolm_work/philolm_parity.py "$SNAP" out/philolm-parity
```

Checks (2026-12-10, Linux CPU, float32, torch 2.13.0):

- `philolm_parity.py` ran the eight openings and two long texts of 421 and 859 tokens. The long texts pass the 256-token local window and cross several 128-token prefill windows. The writer's greedy ids equal the author's cached decoder and the author's full forward pass on all ten (12 new tokens on each opening, 48 on each long text). Argmax agreement is 1.000 on every prompt position, and the largest logit difference is 7.06e-05.
- The conversion command at the top of this file exited 0 with `converted_pass`. The int8 file scored 8 of 8 on the continuation check, and its prompt ids and prefill counts equal the source's on every opening. The file is 123,003,120 bytes (SHA-256 `b95edf2d4b6cc8bdb15075f6b56b93c77590270ec2f0988a163542cbba2ffe6b` for this one build).

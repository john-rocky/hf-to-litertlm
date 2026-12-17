# Inkling 2 Mini text on LiteRT-LM CPU

This route converts Inkling 2 Mini checkpoints and their PEFT LoRAs into
text-only LiteRT-LM bundles. It builds the bundle and checks 128 greedy
predictions against PyTorch on a Linux x86-64 CPU.

From the checkout, use uv, Python 3.12 and a fresh output directory.

```sh
uv run --frozen python scripts/convert.py thinkingmachines/Inkling-2-Mini-Base \
  --revision b733a3f3232b24bf3f8015d80ca16705d972d40a --recipe int8 --out out/base
```

Conversion requires the native Transformers decoder and a
[supported weight layout](#before-fetching-weights). A completed bundle can
still fail the [continuation gate](#continuation-gate).

## Before fetching weights

`--check` reads the Hub listings, configs, any shard index and, for LoRA,
the adapter's safetensors header. It stops before fetching model weights.

* The native class is `Inkling2LoopForConditionalGeneration` with
  `model_type: inkling2_loop`. Supply `tokenizer.json` and either
  `model.safetensors` or a `model.safetensors.index.json` that names existing
  top-level safetensors. Every indexed physical layer must have both
  gate/up and down weights. ModelOpt needs block scales on both.
  The index check requires `_amax` and `_outer_scale_denominator` to occur
  together if present. Both may be absent. The two projections must use
  the same scale layout, but layers can mix NVFP4 and MXFP8. Only listed
  shards are fetched. Unindexed weights
  are checked during loading.
* Plain bf16 and fp16 weights and ModelOpt NVFP4 / MXFP8 experts are
  supported. GGUF, MLX, separate packed expert trees, other quantizers
  (including bitsandbytes, GPTQ, AWQ and compressed-tensors) are refused.
  A repository that requires its own decoder cannot substitute that
  decoder for the native implementation. Without a model or adapter
  config, the converter keeps its generic missing-weights or config error.
* A PEFT adapter needs `peft_type: LORA`, `adapter_model.safetensors` and a
  base of `thinkingmachines/Inkling-2-Mini` or
  `thinkingmachines/Inkling-2-Mini-Base`. The converter resolves the adapter's
  base revision or the current base head, records the SHA and pins it for
  replay with `--inkling-base-revision`. An adapter file without PEFT
  configuration is refused. Before fetching base weights, the route checks A/B
  pairing and rank and rejects unsupported broadcast options. It checks
  input and output dimensions for Tinker targets and recognized native
  projections, including the output head. Other native targets are left to
  PEFT at merge time.

Adapter tokenizer and template overrides take precedence over the base.
Within each source, `chat_template.jinja` takes priority over an inline
tokenizer template. Stop IDs come from the first available `eos_token_id`
in the adapter generation config, base generation config or model config.
Each must fit the unpadded output vocabulary.

An `auto_map` requires a native class in the pinned Transformers. The route
records the declared classes in `decisions.auto_map`, selects only data files
and disables remote code.

## Recipes and outputs

Select `--recipe int4` for
block-32 int4 experts with int8 experts in physical layers 20–23.
One invocation builds one recipe.

A completed build with the gate writes `<name>_<recipe>.litertlm`,
`<name>.lock.json`, `convert_report.json`, `inkling2_reference.json`
and `inkling2_gate.json`. The lock records the Hub commits, verified source
hashes, export settings, recipe and code hashes, the package pins of both uv environments
(export and reference) and the bundle sections.

```sh
uv run --frozen python scripts/verify_lock.py out/base/Inkling-2-Mini-Base.lock.json
```

The verifier rebuilds with `--no-gate` and compares the source and recipe
records and the bundle's SHA-256. A byte match alone says nothing about
continuation quality.

## LoRA merge check

The CPU reference unpacks the base first. Each native PEFT tensor must
load with the supplied value and merge safely. The unloaded model's full
first-prompt logits must exactly equal the wrapped model's logits after
PEFT's own safe merge. The comparison with the **unmerged** PeftModel
reports both next tokens and the largest absolute logit difference.
Separate projections and a rounded bf16 weight can differ, so that comparison
does not decide the verdict.

For adapters with Tinker's original `language_model` names, PEFT cannot
bind those keys to the native module names and fused expert parameters.
The report records why and gives each checked factor shape and target.
The [Tinker merge code](https://github.com/thinking-machines-lab/tinker-cookbook/blob/203f9b627df3fd16d1e5cbc3fb141eab129eb7fe/tinker_cookbook/weights/_merge.py#L244-L293)
defines A as rank × input and B as output × rank. An expert factor may
have a leading expert count or 1. The route also treats a 2-D expert
factor as shared and uses the target count if both factors are shared.
For native output-by-input weights it adds `(B * alpha/r) @ A` in float32
and rounds the sum once. The two halves of gate/up receive w1 and w3.
Down receives w2. The head drops padded output rows. Unknown or leftover
tensors stop the merge.

## Continuation gate

[Four fixed prompts](../inkling2/prompts.json) cover a fact, a story,
numbers and code. Without a template they are raw strings. Otherwise the
source tokenizer renders one user turn with a generation prompt. The
original runs greedy in PyTorch bf16 on CPU for 32 predictions per prompt
with its own loop cache. The JSON records the input IDs, each winning ID,
five highest scoring IDs and the top-two logit margin.

LiteRT-LM uses greedy Python CPU sessions with automatic prompt formatting
off. Each free continuation and each replay prefix starts a fresh engine.
The runtime must tokenize the input into the reference IDs and prefill
exactly that many tokens. If decoding the whole prefix would merge BPE
tokens, the session receives individual pieces.
The evaluator uses generated IDs when supplied. If a response supplies
only text, each piece must decode from exactly one vocabulary ID and
re-encode to that same ID. An ambiguous piece stops the check.

At zero-based position *k*, replay supplies the exact prompt and first *k*
**PyTorch** tokens and requests one prediction. At least **120 of 128**
replay predictions must match, and every miss must be in the reference
top five. Missing positions fail the gate. The free continuation fails
if its text is empty or contains only `!` after ignoring whitespace.
For each prompt, the gate also fails if a single token ID repeats
throughout the reference, free continuation or replay.

The report gives every miss and margin, free greedy agreement across
all 128 positions and the initial matching run for each prompt.
Free agreement counts later matches after a divergence.

| Exit | Meaning |
|---|---|
| 0 | `converted_pass` after the gate, `accepted` with `--check`, or `built` with `--no-gate` |
| 1 | `converted_gate_failed` with the bundle and comparisons retained |
| 2 | Entry or adapter refusal |
| 3 | Pipeline error, including metadata drift or an unprovable token round trip |

## Export and runtime limits

[Reference and runtime](../inkling2/reference/pyproject.toml) use
Transformers 5.27.1, CPU torch 2.10.0 and LiteRT-LM nightly
0.21.0.dev20261213. Use that runtime for the file. Exit code zero from
a different runtime does not establish that the MoE operator worked.
[Export](../inkling2/pyproject.toml) uses LiteRT Torch nightly
0.12.0.dev20261216 and CPU torch 2.14.1. The command starts these frozen
environments automatically and runs the three stages in sequence.

Use a filesystem that supports sparse files and hole punching. Allow
room for the download, cache, roughly 95 GiB of decoder scratch and the
quantized graph, plus a **62 GiB free-space reserve**. Before downloading,
the route checks for 62 GiB free on the output filesystem and enough
space on the cache filesystem for the remaining download plus 62 GiB.
It also checks the reserve during each stage.

The process group uses up to four CPUs and a sampled RSS guard of at most
76 GiB, lowered by `INKLING_RSS_GIB`.

Readback checks gate, up and down precisions for each physical layer in
execution order, including every loop pass in every decoder signature.

The route reads back the exact tokenizer bytes, stop IDs (generation config
first), template and source context length from the bundle. The executor's
static KV cache has **at most 2,048 slots**, checked separately. Set the
engine's `max_num_tokens` to the reported `metadata.cache_length` and
count input and output against that budget. The checks exercise short text only.

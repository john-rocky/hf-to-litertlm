# Needle 3 text on LiteRT-LM CPU

```sh
uv sync --frozen
for recipe in float32 int8 int4; do
  uv run --frozen python scripts/convert.py Cactus-Compute/needle3 --task text \
    --revision c95d25b4efa1e9601e785d92438e4ade0dbddbf8 \
    --recipe "$recipe" --out "out/needle3/$recipe"
done
```

The model ID selects this route automatically. The revision above and int8
are the defaults. Each directory gets `needle3_<recipe>.litertlm`,
`needle3.lock.json` and `convert_report.json`. Replay a lock with
`uv run --frozen python scripts/verify_lock.py out/needle3/int8/needle3.lock.json`.
`--check` checks the pinned release and file listing without fetching weights.
`--smoke` checks just the model card's Lagos example. The normal gate requires
the correct JSON tool calls on all eight [cases](../needle3_work/cases.json).
The check never executes a tool.

## Input contract

Use a fresh raw session per request. This text route returns the generated
text including the reasoning and the fenced JSON array. The host supplies
the rendered tool description and reads the calls. The session inserts BOS
2 and stops at EOS 1. Prompt and output share a **256-token budget**.

```python
import json
from pathlib import Path
import litert_lm as lm

prompt = json.loads(Path("needle3_work/cases.json").read_text())[0]["prompt"]
with lm.Engine("out/needle3/int8/needle3_int8.litertlm",
               backend=lm.Backend.CPU(thread_count=3), cache_dir=":nocache") as engine:
    with engine.create_session(apply_prompt_template=False, max_output_tokens=64,
                               sampler_config=lm.SamplerConfig(top_k=1, temperature=0.0)) as session:
        session.run_prefill([prompt])
        print(session.run_decode().texts[0])
```

Cactus's [build_prompt](https://github.com/cactus-compute/cactus/blob/f16bf49d96925a636cfc296c6512a4cc7f08836f/cactus/model/run.py)
leaves a query alone when no tools are passed. With tools, its
[renderer](https://github.com/cactus-compute/cactus/blob/f16bf49d96925a636cfc296c6512a4cc7f08836f/cactus/model/finetune.py)
emits a user turn with compact JSON inside `<tools>`, the query, then an
open assistant turn with a final newline. The bundled template passes this
text through. The metadata uses LiteRT-LM's Qwen2.5 JSON fence convention.
Only single-turn text generation via Session has been checked. The Cactus
agent, multi-turn tool dispatch, embeddings and confidence scoring are outside
this route.

## Source and implementation

The [card](https://huggingface.co/Cactus-Compute/needle3/blob/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/README.md)
and [license](https://huggingface.co/Cactus-Compute/needle3/blob/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/LICENSE)
specify Apache 2.0. The converter checks SHA-256 for the license,
[config](https://huggingface.co/Cactus-Compute/needle3/blob/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/config.json),
`checkpoints/needle3.safetensors` and `tokenizer/tokenizer.model`. It packs
the original SentencePiece bytes and verifies the section hash. No Hub
Python, Cactus runtime or `.cact` file is needed for conversion.

The [JAX/Flax model](https://github.com/cactus-compute/cactus/blob/f16bf49d96925a636cfc296c6512a4cc7f08836f/cactus/model/architecture.py)
and [configuration defaults](https://github.com/cactus-compute/cactus/blob/f16bf49d96925a636cfc296c6512a4cc7f08836f/cactus/model/config.py)
give the following interpretation of the release. The config reports
121,021,910 parameters. Counting the stored FP16 elements gives 121,019,861,
including 71,077 in the unused confidence head. The config's Cactus
quantization settings describe a separate deployment format.

* The 8,192 × 768 table supplies the input and output weights. Only the
  input lookup is multiplied by √768. The final state averages four lanes
  and applies zero-centered RMSNorm. Learned RMS scales are 1 + scale, with
  epsilon 1e-6.
* The 20 blocks each have 12 causal query heads and two KV heads. The Q/K
  width is 48, V width 64. Three-tap causal convolutions precede Q/K RMSNorm
  and split-half RoPE (base 100,000). Scores scale by 1/√48. A sigmoid gate
  modulates the attention output before the output projection. Pre- and
  post-attention norms and a learned scalar residual gate surround attention.
  Global layers 4, 9, 14 and 19 and the 1,024-wide local layers have the same
  causal mask within the exported 256 positions (`kv_window`). The training
  position limit is 8,192.
* At zero-based layers 3, 7, 11, 15 and 19, unsigned 32-bit hashes select
  three bigram and three trigram rows, each 128 wide, from six tables of
  18,432 slots. Each site projects a key and value, filters values with
  four taps at offsets 0, 3, 6 and 9 and gates the residual by a normalized
  dot product. The graph stores token IDs, QKV and engram histories in
  position-indexed `kv_cache_c_*` buffers beside the regular K and V buffers.
* The pre-normalized Hadamard MLP pads to 1,024, applies three learned
  Kronecker transforms with 32 × 32 factors and two fixed permutations
  (seeds 11 and 13). A rank-eight softmax conditioner controls the SiLU stage.
  Four residual lanes mix the block input and delta via learned pre/post
  gates and 20 iterations of log-space Sinkhorn normalization.

[The writer](../scripts/needle3_writer.py) reuses the WeMM FlatBuffer
helpers. It emits `prefill_32` and `decode` with shared constant buffers.
The large projections use float32, dynamic per-output-channel int8, or
blockwise int4 with 32 weights per fp16 scale. Both quantized CPU paths
use XNNPACK hybrid fully connected operators with float inputs. The lookup
tables share the selected precision and dequantize only the gathered rows.
The tied output reads the same codes as the token lookup. The small lane
and conditioning projections, Kronecker factors, norms and caches stay float32.

## Reproduce the measurements

Run the reference in a separate Python 3.12 environment with CPU JAX 0.11.2,
Flax 0.12.12, SentencePiece 0.2.2, safetensors 0.8.0, Pillow, pydantic 2.14.4
and huggingface_hub. The Cactus client downloads a verified renderer library
from its engine pin `7a7cdaecce37d83bea9060a1b8be81daba02c00c`. The model
forward runs entirely in JAX. Set `SNAPSHOT` to the pinned Hub snapshot,
`CACTUS` to the checkout of cactus-compute/cactus at
`f16bf49d96925a636cfc296c6512a4cc7f08836f`, and `REF_PY` to that interpreter.

```sh
PYTHONPATH="$CACTUS" JAX_PLATFORMS=cpu "$REF_PY" needle3_work/reference.py "$SNAPSHOT" ref
PYTHONPATH="$CACTUS" JAX_PLATFORMS=cpu "$REF_PY" needle3_work/reference.py "$SNAPSHOT" ref --native
mkdir -p measured
for recipe in float32 int8 int4; do
  uv run --frozen python needle3_work/measure.py "out/needle3/$recipe/needle3_$recipe.litertlm" \
    ref/float32.json "measured/$recipe.json"
done
```

The reference uses `SimpleAttentionNetwork.apply` without fake quantization,
greedy argmax and a common right-padded causal buffer. The main reference
upcasts the parameters and compute dtype to float32. `--native` preserves
the checkpoint's compute dtype and parameters. Each JSON includes token
IDs. The sibling NumPy file contains the first-step logits in prompt order.

The measurement script targets Linux x86-64 with GDB and the pinned
LiteRT-LM 0.18.0 wheel. It reads the 8,192 float inputs to the CPU
[TopKTopPSampling call](https://github.com/google-ai-edge/LiteRT-LM/blob/v0.18.0/runtime/components/top_p_cpu_sampler.cc)
because Session exposes detokenized text. It traces the shipped file, then
a temporary copy with only the stop ID changed from 1 to 0 to allow exactly
64 steps. It verifies identical logits through the normal stop. Post-EOS
tokens are diagnostic only. Timing uses a separate uninstrumented engine.
See [the per-prompt results](../needle3_work/RESULTS.md).

## Android check

With JDK 21, `bash needle3_work/build_runner.sh out/phone` downloads pinned
dependencies, verifies their digests and builds the ARM64 runner. Place
`needle3_int8.litertlm` alongside it in a shell-accessible directory on an
Android 9+ device. From that directory use `chmod 444 needle-check.jar`
then `sh run.sh int8`. The other accepted arguments are `float32` and
`int4`. The runner compares all eight tool calls without executing them.

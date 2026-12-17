# Olala v1.0 mini 7A1B

The static writer reads safetensors and tokenizer data after the converter checks the Hub code, configuration and chat template. It carries four states per Mamba-3 layer and four per differential-attention layer. Prefill can end on a partial block. Only valid tokens advance the recurrent and token-shift states.

The expert banks use signed int8 weights with one scale per output row. Each token gathers its six experts and runs their two projections in float32. The other linear weights go through the converter's dynamic int8 recipe. The runtime template is checked against the source tokenizer with user messages, system instructions and assistant history. The pinned runtime has no parser for Olala XML tool calls, so this recipe covers text conversations.

```sh
uv run --frozen python scripts/convert.py OVHaiLLM/Olala-v1.0-mini-7A1B \
    --revision 8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7 --recipe int8 --source-check --out "$PWD/out"
```

The 6,847,888,480-byte bundle scored 8/8 on the converter's CPU check with LiteRT-LM 0.18.0 on an Intel Xeon Platinum 8488C on 2026-12-10. All eight answers passed on the first attempt without degeneration.

The GPU recipe uses dynamic int8 projections and per-row int8 expert lookup tables. The graph inventory, source locations and two-layer check are recorded in the [GPU notes](NOTES.md).

`--recipe int4` starts from the GPU recipe's graph and stores the expert tables as int4 in blocks of 32 weights, each with its own scale. The token table and the dense projections stay int8. The converter checks the type of every lookup table of the result. On Olala-v1.0-mini-7A1B at `8528ab51` the bundle is 4,427,281,760 bytes and answers 8 of the 8 check questions on the CPU engine. It has not been run on a GPU engine.

## Float32 parity

Run the following from the repository root. For the reference, install `einops` in the environment and point `SOURCE` at the pinned snapshot including both upstream Python files. `SNAPSHOT` needs only the data files. Each command runs in a separate process so the models can release their memory between runs.

```sh
export OMP_NUM_THREADS=8
uv run --frozen python olala_work/olala_parity.py source "$SOURCE" logits.pt
uv run --frozen python olala_work/olala_parity.py writer "$SNAPSHOT" logits.pt
uv run --frozen python olala_work/olala_parity.py float-graph "$SNAPSHOT" decode-float.tflite
uv run --frozen python olala_work/olala_parity.py tflite decode-float.tflite logits.pt
```

The comparison checks all vocabulary logits at every prompt position with a fresh cache per prompt. It reports argmax agreement, mean and maximum absolute error, and minimum cosine similarity.

On the pinned checkpoint, both float32 decoders matched the source argmax at all 22 positions. The exported program had a minimum cosine of 0.99999940. The serialized LiteRT decoder reached 0.99837983 on “The capital of France is”, below the parity script's 0.999 threshold. A trace found two positions where the sixth and seventh router scores tied in the writer and the runtime selected a different sixth expert. The other two prompts exceeded 0.99999.

## SFT checkpoint

`OVHaiLLM/Olala-v1.0-mini-7A1B-SFT` at `fb9aae9a8995dee0c99cd34fb6530998e4e6ba91` shares the original code blobs, tokenizer and chat template. The existing writer reads the checkpoint's 65,536-position limit. The SFT runtime template matched the source tokenizer for all three conversation histories.

On an Intel Xeon Platinum 8488C on 2026-12-10, the float32 exported decoder matched the SFT source argmax at all 22 positions across the three parity prompts. Minimum cosine similarities were 0.99941969, 0.99901271 and 0.99997789 in prompt order. The 6,847,885,312-byte int8 bundle scored 8/8 on the LiteRT-LM 0.18.0 CPU check, with four retries and no degenerate answers.

## Base checkpoint

`OVHaiLLM/Olala-v1.0-mini-7A1B-base` at `7b631f39cd160dfe396c68a8564fef178e215c86` ships a Qwen-style chat template. Its runtime form matched the base tokenizer for the three conversation histories and both thinking-switch settings. The model card demonstrates pretrained text completion. The converter therefore uses its raw-text check by default, comparing the bundle with eight continuations measured from this revision's float32 model.

To reproduce the reference and parity measurements from the local base snapshot, run these in separate processes.

```sh
export OMP_NUM_THREADS=8
BASE_ID=OVHaiLLM/Olala-v1.0-mini-7A1B-base@7b631f39cd160dfe396c68a8564fef178e215c86
uv run --frozen python olala_work/olala_parity.py source "$SOURCE" logits.pt \
    --source-id "$BASE_ID" --continuations reference_base_continuations.json
uv run --frozen python olala_work/olala_parity.py writer "$SOURCE" logits.pt
```

On the same CPU on 2026-12-10, the float32 exported decoder matched the source argmax at 22/22 positions. The minimum cosine similarities were 0.99946231, 0.99997795 and 0.99999952. The int8 bundle passed 7/8 continuation openings with matching input IDs.

## Summarise checkpoint

`OVHaiLLM/Olala-v1.0-summarise` at `a79a38a895fbbdf853535ad08cb516b174ebb48a` has a different configuration implementation and an earlier Olala chat template. The configuration adds artificial_seq_len, which is zero for this checkpoint. The writer reads the 65,536-token attention window and proves the runtime template against the summarise tokenizer. Use this checkpoint's `repo@revision` as `--source-id` for the float32 source parity run.

On the same CPU on 2026-12-10, the exported float32 decoder matched 22/22 source argmax tokens with a minimum cosine of 0.99999022. The 6,847,885,312-byte int8 bundle scored 8/8 on the CPU chat check with no degenerate answers.

## Translate checkpoint

`OVHaiLLM/Olala-v1.0-translate` at `78c5e866588ecfc0a37cb8837550c11caf458ea1` uses the same graph and configuration implementation as summarise. The writer checks both upstream chat templates. It packs the general conversation template with the translation model's documented default of disabled reasoning. Explicit reasoning effort settings still pass through. The bundle stops on EOS or the two-token end of a completed turn, so the closing analysis delimiter in a disabled-reasoning prompt leaves the final answer visible.

For a translation request, the pinned tokenizer's named template formats the system instruction, languages, source text and optional domain and terminology. Pass its rendered prompt to a raw LiteRT-LM session.

```python
from litert_lm import SamplerConfig
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "OVHaiLLM/Olala-v1.0-translate",
    revision="78c5e866588ecfc0a37cb8837550c11caf458ea1",
)
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Le rapport annuel du fonds est publié en mars."}],
    chat_template="translation", source_language="French", target_language="English",
    domain="Fund Factsheet", terminology_mapping=[{"source_term": "fonds", "target_term": "fund"}],
    tokenize=False, add_generation_prompt=True,
)
with engine.create_session(apply_prompt_template=False, sampler_config=SamplerConfig(top_k=1),
                           max_output_tokens=128) as session:
    session.run_prefill([prompt])
    reply, = session.run_decode().texts
    translation = reply.split("<|channel_start|>final<|content|>", 1)[1].split("<|channel_end|>", 1)[0]
```

Use the translate checkpoint's `repo@revision` as `--source-id` for the float32 source parity run. The exported decoder matched 22/22 source argmax tokens across the three prompts, with minimum cosine 0.99999863 on the same CPU on 2026-12-10.

The 6,847,888,352-byte int8 bundle scored 7/8 on the LiteRT-LM 0.18.0 CPU chat check, with no retries or degenerate answers. It missed the addition question. Its visible financial translation matched the float32 source.

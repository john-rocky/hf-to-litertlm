# Olala v1.0 mini 7A1B

The static writer reads safetensors and tokenizer data after the converter checks the Hub code, configuration and chat template. It carries four states per Mamba-3 layer and four per differential-attention layer. Prefill can end on a partial block. Only valid tokens advance the recurrent and token-shift states.

The expert banks use signed int8 weights with one scale per output row. Each token gathers its six experts and runs their two projections in float32. The other linear weights go through the converter's dynamic int8 recipe. The runtime template is checked against the source tokenizer with user messages, system instructions and assistant history. The pinned runtime has no parser for Olala XML tool calls, so this recipe covers text conversations.

```sh
uv run --frozen python scripts/convert.py OVHaiLLM/Olala-v1.0-mini-7A1B \
    --revision 8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7 --recipe int8 --source-check --out "$PWD/out"
```

The 6,847,888,480-byte bundle scored 8/8 on the converter's CPU check with LiteRT-LM 0.18.0 on an Intel Xeon Platinum 8488C on 2026-12-10. All eight answers passed on the first attempt without degeneration.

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

# Caramel-2 English speech

[Caramel-2](https://huggingface.co/naklecha/caramel-2/tree/c9d3330b16626cbbf49339387c67386326aed792) was developed by [Cloudy](https://cloudy.so) (Cloudy Softwares Inc.) and distilled from OpenBMB's VoxCPM2. The weights and inference code are Apache-2.0. Keep the checkpoint's **LICENSE** and **NOTICE** with every copy and credit Cloudy. The command copies both files byte for byte.

From a checkout with uv and Python 3.12, run

```sh
uv run --frozen python scripts/convert.py naklecha/caramel-2 --revision c9d3330b16626cbbf49339387c67386326aed792 --out out/caramel
```

The revision is required. Task detection is automatic, or use `--task tts`. The converter checks `model: caramel-2`, the complete config and the names, dtypes and shapes in all three safetensors headers using range requests. `--check` stops there. The build verifies the snapshot against the Hub tree and [pinned SHA-256 digests](../caramel_tts_work/sources.json) before running any checkpoint code. The export, reference and scoring scripts use the separate frozen project in `caramel_tts_work/`.

## Run the folder offline

The Python runner needs NumPy, tokenizers and the LiteRT interpreter. Install the dependencies once, then run it with the folder beside it.

```sh
uv run --no-project --python 3.12 --with numpy==2.2.6 --with ai-edge-litert==2.4.1 --with tokenizers==0.22.2 python out/caramel/caramel_litert.py --text "We can take the train home after dinner." --voice caramel-2-female --seed 697 --out speech.wav
```

Choose `caramel-2-female` or `caramel-2-male`. The runner reads the voice's key/value prefix, tokenizes one short English prompt (including the author's pause tags) and writes mono 48 kHz PCM. The voice, text and maximum patch budget must fit the 512-position cache. The runner uses the normal tone and writes the vocoder output directly, without the author's optional Opus processing or loudness mastering.

The nine LiteRT graphs are four shards of the fourteen-layer backbone, the four-layer residual model, the FSQ and stop projections, the patch encoder, the flow estimator and the causal vocoder. The exporter shares the matching attention layout, transformer blocks, cache, patch encoder, FSQ and causal convolution code with the VoxCPM2 route. It reads Caramel's own projections, rotary factors and pre-normalized vocoder filters.

Both recipes compute in float32 with explicit bfloat16 rounding at the source model's activation boundaries. The exporter tabulates SiLU and softmax exponentials using MLX CPU. The default `fp16` stores the large projection matrices in half precision with a power-of-two scale. Use `--recipe float32` for full-size matrices. The host embedding table retains the source bfloat16 bits in both cases.

## Automatic speech check

The command runs Cloudy's unmodified `caramel.py` with MLX 0.32.5 on CPU and saves the input to the vocoder. Each of the [eight sentences](../caramel_tts_work/sentences.json) uses seed 697, normal style, four flow steps and `cosine125_180`. The first interval is skipped as in the source, leaving three velocity evaluations per patch. The checkpoint defaults to sixteen steps and four candidates. The gate and the host runner use four steps and one candidate. With `best_of=1`, the author's scorer returns index zero. The runner draws its own Threefry noise and makes its own stop decisions.

* Every patch count must match. Cosine over the complete final latent array must reach 0.9999 for float32 and 0.99 for the shipped recipe on each sentence.
* Whisper large v3 turbo at `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` transcribes both recordings greedily in English on CPU. Word edits are measured against the input after lowercasing and removing punctuation. Empty or punctuation-only transcripts fail.
* A reference error count above 20% of input words fails as inconclusive. Extra LiteRT errors must be at most 5% of all input words.

The report records both transcripts and the numbers for each sentence. The evidence folder retains requests, patches, audio and scores. A passing check reports `converted_pass`. A failed check reports `converted_gate_failed` and exits 1. Lock replay uses `--no-gate`, reports `built` and compares sizes and digests of the shipped files.

```sh
uv run --frozen python scripts/verify_lock.py out/caramel/caramel-2.lock.json
```

## Linux CPU results

On a Ryzen 7 5800X, both recipes matched the reference's 147 patches. All eight final latent arrays were identical to the reference for each recipe (minimum cosine 1.000000). Whisper counted six word edits in 71 words (8.45%) for the reference and for each recipe. The transcripts differed on the bread sentence. Whisper heard “and” in the reference and “in” in each LiteRT recording where the prompt said “on”.

The sixteen files listed in each lock total 2,421,696,336 bytes for fp16 and 4,413,465,160 bytes for float32. The int8 trial scored 0.957283 on the first sentence, below the 0.99 minimum, so the converter excludes it.

| Sentence in gate order | Voice | Words | Patches on all paths | Reference edits | fp16 edits | float32 edits |
|---|---|---:|---:|---:|---:|---:|
| Train | Female | 8 | 13 | 1 | 1 | 1 |
| Window | Male | 9 | 20 | 1 | 1 | 1 |
| Dog | Female | 9 | 20 | 2 | 2 | 2 |
| Hesitation | Male | 10 | 19 | 1 | 1 | 1 |
| Bag | Female | 9 | 16 | 0 | 0 | 0 |
| Bread | Male | 8 | 20 | 1 | 1 | 1 |
| Beach | Female | 9 | 17 | 0 | 0 | 0 |
| Music | Male | 9 | 22 | 0 | 0 | 0 |

## Android flow check

The largest per-step graph is `flow.tflite`. Its first call on the first sentence supplies `check/flow.input.npz` and `check/flow.reference.npy` from float32 LiteRT. The shared native runner invokes `serving_default` once and returns both velocity branches. The check requires finite values and cosine at least 0.999.

Build the runner from this checkout with `ANDROID_NDK_HOME` set, LiteRT source at `e017548d4fb39670fff2d0bb19293b94ad3fcfe2` and matching arm64 libraries in `$LIBS` (`libLiteRt.so`, plus `libLiteRtClGlAccelerator.so` for GPU).

```sh
irodori_tts_work/phone/build.sh android "$LITERT_SOURCE" "$LIBS" out/phone
export CARAMEL_RUNNER="$PWD/out/phone/dit" CARAMEL_RUNNER_LIBS="$LIBS"
caramel_tts_work/phone_check.sh "$SERIAL" out/caramel cpu fp16
```

Use `cpu` or `gpu` and the folder's variant, `fp16` or `float32` (alias `f32`). GPU requires full delegation. The result goes to `check/phone_<variant>_<backend>.json`. Exit codes are 0 for pass, 1 for execution or comparison failure and 2 for usage or missing prerequisites. The native check has only been run on Linux CPU. No phone result is claimed.

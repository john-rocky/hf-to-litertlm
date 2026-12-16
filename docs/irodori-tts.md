# Irodori-TTS v5 Small

From the converter checkout with Git, uv and Python 3.12, run

```sh
uv run --frozen python scripts/convert.py Aratako/Irodori-TTS-v5-Small --revision 041d283300abd513046421c706165700e0b2c1dd --task tts --out out/irodori
```

For another checkpoint, replace the Hub ID and revision. The revision is required. The command records the resolved commit. Without `--task tts` the route is selected when the checkpoint has the Irodori tokenizer folder and a header with both Irodori configs (see Selection). Add `--check` to stop after inspection, or `--recipe float32` to ship the full-precision graphs. The default, `fp16`, stores most constants in half precision and computes in float. Some tables and scales stay in float32. Other recipes are refused.

## Selection

Before downloading weights, the converter reads the length and then the JSON header of `model.safetensors` with HTTP byte ranges. If this first read fails, or the header lacks `config_json` or `text_encoder_config_json`, the route is not selected and the converter handles the checkpoint as it would any other. Otherwise the route checks both embedded configs and all tensor names, dtypes and shapes against [the v5 Small inventory](../irodori_tts_work/structure.json). The checkpoint also supplies `tokenizer/tokenizer.json` and `tokenizer/tokenizer_config.json`. The converter verifies the files against the Hub tree at the resolved revision. The [isolated project](../irodori_tts_work/pyproject.toml) uses its own frozen uv lock and [source digests](../irodori_tts_work/sources.json) for the upstream runtime, Japanese DACVAE weights and Whisper.

| Header | DiT | Host sampler |
|---|---|---|
| `rf_velocity`, 32 outputs | `dit_velocity.tflite` | 40 Euler steps with classifier-free guidance |
| `meanflow`, 32 outputs and three `delta_cond_module` weights | `dit_meanflow.tflite` | Four steps with `delta_t` |
| `rf_velocity`, multiple 32-channel heads | `dit_pdd.tflite` | One conditional call per head, no extra guidance |

The [two-step](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step/blob/13233a00063cfd5fd7b8252fcc9a489771fba70e/README.md) and [four-step](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step/blob/a18e2a2f21398e3b870af86110804d551a6d216c/README.md) PDD checkpoints retain the RF config and omit a sampler name. The route infers PDD from `out_proj` width. A wider projection must have exactly `32 × steps` outputs with a matching bias and a step count dividing 128. The sampler reads every `128 / steps` entry of the cards’ 129-point cosine grid from one to zero and uses head `i` at step `i`. An unrelated distillation with identical metadata and shapes is indistinguishable at inspection. The speech check is still required for a pass.

## Files and inference

The output directory holds the text, caption, duration, speaker, DACVAE encoder and DACVAE decoder graphs, one DiT, `duration_layout.npz`, the tokenizer, host code and license. The DiT signatures are `frames_250`, `frames_750` and `frames_1500`. In the DiT, rotary computation stays at rank four or lower. The two position tables use `EMBEDDING_LOOKUP` and keep float32 storage. The host decodes 48 kHz mono audio in 250-frame windows. The conversion fails if any of these files is missing.

```sh
uv run --frozen --project irodori_tts_work python out/irodori/irodori_tts_litert.py \
  --model-dir out/irodori --text '今日は朝からとてもいい天気です。' --seed 0 --out speech.wav
```

For PDD use `irodori_pdd.py` in the same folder. It imports the shared runner. Both accept `--style-caption` and `--ref-wav`. Only use voices you have permission to use. MeanFlow does not take a voice caption. The conversion and the reference run omit the optional SilentCipher watermark.

## Speech check

The CPU reference runs the pinned author runtime in float32, with the cards’ model and sampler replacements for PDD. Eight original Japanese sentences use seed zero. One has a style caption and the last uses the first reference WAV as a speaker sample. Each run predicts its own duration. When the predicted lengths agree, LiteRT starts from the reference run's saved noise. When they differ, the check fails.

* Every frame count must match. Each final latent cosine must reach 0.9999 for the float32 graphs and 0.99 for the fp16 graphs.
* Whisper large v3 turbo transcribes the reference and shipped WAVs on CPU with Japanese selected and greedy decoding. Both transcripts are scored against the input with character edit distance after NFKC, punctuation and whitespace removal. Kanji and kana remain distinct. An empty transcript, or one with punctuation only, fails the check.
* Reference errors above 20% of all input characters make the result inconclusive and fail the check. The shipped total may exceed the reference total by at most 5% of the input characters.

`convert_report.json` contains the per-sentence frames, cosines, transcripts and edit counts. The named evidence directory keeps requests, noise, latents and audio. Only a conversion that passes this check reports `converted_pass`. A failed comparison of a complete folder reports `converted_gate_failed` and exits 1. Lock replay uses `--no-gate`, reports `built` and compares artifact sizes and SHA-256 digests.

```sh
uv run --frozen python scripts/verify_lock.py out/irodori/Irodori-TTS-v5-Small.lock.json
```

## Android DiT check

During the speech check, the first conditional call of the float32 LiteRT DiT on Linux supplies `check/dit_250.input.npz` and `check/dit_250.reference.npy`. The native runner loads the named inputs with their original dtypes, invokes `frames_250` once and returns the complete projection, including all heads for PDD. The comparison requires finite values and cosine at least 0.999.

Build on Linux with `ANDROID_NDK_HOME` set. Use the LiteRT headers at `e017548d4fb39670fff2d0bb19293b94ad3fcfe2` and compatible arm64 libraries in `$LIBS` (`libLiteRt.so` and, for GPU, `libLiteRtClGlAccelerator.so`).

```sh
irodori_tts_work/phone/build.sh android "$LITERT_SOURCE" "$LIBS" out/phone
export IRODORI_RUNNER="$PWD/out/phone/dit" IRODORI_RUNNER_LIBS="$LIBS"
irodori_tts_work/phone_check.sh "$SERIAL" out/irodori cpu fp16
irodori_tts_work/phone_check.sh "$SERIAL" out/irodori gpu fp16
```

Use the variant of the supplied folder, `fp16` or `float32` (`f32` also accepted). The result is `check/phone_<variant>_<backend>.json`. The script deletes an earlier result with that name before it checks its prerequisites. On the phone it uses a new folder under `/data/local/tmp`, or the one named by `IRODORI_REMOTE_DIR`. It deletes that folder and everything in it before and after the run. Exit 0 means pass, 1 means execution or comparison failed, and 2 means bad arguments or missing prerequisites. No phone measurements were made.

## Linux measurements

The four pinned headers gave the following results. Each projection has 1,280 input channels.

| Checkpoint | Revision | Tensors | Output channels |
|---|---|---:|---:|
| Aratako/Irodori-TTS-v5-Small | `041d283300abd513046421c706165700e0b2c1dd` | 1,027 | 32 |
| Aratako/Irodori-TTS-v5-Small-MF | `c11b228953b63bd2d6eaaa214045988ed954c42e` | 1,030 | 32 |
| dena-ai/Irodori-TTS-v5-Small-PDD-4step | `a18e2a2f21398e3b870af86110804d551a6d216c` | 1,027 | 128 |
| dena-ai/Irodori-TTS-v5-Small-PDD-2step | `13233a00063cfd5fd7b8252fcc9a489771fba70e` | 1,027 | 64 |

For RF, the published fp16 casting policy predicted 66.49676 frames for 「温かいお茶を飲んで休みましょう。」. Float32 LiteRT predicted 66.50587. Rounding changed the length by one frame and failed the check. The fp16 route keeps the text encoder’s rotary tables and RMSNorm scales in float32. That brought the estimate to 66.50435 and increased the text graph by 131,840 bytes. The text encoder therefore differs from [the published hashes](../irodori_tts_work/SHA256SUMS.published). The caption, speaker, duration and both codec graphs match. The original reproduction script still uses its original casting policy.

The table has one timed conversion per checkpoint, with the default fp16 recipe on eight CPU cores. The codec and Whisper were already downloaded, and so were all checkpoints except MF. The frame counts matched the reference on all eight sentences in every run. The transcripts had no character errors for the reference or for the fp16 graphs, over 120 characters per checkpoint. The last column is one native Linux CPU call of the fp16 DiT through the phone runner, compared with the float32 output.

| Checkpoint | Lowest latent cosine, float32 | Lowest latent cosine, fp16 | Wall time | Peak RSS | Native DiT cosine |
|---|---:|---:|---:|---:|---:|
| Aratako/Irodori-TTS-v5-Small | 0.9999999994 | 0.998399 | 42:46 | 6.83 GiB | 0.9999999 |
| Aratako/Irodori-TTS-v5-Small-MF | 0.9999999988 | 0.999344 | 39:33 | 6.84 GiB | 0.9999998 |
| dena-ai/Irodori-TTS-v5-Small-PDD-4step | 0.9999999999 | 0.999956 | 41:28 | 6.84 GiB | 0.9999999 |
| dena-ai/Irodori-TTS-v5-Small-PDD-2step | 0.9999999997 | 0.999707 | 42:28 | 6.83 GiB | 0.9999997 |

A replay of the PDD-4step lock rebuilt 13 of 13 artifacts with the same SHA-256. Eight short sentences compare the conversion with its source. They do not measure general speech quality.

Comparing tensor hashes with RF showed that all 467 changed or added MeanFlow tensors belonged to the DiT. On 「駅の近くに新しい店ができました。」 the initial fp16 MeanFlow trial gave a latent cosine of 0.98011533. Keeping DiT query, key and output RMSNorm scales and timestep frequencies in float32 increased this to 0.99934431 on the same input. The route uses that policy for the few-step graphs. It leaves the DiT linear weights in fp16.

# Chotu-TTS streaming English speech

[KingNish](https://huggingface.co/KingNish) publishes Chotu-TTS with one stateful ONNX graph. For v0.2, KingNish credits [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) as the base model. v0.3 declares no base. Its [114 phoneme IDs](https://huggingface.co/KingNish/Chotu-TTS-v0.3/blob/f3b54cf7c861d5bc3e5c64942873edb71480dba8/vocab.json) match every entry in the [Kokoro-82M vocabulary](https://huggingface.co/hexgrad/Kokoro-82M/blob/f3ff3571791e39611d31c381e3a41a3af07b4987/config.json).

The [v0.3 card](https://huggingface.co/KingNish/Chotu-TTS-v0.3/blob/f3b54cf7c861d5bc3e5c64942873edb71480dba8/README.md) declares Apache-2.0 in its YAML metadata and under “License & Citation”. The [v0.2 card](https://huggingface.co/KingNish/Chotu-TTS-v0.2/blob/963865020c53b8fb08c2d8bdf7569f0e382609e9/README.md) does so in the metadata and “License and Credits”. Both lack a standalone license file. The converter copies a checkpoint LICENSE when present. Otherwise it requires both Apache declarations and includes the standard Apache-2.0 text.

From the checkout with Python 3.12 and uv, run

```sh
uv run --frozen python scripts/convert.py KingNish/Chotu-TTS-v0.3 --revision f3b54cf7c861d5bc3e5c64942873edb71480dba8 --out out/chotu
uv run --frozen python scripts/verify_lock.py out/chotu/Chotu-TTS-v0.3.lock.json
```

A revision is required. Task selection is automatic or explicit with `--task tts`. The default recipe is `float32`. Add `--recipe int8` for symmetric per-output-channel storage of large learned vocoder projections. The writer identifies them from vocoder weights and biases or from convolutions downstream of the streaming caches. The graph dequantizes those filters to float32. The duration predictor stays in float32 because its rounded frame counts determine the chunk lengths.

`--check` screens the config, file list and license before fetching weights. Conversion verifies selected files against the pinned Hub tree, then checks the ONNX interface, paired state shapes, opset and operator forms. The converter reads the standalone float32 graph, JSON and voice data without loading checkpoint Python or pickles. An int8-only release lacks the reference and is refused. ONNX, ONNX Runtime, Misaki, the English spaCy wheel and the speech scorer use the separate [frozen project](../chotu_tts_work/pyproject.toml).

The writer emits LiteRT built-ins. It folds an exact error-function GELU and rewrites finite scalar mask fills below −10,000 to −10,000 only on paths through a selection and additive attention mask to softmax. The reference runs the unchanged float32 graph.

## Use the folder

Voice files come from the pinned Chotu-TTS repository and are excluded from the published bundle.

After `converted_pass`, copy only the six paths in `convert_report.json`’s `publish` list. These are `stream.tflite`, `stream.py`, `config.json`, `vocab.json`, `voices.json` and `LICENSE`. Keep the lock and report locally. Never publish the whole output folder. The private `check/` inputs contain voice vectors and `gate-*/` contains test recordings. The converter rejects stray binary voice files and copies of checkpoint vectors outside the two phone inputs.

The Python loop needs NumPy and ai-edge-litert. With `--voice NAME` (defaulting to the first voice), huggingface_hub fetches just that file anonymously into the normal Hub cache. The runner checks its size and SHA-256 against `voices.json` on every use. Offline, use a previously cached name or pass `--voice-file PATH` with 224 finite little-endian float32 values (896 bytes). Local files use American English for text input.

Supply IPA with `--phonemes` or a complete token sequence with `--ids`, including any boundary tokens. English `--text` additionally needs Misaki English and the spaCy model.

```sh
uv run --frozen python out/chotu/stream.py --phonemes 'hˈI!' --voice af_heart --out hi.wav
uv run --frozen python out/chotu/stream.py --ids 0 50 156 25 5 0 --voice-file /path/to/local.f32 --out ids.wav
uv run --frozen --project chotu_tts_work python out/chotu/stream.py --text "Please close the window." --out speech.wav
```

The runner yields mono 24 kHz samples for each commit and writes PCM16 WAV. The fixed-window config uses its predictor BOS and EOS IDs (both zero), commit size and lookahead (8 and 8 for v0.3). The two-stage streaming config uses bare phoneme IDs, a first commit and halo (4 and 4 for v0.2), then steady values (64 and 8). The last window and commit shrink to fit the remaining IDs.

## Automatic speech check

The gate alternates the first female and first male voices in config order over [ten English sentences](../chotu_tts_work/sentences.json). Each sentence starts with zero states. ONNX Runtime CPU and LiteRT CPU feed back their own outputs. Every chunk must have the same sample count. Pooled SNR uses the sum of float64 signal and error energies across the joined utterances, without shifting or trimming. The minimum is 45 dB for float32 and 30 dB for int8. The check requires finite outputs and audits LiteRT float constants and intermediate tensors against ±65,504 with delegates disabled and tensors preserved.

[Caramel's pinned Whisper large v3 turbo](../caramel_tts_work/sources.json) transcribes both streams greedily in English on CPU after resampling to 16 kHz. Word edits use lowercase text with punctuation removed. More than 20% reference errors fails as inconclusive. Extra LiteRT errors may be at most 5% of all words. The report includes both transcripts, chunk lengths and scores. The gate directory holds the float waveforms as NumPy arrays. A passing conversion reports `converted_pass`. Lock replay skips scoring, reports `built` and compares every shipped artifact.

## Linux x86-64 CPU results

On 2026-12-19, Intel Core Ultra 9 386H, ONNX Runtime 1.32.0 and LiteRT 2.4.1, the gate used `af_heart` and `am_adam`. The native column covers only the shortest and longest sentences on Linux CPU.

| Release | Recipe | Graph bytes | Matched chunks | Pooled dB | ONNX edits | LiteRT edits | Native chunks | Native dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v0.3 | float32 | 3,721,708 | 94/94 | 59.26 | 0/148 | 0/148 | 33/33 | 57.08 |
| v0.3 | int8 | 2,733,560 | 94/94 | 38.78 | 0/148 | 0/148 | 33/33 | 37.96 |
| v0.2 | float32 | 3,506,444 | 22/22 | 51.69 | 3/148 | 3/148 | 6/6 | 48.39 |

The two-stage model uses ordinary 1D convolutions as well as depthwise ones, multi-axis slices and insertions, and a copied batch dimension when flattening. It needs no GELU rewrite. Whisper's three edits on each stream were “Bye” for “Hi”, “10” for “ten” and “but” for “Would”.

```sh
uv run --frozen python scripts/convert.py KingNish/Chotu-TTS-v0.2 --revision 963865020c53b8fb08c2d8bdf7569f0e382609e9 --out out/chotu-two-stage
```

## Native streaming check

Use the LiteRT 2.4.1 C++ SDK, the matching arm64 `libLiteRt.so` and Android NDK r29. Set `ANDROID_NDK_HOME` to the NDK root on a Linux x86-64 host, `LITERT_SOURCE` to the unpacked SDK root and `LIBS` to the library directory.

```sh
chotu_tts_work/phone/build.sh android "$LITERT_SOURCE" "$LIBS" out/phone
export CHOTU_RUNNER="$PWD/out/phone/stream" CHOTU_RUNNER_LIBS="$LIBS"
chotu_tts_work/phone_check.sh "$SERIAL" out/chotu cpu float32
```

The builder also accepts `linux` with the Linux library. The phone script accepts `float32` (alias `f32`) and `int8`. Only CPU is supported. `CHOTU_REMOTE_DIR` can name a fresh scratch directory directly under `/data/local/tmp`. It replays the shortest and longest gate sentences from `check/`, checking every chunk length, finite outputs and the same pooled SNR floors. The result is `check/phone_<variant>_<backend>.json`. Exit codes are 0 for pass, 1 for execution or comparison failure and 2 for usage or missing prerequisites.

On 2026-12-19 the script passed on a Pixel 8a CPU with one thread, using the folders from the table above.

| Release | Recipe | Phone chunks | Phone dB |
|---|---|---:|---:|
| v0.3 | float32 | 33/33 | 48.80 |
| v0.3 | int8 | 33/33 | 37.55 |
| v0.2 | float32 | 6/6 | 53.61 |

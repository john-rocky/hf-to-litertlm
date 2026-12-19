# Speech recognition routes

[Granite Speech 4.1 2B NAR](granite-nar.md) has its own pinned route. It writes LiteRT graphs and a
CPU host for a CTC draft and a single bidirectional edit pass. The Speech2TextMetadata instructions
below apply to Whisper, Parakeet and Cohere.

## Qwen3-ASR audio bundles

```bash
uv run --frozen python scripts/convert.py Qwen/Qwen3-ASR-0.6B-hf \
  --revision 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c --task asr --out out/qwen-asr
uv run --frozen python scripts/verify_lock.py out/qwen-asr/Qwen3-ASR-0.6B-hf.lock.json
```

The same command accepts another repo and revision. `model_type: qwen3_asr` also selects this route
automatically. It writes one audio-in `.litertlm`, `convert_report.json`, a replayable lock and
`asr_gate.json`. Use LiteRT-LM's conversation API with one audio item. The standalone MediaPipe
instructions below apply to other architectures.

The entry check requires the native transformers `Qwen3ASRForConditionalGeneration` layout with
top-level Qwen3 text and Qwen3-ASR encoder configs, an audio processor, the repo's own
`tokenizer.json` and a usable audio chat template. The model must have one `model.safetensors` or
a complete set of indexed safetensors shards. A streaming config changes how the encoder sees
time. Extra PyTorch or safetensors weight files outside the checkpoint can implement additional modules.
The command refuses both before fetching weights.
The same applies to pre-quantized weights, remote code without a native class and incompatible
configs. `--check` loads the processor and constructs a model on the meta device without weights.
A successful entry check cannot establish the contents of uninspected tensors.

The root lock supplies the exporter and both CPU inference engines. The ASR lock supplies only
Parquet and WAV preparation. The [original recipe](../qwen3_asr17_work/REPRODUCE_entry.md)
uses the LiteRT prompt (no system turn) and a generic audio placeholder. The LM uses dynamic
int8, a separate int8 embedder, prefill 128 and context 1024. The fp16-weight encoder takes
30 seconds of 16 kHz mono PCM in 160-sample frames. It computes the log-mel in float32 in the graph and
emits 390 feature rows plus their mask. LiteRT Torch 0.11.1 already implements the block-diagonal
attention mask. The 13 tokens per 100-frame convolution chunk yield 104 tokens per attention
window with `n_window_infer=800`.

For a short utterance the runtime supplies a uint8 `segment_mask` alongside the zero-padded PCM.
The encoder reflects the right edge for the last centered FFT, zeros padded mel frames, masks
invalid attention keys within those windows and emits the valid rows in a uint8 `mask`.
Three stride-two convolutions restart at each 100-frame chunk. A final chunk with `r` frames
contributes `ceil(r / 8)` tokens. This keeps the fixed 30 s graph while giving the LM only the
clip's tokens. The runtime counts a final partial 10 ms frame as one frame. The source processor
discards the incomplete hop, so there can be a boundary difference. There is no streaming or
long-form stitching.

### Paired CPU check

* Use the 73 [LibriSpeech dummy](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy)
  recordings pinned in `asr/smoke.py`. If the first card language is non-English and covered by
  [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
  (CC BY 4.0), also take the first 30 test recordings in ascending numeric ID order. Repeated IDs
  represent different recordings. Break ties by dataset row order and keep the file name.
  `asr/fleurs_test.json` pins the revision and test parquet SHA-256 values. Verify both datasets
  before decoding. Convert to the same PCM16 WAV for both engines. List clips over 480,000 samples
  in `excluded` and omit them from both scores without replacement.
* LiteRT-LM 0.20.1 runs CPU audio and text with a fresh conversation per recording, top-k 1,
  top-p 1 and temperature 0. Check the actual runtime render. Run transformers in float32 on
  CPU on the unpadded clip, greedy with one beam, once with that render and once with the source
  processor's own chat template. Extract features separately for each recording before
  batching both prompts for up to six similar-length clips. Pad text on the left and mel
  frames on the right, with masks. Source timings include the whole batch.
  Use up to 512 new tokens throughout. Keep raw replies and score
  the transcript after `<asr_text>` when present. The second source run is diagnostic.
* Use the same normalization on labels and all hypotheses. English uses `smoke.words`.
  For other languages apply Unicode NFKC and lowercase. For Chinese, Cantonese, Japanese, Thai,
  Khmer, Lao and Burmese remove punctuation, separators and whitespace and count characters.
  Else split words on characters outside Unicode letters, marks and numbers, preserving vowel
  signs. Use FLEURS `raw_transcription`. Rates are total Levenshtein edits divided by total
  reference units, separately per language. Also report edits against the source model, equal
  normalized transcripts and exact text matches.
* Every language must have complete paired results. The bundle rate must be at most the
  same-prompt source rate plus 0.01 absolute. No empty bundle transcript when the source has
  text. No clip above 0.5 error when the source is at or below 0.5. Compare integer counts
  before rounding. A source rate above 0.3 also fails: agreement with a source that is wrong that often
  under this prompt says little. Some fine-tunes expect a language name or a style instruction.

Only the full passing check yields `converted_pass` (exit 0). `--smoke` checks one English clip
and `--no-gate` builds only, as used by lock replay. A comparison failure retains the bundle,
lock and scores and exits 1. Refusals exit 2 and operational failures exit 3.

## A standalone ASR checkpoint → one `.litertlm` with Speech2TextMetadata

`scripts/convert.py` has a second route next to the LLM one. Given a standalone speech recognition
checkpoint (Whisper, Distil-Whisper, Cohere Transcribe or Parakeet TDT), it writes one `.litertlm`
file in the form of litert-torch
[PR #1426](https://github.com/google-ai-edge/litert-torch/pull/1426) ("Package standalone ASR models into
.litertlm with Speech2TextMetadata", merged 2026-11-04 as `9770582`): a Speech2TextMetadata section, the repo's
own tokenizer and one `.tflite` with `encode` and `decode` signatures (also `decode_1` for Parakeet TDT).
It gates the file by transcribing LibriSpeech clips through MediaPipe's
`AudioTranscriber` on the CPU. No NeMo: the graphs are plain PyTorch modules over the transformers checkpoint.
Cohere Transcribe 2 (model_type `cohere_asr_v2`) takes the same route into LiteRT-LM's Whisper type
(section [Cohere Transcribe 2](#cohere-transcribe-2-cohere_asr_v2-the-whisper-type)).

```bash
uv run python scripts/convert.py nvidia/parakeet-tdt-0.6b-v3 --smoke   # model_type parakeet_tdt takes the route by itself
uv run python scripts/convert.py <org>/<parakeet-tdt finetune> --task asr
uv run python scripts/convert.py openai/whisper-small.en --smoke
uv run python scripts/convert.py CohereLabs/cohere-transcribe-2.0-nano  # model_type cohere_asr_v2, the Whisper type
uv run python scripts/convert.py nvidia/parakeet-tdt-0.6b-v2         # a .nemo-only repo (NeMo's format)
# -> out/<name>/<name>_int8.litertlm, <name>.lock.json, convert_report.json, asr_gate.json
```

On Linux, MediaPipe's native library links `libEGL.so.1` and `libGLESv2.so.2` and the package imports
OpenCV, which links `libGL.so.1`; a headless server may not have them (Debian/Ubuntu:
`sudo apt-get install -y libegl1 libgles2 libgl1`). Before the export, the route
checks that the library loads (`asr/smoke.py --preflight`) and names the packages when it does not.

### Comparing Speech2TextMetadata bundles with their checkpoints

The default check uses all 73 English LibriSpeech recordings. `--smoke` applies the same rules to
the first recording. `--check` stops after entry checks and `--no-gate` builds and locks only.
`scripts/verify_lock.py` replays the build with `--no-gate` and compares bytes. It needs no
reference environment.

`asr/smoke.py` verifies the pinned LibriSpeech dummy parquet, runs a fresh CPU AudioTranscriber
for each recording and saves the same unpadded mono float32 samples for `asr/original.py`.
The original runs on CPU in float32, greedy with one beam, on each whole recording. Windowing
errors in the runtime count against the bundle. The reference checks the decoder prefix against
the packed prompt.

| Checkpoint | Original | Environment |
|---|---|---|
| Whisper | No timestamps. Force English transcription on multilingual checkpoints. English-only checkpoints omit both extra tokens. | Root transformers 5.14.1 |
| Parakeet TDT | Start on the blank, preserve repeated tokens. A NeMo import uses its mapped transformers checkpoint and SentencePiece tokenizer. Native transformers cannot reproduce NeMo local attention. | `asr/reference`, extra `audio`, transformers 5.14.1 with librosa |
| Cohere Transcribe | `processor(audio, language="en", sampling_rate=16000)` | Same as Parakeet |
| Cohere Transcribe 2 | `processor.apply_transcription_request(audio, language="en")` with the repo's chat template and alignment tokenizer | `asr/reference`, extra `cohere-v2`, transformers 5.27.1 |

The route installs only the selected extra from the reference lock, on demand. The export
still uses the root lock. The bundle and AudioTranscriber use `asr/uv.lock`.

`scripts/paired_asr.py` scores the two texts with the [Qwen3-ASR rules](#paired-cpu-check).
The bundle may make at most one extra word error per hundred reference words across the set.
It must retain text wherever the original has text. A clip may exceed 50% WER only if the
original also exceeds 50%. The original must have at most 30% WER overall. All comparisons
use integer counts. A missing or duplicate recording prevents a verdict.

`asr_gate.json` keeps `wer`, `bar` (original WER plus 0.01), `pass` and `clips`. Each clip
has the label (`reference`), original text (`original`), bundle text (`text` and `litert`),
edits against the label and `vs_original` edits between the two. `languages.en` includes the
unrounded rates, identical word sequences (`identical`), literal matches (`exact_text`) and failures.

Only a full pass yields `converted_pass`. A one-clip pass yields `smoke_pass` and a build alone
yields `built` (all exit 0). A failed comparison retains the lock and transcripts and exits 1
(`converted_gate_failed` or `smoke_failed`). Refusals exit 2. If the original cannot run, the
report says `failed` with `gate.comparison` set to `not_compared` and exits 3.
Historical measurements below used the previous absolute WER limits.

## Which runtime reads the file (checked 2026-11-03)

| runtime | reads it? | how we know |
|---|---|---|
| MediaPipe `AudioTranscriber`, pip `mediapipe` 1.2.0 (PyPI 2026-10-27; macOS arm64, Linux, Windows wheels), CPU | yes | run on a Mac (M4 Max): litert-community's own `parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm` and this route's file, the same clips (table below). The same task exists for Android (`com.google.mediapipe:tasks-audio`), iOS / macOS and Web per that model card; not run here |
| LiteRT-LM v0.19.0 `OmniEngine` / `omni_runner` (C++, built from source) | yes, by the source | `omni/omni_registry.cc` merges the file's Speech2TextMetadata into the session; `omni/speech2text/parakeet_tdt.cc` registers `parakeet-tdt-0.6b-v3`, `parakeet-tdt` and two int8 names. It picks the model by `--model_name` or by a registered name inside the file name, so this route names the file `<repo name>_int8.litertlm` (`parakeet-tdt-0.6b-v3_int8.litertlm`). Not built or run here |
| `litert-lm` 0.19.0 (pip: Python API and the `litert-lm` CLI) | no | `python/litert_lm/` at v0.19.0 and at main (2026-11-03) has no speech-to-text entry point |
| litert-lm-builder 0.18.0 (historical) | cannot write it | 0.18.0 has no `add_speech2text_metadata` and no Speech2TextMetadata proto; 0.19.0 (PyPI 2026-10-28) has both |

The packer retains litert-lm-builder 0.19.0 for byte-compatible replay. The root lock now
provides litert-lm and litert-lm-builder 0.20.1, litert-torch 0.11.1, torch 2.13.0 and
transformers 5.14.1.

## What the route accepts

| model_type | route | why |
|---|---|---|
| `granite_speech_nar` | [LiteRT graphs and host](granite-nar.md) | pinned IBM checkpoint only, float32, int8 or mixed int4 |
| `parakeet_tdt` (transformers `ParakeetForTDT`) | converted | nvidia/parakeet-tdt-0.6b-v3 and finetunes saved with transformers |
| `cohere_asr_v2` (Cohere Transcribe 2) | converted, as the Whisper type | CohereLabs/cohere-transcribe-2.0-nano (run); -2.0 has the same model_type (not run); the section [Cohere Transcribe 2](#cohere-transcribe-2-cohere_asr_v2-the-whisper-type) |
| `cohere_asr` (Cohere Transcribe 03-2026 and its finetunes) | converted, as the Whisper type | `asr/export_cohere_asr.py` over transformers 5.14.1's own `CohereAsrForConditionalGeneration`; the gated Cohere repos (03-2026, arabic-07-2026) stop at convert.py's gated check; the section [Cohere Transcribe 03-2026](#cohere-transcribe-03-2026-cohere_asr) |
| `parakeet_ctc` | refused | an encoder-only CTC graph (`TF_LITE_AUDIO_ENCODER`); this route exports TDT only so far |
| `parakeet_rnnt` | refused | RNN-T without durations; the v0.19.0 Parakeet runtime decodes TDT logits |
| `whisper` | converted, as the Whisper type | [Whisper and Distil-Whisper](#whisper-and-distil-whisper), English transcription at 80 or 128 mel bins. Float32, dynamic int8 (default) and blockwise int4 |
| `moonshine` | refused | the route has no Moonshine graph exporter |
| `nemotron_asr_streaming`, `nemotron3_5_asr` | refused | a cache-aware streaming RNN-T: Speech2TextModelType has no entry for it; `nemotron_asr_stream_work/` converts it to plain `.tflite` graphs for a host loop |
| any other, with `--task asr` | refused | not a standalone speech recognition type |
| a `.nemo`-only repo (nvidia/parakeet-tdt-0.6b-v2) | converted, as `parakeet_tdt` | `asr/nemo_to_hf.py` writes the transformers layout from the archive; the section [NeMo `.nemo` repos](#nemo-nemo-repos) |

The export also refuses a `parakeet_tdt` checkpoint the v0.19.0 runtime would read wrong: an encoder
width other than 1024 (`tdt_decoder.cc` reads the encoder frames as numel / 1024), durations other than
0..4 (it reads the last 5 logits of a row as durations, `kNumDurations = 5`, and steps by the duration index), a
blank that is not the last token, or framing other than the runtime's Parakeet default (16 kHz, 25 ms window, 10 ms
hop, n_fft 512, pre-emphasis 0.97). The mel bin count is
not compared with the runtime's default of 128: the bundle's metadata names it (`log_mel_spectrogram_config.n_mels`)
when it is not 128, and the v0.19.0 runtime reads it (`omni/speech2text/asr_session.cc`: `if (l.has_n_mels())
cfg.n_mels = l.n_mels();`; MediaPipe 1.2.0's `AudioTranscriber` runs such a bundle, section [NeMo `.nemo`
repos](#nemo-nemo-repos)). The feature extractor's `feature_size` must equal the encoder's `num_mel_bins` (a processor
config without `feature_size` stands for transformers' default of 80).
A repo without `processor_config.json` (moondream/parakeet-ultra ships `config.json`, the weights and
`tokenizer.json` only) is taken with the default framing and the encoder's `num_mel_bins` as the mel bin count,
and the report says so.

## The Parakeet TDT file

The default export uses a 5 s window, four token slots and the full encoder window. It
leaves the FFT fields unset and scores every decoder row with the original joint log-softmax.
This includes unlisted revisions, forks and mapped NeMo checkpoints.

`PARAKEET_PADDING` in `scripts/asr_route.py` selects measured (repository, full revision)
pairs. Each entry supplies the window in seconds and enables `--infer-padding` in the
exporter. The route records both choices in the export arguments.

### Polish at 8 s

For `shefowl/parakeet-tdt-0.6b-pl` at `7c18d10a360b8e6fdb6cd904d25c07dd737f2413`
the window is 8 s. The Polish selection used the checkpoint's SentencePiece decoder
on IDs strictly between zero and the piece count for the reference. The standard
English gate uses the bundled repository's tokenizer JSON for a transformers checkpoint.

Only 8 s passed the paired rule on both sets. On Polish FLEURS the original,
old 5 s, padded 5 s and padded 8 s had 885, 1,210, 1,173 and 977 word errors
in 14,388 words. On English the same four had 39, 47, 41 and 40 in 1,150 words
(Linux CPU, 2026-12-18).

### NVIDIA v3 at 17 s

For `nvidia/parakeet-tdt-0.6b-v3` at `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`
the window is 17 s. It made fewer errors than the old 5 s export in every language
on new recordings. **It failed the four-language check.** The word error counts,
word totals and paired decisions below were measured on a Linux CPU on 2026-12-19.

| Language | Original | Old 5 s | 17 s | Reference words | Paired rule at 17 s |
|---|---:|---:|---:|---:|---|
| English | 139 | 489 | 146 | 6,830 | Pass |
| German | 187 | 314 | 174 | 3,322 | Pass |
| French | 166 | 395 | 175 | 3,957 | Pass |
| Spanish | 158 | 274 | 197 | 4,028 | Fail |

Spanish stayed within the overall error limit. One recording,
`1751/3165183570881615798.wav`, crossed the per-recording limit of 50%.
The output began in English before returning to Spanish, and errors rose from 0 to 30 in 41 words.
The converter's built-in English gate is a separate check.

On four x86 Linux CPU cores, an earlier 8 s bundle needed a median of 4.8 s of
audio before the first interim text. At 17 s it needed 10.2 s. Peak process memory rose by
about 200 MiB. The same run also measured an 8 s build with the current padding changes.

| NVIDIA int8 window | Audio to first interim text | Peak RSS (MiB) | Bundle bytes |
|---|---:|---:|---:|
| Earlier 8 s | 4.8 s | 1,471.7 | 615,505,200 |
| 8 s with this padding patch | 4.8 s | 1,501.0 | 615,506,288 |
| 17 s | 10.2 s | 1,671.7 | 621,132,592 |

To restore the earlier 8 s
window while keeping padding inference, export to a separate directory.

```bash
uv run --frozen python scripts/convert.py nvidia/parakeet-tdt-0.6b-v3 \
  --revision 541d1f99c6b0c3cd0b11a95167540bb8edefd82b --task asr --recipe int8 \
  --parakeet-window 8 --out out/parakeet-v3-8s
```

The lock records the override in the replay command and `--input-sec 8.0` in
the export arguments. The first 5.86 s smoke clip fits in either window.

### How padding works

- The encoder has no length input. It treats mel columns after the last nonzero column
  as padding. Internal gaps stay in the prefix. A genuine zero suffix is indistinguishable
  from padding. The layer mask keeps key zero visible even for an empty prefix to avoid
  an all-masked softmax. The output mask zeros all frames outside the inferred prefix.
- The decoder interprets every all-zero encoder vector as padding, including a possible
  interior zero. It returns 0 for blank, −1 for other tokens and unmodified duration logits
  on these rows. The two argmaxes are independent. Other rows retain the joint log-softmax.
  Only explicit validity information could distinguish arbitrary genuine zeros.
- The metadata sets `n_fft` to the 400-sample window length and `fft_length` to the
  512-point transform size. At 8 s, `input_milliseconds` is 8000, `n_frames` is 800,
  and the encoder time dimension in all signatures is 100. At 17 s these values are
  17000, 1700 and 213 respectively.
- For these entries the UUID uses the same prefix as the default below, replacing
  `<toolchain id>` with `<graph SHA-256>#<metadata JSON SHA-256>` over the exported
  files. JSON formatting can change it. Use the whole bundle digest to cover the
  tokenizer and packaging too. Lock verification rebuilds using current route decisions.
  Keep the original converter for older locks of a newly listed revision.

### Default 5 s file and field comparisons

Three sections, in the order PR #1426's `package_speech2text_model` writes them:

| # | section | content |
|---|---|---|
| 0 | `Speech2TextMetadataProto` (value 11; litert-lm-builder 0.18.0's schema names the same value `AsrMetadataProto`) | `asr_model_type { parakeet {} }`, `input_milliseconds: 5000`, `log_mel_spectrogram_config { n_frames: 500 }` (and `n_mels` when the encoder's mel bin count is not 128), `decode_statefully_after: 4` (and `decode_start_token_ids: [<blank>]` when the blank is not 8192) |
| 1 | `HF_Tokenizer_Zlib` | the repo's `tokenizer.json` at the pinned commit |
| 2 | `TFLiteModel`, `model_type: tf_lite_encoder_decoder` | the graphs below, int8 weights |

The `.tflite` (shapes for the 5 s window; the same signatures, shapes and dtypes as
litert-community's `parakeet_tdt_0.6b_v3_5s_i8_stateful.tflite`, read back from both files):

| signature | inputs | outputs |
|---|---|---|
| `encode` | `args_0` [1, 128, 500] f32 (the runtime's log-mel, mel-major) | `output_0` [1, 1024, 63] f32 |
| `decode` | `args_0` [1, 1024, 63] f32, `args_1` [1, 4] i32, `args_2` / `args_3` [2, 1, 640] f32 (LSTM h, c) | `output_0` [1, 63, 4, 8198] f32 (log-softmax over 8,192 tokens + blank + 5 durations), `output_1` / `output_2` [2, 1, 640] |
| `decode_1` | the same with `args_1` [1, 1] | `output_0` [1, 63, 1, 8198], the states |

The runtime runs `decode` from zero states on the blank and up to three emitted tokens, then switches to
`decode_1` with the states `decode` returned (`TdtDecoder` in `omni/speech2text/tdt_decoder.cc`).

## Field by field against PR #1426

PR #1426 head `a57c1842` (2026-11-02): `package_speech2text_model` in `core/litert_lm_builder.py`,
`AsrModel.build_speech2text_metadata` in `core/speech/asr_model.py`, `ParakeetTDT.get_speech2text_metadata`
and `_FlattenedJointNet` in `model_ext/parakeet/parakeet_tdt.py`, the defaults in
`exportable_module_config.py`. Values for nvidia/parakeet-tdt-0.6b-v3 with `input_sec` 5 and
`stateful_after` 4 (the litert-community file's window).

| PR #1426 | its value here | this route | same? |
|---|---|---|---|
| `builder.add_system_metadata(Authors = 'ODML')` | `ODML` | `Authors` = `""` (this repo's hand-built bundles write an empty string) | no; the runtime does not read it |
| `uuid`, `creation_timestamp` (builder: `uuid4()`, `now()`) | random | uuid5 of `<repo>@<commit>#asr-int8#<toolchain id>`, the commit's date, so a rebuild gives the same bytes | no; header only |
| `builder.add_speech2text_metadata(<speech2text_metadata.pb>)` | section 0 | the same call, litert-lm-builder 0.19.0 | yes |
| `asr_model_type={'parakeet': {}}` (`ParakeetTDT`) | `parakeet` | `parakeet` | yes |
| `input_milliseconds = round(input_sec * 1000)` | 5000 | 5000 | yes |
| `log_mel_spectrogram_config.n_frames = round(input_sec * mel_frames_per_second)`, `mel_frames_per_second=100` | 500 | 500 | yes |
| `decode_statefully_after = stateful_after` when > 0 | 4 | 4 | yes |
| `**kwargs` (`sample_rate_hz`, `decode_stop_token_id`, ...) | none passed by `ParakeetTDT` | none | yes |
| `decode_start_token_ids` | not written (the runtime's Parakeet default is 8192) | not written while the blank is 8192; written as `[blank]` otherwise | yes for every checkpoint the route has converted |
| tokenizer: `.json` → `add_hf_tokenizer`, else `add_sentencepiece_tokenizer` | `tokenizer.json` | the repo's `tokenizer.json` → `add_hf_tokenizer` | yes; litert-community's section equals nvidia/parakeet-tdt-0.6b-v3's `tokenizer.json` at `541d1f99` byte for byte |
| model type `TF_LITE_ENCODER_DECODER` when the model has > 1 exportable, else `TF_LITE_AUDIO_ENCODER` | encoder_decoder | encoder_decoder | yes |
| `.tflite` = `export_asr_models`: `encode` + `decode` (+ `decode_1` when `stateful_after` > 1) from NeMo's `ParakeetTDT` | the signatures above | the same signatures, shapes, dtypes and log-softmax, from transformers' `ParakeetForTDT` (no NeMo) | contract yes, graph source no |
| `_FlattenedJointNet`: the joint's linear on [B, T·U, H] | flattened | flattened the same way | yes |
| decode tokens `num_tokens = ceil(input_sec·8/32)·32`, cut to `stateful_after` | 4 | 4 | yes |
| LayerNorm as the `odml.group_norm` composite (`AsrLayerNorm`, "for GPU inference") | 120 composites in `encode` | plain LayerNorm ops (MEAN, SQUARED_DIFFERENCE, RSQRT, ...) | no; same arithmetic on the CPU, GPU form not built |
| `quantization_recipe` | litert-community's i8 file: int8 weights on every FULLY_CONNECTED, CONV_2D, DEPTHWISE_CONV_2D, the 24 BATCH_MATMUL constants and the embedding | `dynamic_wi8_afp32` through litert-torch's `quantize_model`: int8 on the same op classes, the same counts (193 / 50 / 27 / 24 in `encode`) | yes by the read-back; the recipe name of the litert-community file is not stated anywhere we read |
| output `model.litertlm` | | `<repo name>_int8.litertlm` | no; MediaPipe chose the model from the content (a copy named `model.litertlm` transcribed the same), `omni_runner` from the name or `--model_name` |

## Which existing code it calls

- `scripts/convert.py`: the Hub fetch, the gated / remote-code / pre-quantized refusals, the download and
  its per-file size and hash check against the Hub tree, the toolchain record, the section identity of the
  output, the lock and the one-line `FAIL <stage>` failures. `scripts/asr_route.py` is the route.
- `parakeet_redux_work/scripts/r2_graphs.py`: the LSTM written as explicit gates (torch's LSTMCell
  arithmetic), here unrolled over the `decode` token slots.
- The parakeet-redux / parakeet-ultra entries of REPRODUCE.md: the transformers `ParakeetForTDT` reference
  without NeMo; the float16 LayerNorm overflow they found applies to a GPU form of this graph, which this
  route does not build.
- `nemotron_asr_stream_work/`: not called (see the table of accepted types).

## Historical 5 s measurements (Mac M4 Max, 2026-11-03)

nvidia/parakeet-tdt-0.6b-v3 at `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`:

- export 44–56 s (`encode` / `decode` / `decode_1` conversion and int8); float32 `.tflite` 2,421,212,992 B,
  int8 613,589,776 B (litert-community's i8 `.tflite`: 614,261,072 B). The whole `--smoke` run took 63 s
  with the files cached, peak resident set 17.2 GB (`/usr/bin/time -l`).
- the bundle: 613,917,456 B, sha256 `06547994cf355b33e3cc6a7e34c0f4152bbc668b1908072f2e4897777da7b51e`, the
  same bytes from every run (the smoke, the 73-clip gate, and `scripts/verify_lock.py` on the gate's lock:
  MATCH, rebuilt in 56 s).
- PyTorch checks on random mel input: float32 `encode` within 9.9e-7 of the PyTorch module, `decode`
  log-probabilities within 5.3e-4 of the checkpoint's own `nn.LSTM` + joint network.
- the smoke clip, LibriSpeech dev-clean 1272-128104-0000 (5.86 s) from
  `hf-internal-testing/librispeech_asr_dummy` at `5be91486`:

  > reference: MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL
  >
  > this route's file: mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.

  0 word errors of 17; litert-community's file gives the same text.
- all 73 clips of that set, each through a fresh `AudioTranscriber` (CPU), one call with
  `end_of_stream=True`:

  | file | word error rate | same text as litert-community's file |
  |---|---:|---:|
  | litert-community `parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm` (`1f78e5eb`) | 0.0609 | — |
  | this route's `parakeet-tdt-0.6b-v3_int8.litertlm` | 0.0626 | 64 of 73 |

  The other 9 differ in punctuation and in 1–2 words. Both files lose words where the runtime's 5 s windows
  meet ("after all" / "after And", a clip that ends mid-phrase); that is the runtime's windowing, the same for
  both. The route's own 73-clip check gave the same 0.0626.

moondream/parakeet-ultra at `73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b` (a finetune of the same
architecture with no `processor_config.json`, so the runtime's default front end): export 55 s, the bundle
613,917,456 B (sha256 `91e7e0589564a46e9fcd1ee058c6a9f38380ea6c1ace527f2648f7dc7d07246f`), the smoke clip

  > Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his God. gospel.

  1 word error of 17 (an extra "God." before "gospel."; the clip spans two of the runtime's 5 s windows),
  WER 0.0588: passes the 0.2 bar.

luvette/parakeet-tdt-0.6b-v3-ca at `0f676795f29671bebba3cf4571cd8f902e54a9a1` (a Catalan finetune of the
same architecture), on an x86-64 Ubuntu 24.04.5 server, CPU only (2026-12-08): the 73-clip gate WER
0.0878. Against the author's model (transformers' `ParakeetForTDT.generate` on the whole clip) on the first
8 clips: 3 texts the same after the gate's normalization, 16 word edits of 198. No word-to-window alignment
was recorded, so how many of the edits come from the runtime's 5 s windows is not known; a 4.8 s clip, inside one
window, gained a trailing "The".

## NeMo `.nemo` repos

A repo with no `config.json`, one top-level `.nemo` file and the Hub tag `automatic-speech-recognition` (its
pipeline tag or a tag) takes the speech recognition route by itself; `--task asr` sends an untagged one. Which model
the archive holds is read only after the download: `--check` accepts such a repo on the tag, and a non-TDT archive
(a Canary, a CTC-only model) is refused after it is fetched. A repo with both `config.json` and a `.nemo` file takes
the `config.json` path; the archive is not read as a fallback for missing weights.
`asr/nemo_to_hf.py` reads three members of the archive into fixed file names (`model_config.yaml`,
`model_weights.ckpt`, and the SentencePiece model at the path the config's `tokenizer.model_path` names, else,
when the config names none, the archive's only `.model` file), writes the transformers `ParakeetForTDT` layout from them and hands that to `asr/export_parakeet_tdt.py`; the
bundle carries the archive's SentencePiece model as its tokenizer. The config fields and the tensor names follow
transformers' own converter (`models/parakeet/convert_nemo_to_hf.py` on its main branch, 2026-12-07, the TDT
part), here on transformers 5.14.1, with one addition: the encoder's feed-forward width comes from the NeMo config
(`d_model × ff_expansion_factor`) instead of transformers' default of 4096, and NeMo's own defaults stand where
the config leaves a field out (a 31-wide convolution kernel, a 20 ms window). Unlike that converter it requires the
durations in the config (`decoding.durations`, `model_defaults.tdt_durations` or the TDT loss's
`tdt_kwargs.durations`; it does not default them to 0..4), reads the labels from the joint's vocabulary first (what
NeMo's `change_vocabulary()` rewrites), and takes the blank as the padding id when the labels have no `<pad>`; like
it, it writes the duration classes into `generation_config.suppress_tokens`.

It converts FastConformer + TDT checkpoints whose encoder transformers' `ParakeetEncoder` computes (relative-
position attention with per-layer biases, depthwise-striding subsampling, batch norm, full attention context, no
causal or reduced convolutions, a centred convolution), whose joint is ReLU (with or without its dropout layer),
whose front end is what the runtime computes (per-feature log power Slaney mel from 0 Hz to half the sample rate,
Hann, the log guard `add` 2^-24, no frame splicing), and whose SentencePiece pieces are the decoder labels in id
order; a hybrid TDT-CTC checkpoint converts its TDT branch. Anything else, and a tensor of another shape, is
refused with its reason (exit 2, `nemo.json`); the framing (window and hop) is checked against the runtime's by
the export. The Parakeet runtime's own limits still apply
(an encoder width of 1024, durations 0..4), so a 512-wide encoder converts and is then refused by the export:
nvidia/parakeet-tdt_ctc-110m at `431a349f3051ab85c22b9b7a2741b5fe77065665` converted to a 17 × 512 encoder and
convert.py exited 2 with `asr_unsupported` (encoder hidden_size 512 != 1024; 2026-12-08).

NeMo's local attention (`self_attention_model: rel_pos_local_attn`, NeMo's `RelPositionMultiHeadAttentionLongformer`)
is read too, with a band of the same width on each side and 0 or 1 global token (`global_attn_separate` false; the
spacing places only the tokens after the first, so it does not matter here). `asr/nemo_to_hf.py` writes the band
and the global token count into the encoder config as `nemo_local_attention`, and `asr/export_parakeet_tdt.py`
computes NeMo's attention in place of transformers' plain one: every query scores the keys inside its band as
`rel_pos` does and the global key once more by content alone, in one softmax (NeMo does not take the global key out
of the band), and the global token's own output is its content-only attention over all keys. The export writes a
window only when it fits the band (63 encoder frames for the 5 s window, against a band of 128 on each side for
nvidia/parakeet-tdt_ctc-1.1b). With 2 or more global tokens NeMo 3.0.0's `_compute_out_global_to_all` reshapes
`[batch, g, heads, d]` after `transpose(0, 1)`, which mixes tokens and heads; with a band wider on one side, NeMo adds
the position terms as if both sides were as wide as the wider one, which is not `rel_pos` inside the band; both kinds
of checkpoint are refused. A plain `rel_pos` encoder whose config carries `global_tokens: 0` (NeMo's
`RelPositionMultiHeadAttention` takes no global arguments) converts as one without those keys.
`asr/check_nemo_local_attention.py` compares one layer with NeMo's own class on random weights (NeMo 3.0.0,
transformers 5.27.0, 2026-12-08: largest difference 2.5e-5 over windows of 5 and 17 frames in a band of 16 on each
side, with 0 and 1 global token, and spacing 1 and 4; `--show-refused` prints the refused forms, which differ by 20
to 35 against outputs up to 39). On nvidia/parakeet-tdt_ctc-1.1b (42 × 1024, band [128, 128], 1 global token), the export's
encoder against NeMo's on the same 5 s of mel features: largest difference 5.6e-6 on a LibriSpeech crop and 2.7e-5 on
random features, where transformers' plain full attention differs by 3.2 and 1.0. Through convert.py (2026-12-08,
the same server, at `675e78684c83ae21e2a8fb042726b66d91b9ba3d`): converted_pass, the 73-clip gate WER 0.0513; NeMo
3.0.0's own transcripts of the same clips WER 0.0322; the bundle gives NeMo's text on 49 of the 73 clips after the
gate's normalization (42 word edits of 1,144); the float32 graph decodes the same greedy tokens as the PyTorch
modules; bundle 1,048,029,200 B, sha256 `81496ebf…`; peak resident set 28.86 GB (28,182,508 KiB), 9:25.

Measured (2026-12-08, the same server): nvidia/parakeet-tdt-0.6b-v2 at `c00e38779b028d48624b08ab3d9909952db43901`
(`parakeet-tdt-0.6b-v2.nemo`, sha256 `d99e39955c9d3d0350d8fb7c75e40c64a2b2eaeb003883d7c941fd2e8747b28c`): the archive
converted to vocabulary 1,025 (blank 1024), a 24 × 1024 encoder and durations 0..4, every TDT weight mapped (2
featurizer tensors skipped). The bundle (604,336,912 B, sha256
`32f3c60dd81ccf1f47b7842e3567a5932d0ab42fe6952fed4a9ac19f8f06a765`) passed the 73-clip gate at WER 0.0313. NeMo
3.0.0's own `transcribe` of the same 73 clips (the whole clip at once, greedy, CPU) gives WER 0.0287; the bundle's
text is the same as NeMo's on 57 of the 73 clips after the gate's normalization, 20 word edits of 1,147. Peak
resident set 16.16 GB (15,779,492 KiB), 3:46 for the whole run.

nvidia/parakeet-tdt-1.1b at `53276c6469d1f17a1352e30c4d11be3d0d7e9575` (`parakeet-tdt-1.1b.nemo`, sha256
`9c563d52bdffeacbac0c5b894fdea9be82fea3a6bd8bb8018ff57888e2b5d988`; 2026-12-08, an x86-64 Linux host with 16 vCPUs): 80 mel
bins, vocabulary 1,025 (blank 1024), a 42 × 1024 encoder, durations 0..4. The bundle (1,047,690,480 B, sha256
`05dc2b82b5cee3e79ceabb2f9ef748a0824badd9c438d06dd5551f2c001a3cc5`) carries `n_mels: 80` in its metadata and its
`encode` input is [1, 80, 500]; it passed the 73-clip gate through MediaPipe 1.2.0 at WER 0.0348. NeMo 3.0.0's own
`transcribe` of the same clips gives WER 0.0191 (22 word errors against the bundle's 40); the bundle's text is the same
as NeMo's on 52 of the 73 clips, 25 word edits of 1,147. Most of that gap is not the int8 weights: the float32 graph of
the same export (an earlier run with the same change, whose int8 file is the same bytes), packed the same way and run
through the same gate, gives WER 0.0330 (16 of the 18 extra word errors remain) and NeMo's text on the same 52 clips;
the int8 and float32 bundles give the same text on 70 of the 73 clips (3 word edits). Of the 21 clips whose text
differs from NeMo's, 20 differ by one or two words and one by three; the bundle's extra words include a word or
syllable written twice ("quilter ter", "importance importance") and a short word at a clip's end ("i", "he"). NeMo
reads each clip whole, the runtime in 5 s windows; whether the windows, the runtime's 80-bin front end or the exported
encoder makes the difference was not separated. Peak resident set 29.01 GB (28,327,848 KiB), 6:43 for the whole run
with the archive already cached (converter 45cf0d0).

## Whisper and Distil-Whisper

Run these commands from a checkout. Each recipe has its own directory to keep the lock, gate and export record together.

```bash
for recipe in float32 int8 int4; do
  uv run --frozen python scripts/convert.py openai/whisper-small.en \
    --revision e8727524f962ee844a7319d92be39ac1bd25655a --recipe "$recipe" --out "out/small.en/$recipe"
  uv run --frozen python scripts/convert.py distil-whisper/distil-large-v3 \
    --revision 8d451f7dd78e428d06b6b2f4ee2b2b43f24932f5 --recipe "$recipe" --out "out/distil-v3/$recipe"
done
```

[PR #1426](https://github.com/google-ai-edge/litert-torch/pull/1426) added standalone ASR packaging and
`get_speech2text_metadata` for Whisper and other speech wrappers. The pinned litert-torch 0.11.1
ships `WhisperEncoder` and `WhisperDecoder`. `asr/export_whisper.py` uses them with transformers'
`WhisperForConditionalGeneration` and the route's existing 0.19.0 packer. It selects the pinned
`model.safetensors` (or indexed shards), casts weights to float32 and uses the checkpoint's own
`tokenizer.json`. Distil's default weights are float16. Its separate `model.fp32.safetensors` variant
is excluded from both export and reference.

Neither pinned Hub snapshot includes a standalone LICENSE. The
[small.en card](https://huggingface.co/openai/whisper-small.en/blob/e8727524f962ee844a7319d92be39ac1bd25655a/README.md)
lists Apache-2.0, while [OpenAI's upstream project](https://github.com/openai/whisper/blob/main/LICENSE)
uses MIT. The [Distil-Whisper card](https://huggingface.co/distil-whisper/distil-large-v3/blob/8d451f7dd78e428d06b6b2f4ee2b2b43f24932f5/README.md)
links its [MIT license](https://github.com/huggingface/distil-whisper/blob/main/LICENSE).

The metadata selects `asr_model_type.whisper`. As in the merged PR, the runtime supplies the 30 s window
and Whisper normalization. The exporter checks the front end (16 kHz, 400-point FFT, 160-sample hop,
3000 frames), writes `n_mels` and resolves the English transcription prompt and stop id from the tokenizer.
The English-only checkpoint still has language tokens in its vocabulary. Its generation config disables
multilingual decoding, so the prompt omits language and task. Leave session language unset.

| Checkpoint | Mel bins | `decode_start_token_ids` | `decode_stop_token_id` |
|---|---:|---|---:|
| small.en | 80 | 50257, 50362 (start, no timestamps) | 50256 |
| distil-large-v3 | 128 | 50258, 50259, 50360, 50364 (start, en, transcribe, no timestamps) | 50257 |

The `TF_LITE_ENCODER_DECODER` graph runs the same stateless loop as Cohere. `encode` takes float32
`[1, mels, 3000]` and returns the decoder layers' alternating cross-attention keys and values as
`[2 × layers, 1500, width]`. They are computed once per window. `decode` takes that tensor, int32
tokens `[1, 192]` and the float32 causal mask `[1, 1, 192, 192]`, returning float32 logits
`[1, 192, vocab_size]`. The 192 slots include the prompt. Dense speech can hit that limit.
The gate covers single windows in English. It does not test long-form stitching, timestamps or translation.

Int8 uses `dynamic_wi8_afp32`. Int4 uses blockwise-32 OCTAV with the same 2⁻¹⁴ scale floor as the
text route. In both exports all fully connected layers (193 for small.en and 213 for Distil) use
the requested weight precision. The embedding stays int8 in both quantized recipes. The two
convolutions use int8 in the dynamic recipe and remain float32 in the int4 recipe.
The exporter checks float32 logits against the
unmodified model at the last prompt position (maximum absolute error ≤ 0.01). Quantized models have
the same transcript gate as float32.

### Optional Whisper logit comparison

Use the verified snapshot directory recorded in the Hugging Face cache. For example, after the commands above,
with the default Hub cache location, run the following for small.en.

```bash
uv run --frozen --with pyarrow --with soundfile python asr/compare_whisper.py \
  ~/.cache/huggingface/hub/models--openai--whisper-small.en/snapshots/e8727524f962ee844a7319d92be39ac1bd25655a \
  out/small.en/{float32,int8,int4}
```

This writes `comparison.json` in each run directory. It checks the source and graph hashes against the
lock. Each row compares greedy CPU `generate` (one beam, no timestamps) and the bundle's
`AudioTranscriber` output from `asr_gate.json` against the clip text and each other using the gate's
normalization and word edit distance. MediaPipe does not return logits. The raw first-step comparison
runs the exact TFLite graph from the bundle on the same transformers mel features and prompt,
before generation-time suppression. This isolates graph differences from front-end and decoding policies.

### CPU results on the English gate

Measured 2026-12-15 on a shared Linux x86-64 Intel Xeon Platinum 8488C host. Each run uses the
same 73 clips (481.035 s, 1,150 normalized words). Both transformers references contain 1,148 words.
Against the labels, small.en made 60 errors (5.22% WER) and Distil made 51 (4.43%).
The [per-clip results](../reports/parity/whisper_asr.tsv) give all three edit counts, denominators,
raw first-step logit differences and timings for every clip and recipe.

| Model | Recipe | Bundle bytes | Label edits (WER) | Edits vs HF | Same words as HF | Same top token | Max / mean absolute logit difference | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small.en | float32 | 967,594,064 | 59 (5.13%) | 2 | 72/73 | 73/73 | 9.346e-05 / 1.674e-05 | 1.716 |
| small.en | int8 | 250,764,624 | 58 (5.04%) | 8 | 69/73 | 73/73 | 2.15 / 0.3474 | 0.949 |
| small.en | int4 | 190,006,512 | 64 (5.57%) | 37 | 55/73 | 69/73 | 8.556 / 1.285 | 0.907 |
| distil-large-v3 | float32 | 3,025,795,264 | 51 (4.43%) | 0 | 73/73 | 73/73 | 0.0001144 / 1.821e-05 | 1.479 |
| distil-large-v3 | int8 | 771,152,960 | 53 (4.61%) | 6 | 69/73 | 67/73 | 5.585 / 0.2099 | 0.540 |
| distil-large-v3 | int4 | 521,834,704 | 57 (4.96%) | 24 | 60/73 | 62/73 | 6.247 / 0.4641 | 0.710 |

RTF is the sum of the MediaPipe 1.2.0 CPU `transcribe` times divided by total audio duration,
excluding creation of each fresh transcriber. The transformers CPU runs (four threads, feature
extraction and generation) measured 0.304 for small.en and 1.714 for Distil. Jobs overlapped and
host load varied, so these rates describe the runs only. All six bundles passed the 10% WER gate.
The unpacked tokenizer in each bundle matched its pinned source by SHA-256.
`scripts/verify_lock.py` rebuilt both int8 bundles byte for byte.

For small.en the float32 word differences from transformers were both on the 29.4 s clip
`1272-128104-0004`. For Distil int8, five of the six first-token differences were changes of
capitalization and one began with punctuation. The word comparison folds case and drops punctuation.
Use dynamic int8 by default. Small.en int4 saves another 61 MB but adds 29 edits against the
transformers transcript compared with int8.

**Linux WebGPU.** The only Vulkan adapter was Mesa llvmpipe (LLVM 20.1.2, CPU). With
`BaseOptions.Delegate.GPU` on the first clip, all six bundles reached WebGPU graph initialization
twice and timed out after 150 s each. There were no named refused operations, validation errors or
shape mismatches in the logs. No hardware GPU result or phone speed was measured.

## Cohere Transcribe 2 (`cohere_asr_v2`): the Whisper type

Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0 and -nano) is an attention
encoder-decoder: a Conformer encoder (rotary positions, per-head QK RMSNorm, SwiGLU, 8x subsampling)
and a Transformer decoder (grouped-query self-attention, cross-attention, RoPE) that writes the transcript
after a 6-token prompt. LiteRT-LM has no type of its own for it; its Whisper type carries everything the
model needs, because the Speech2TextMetadata states the front end, the prompt and the stop token:

- the front end: Cohere's feature extractor is NeMo's (16 kHz, pre-emphasis 0.97, 512-point FFT, 160-sample
  hop, power spectrum, 128 Slaney mel bins, log(x + 2^-24), per-bin mean and std over the clip's frames). The
  metadata sets `n_fft` 512, `n_mels` 128, `hop_length` 160, `preemphasis` 0.97, `mel_floor` 2^-24,
  `slaney_mel`, `power_spectrum` and `norm_type` NONE, so the Whisper session's own defaults (`n_fft` 400,
  Whisper's normalization) never apply; `n_frames` 3000 = a 30 s window. The runtime then computes the features
  as it does for Parakeet: close to the feature extractor, not the same (its primary path frames 512 samples
  without centering where the extractor centers a 400-sample window; a centered pass is a retry; it may scale a
  quiet clip, trim trailing noise or skip a silent chunk). The gate and the comparison with the author's model
  below measure the result.
- the prompt: `decode_start_token_ids` = the word-start token and
  `<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|en|>` (13764, 7, 4, 5, 221, 62 for -nano), the prompt `CohereAsrV2Processor.apply_transcription_request(audio, language="en")` writes;
  `decode_stop_token_id` = `<|endoftext|>` (3). The language is fixed when the file is written
  (`--language` of the export; English by default). `--language auto` writes `<|unklang|>` (13764, 7, 4, 5,
  221, 21), the prompt of `apply_transcription_request(language=None)`: the model detects the language.
- the decoder: LiteRT-LM v0.19.0's Whisper session runs `StatelessDecoder` (`omni/speech2text/whisper.cc`,
  `stateless_decoder.cc`): each step feeds the whole token buffer with a causal mask and reads the logits at
  the current position. On LiteRT-LM main (2026-12-07) the session first tries a stateful decoder, which
  refuses this graph (its state inputs and outputs do not pair up: InvalidArgument) and falls back to the
  same stateless decoder.
- a session language (read from the source of LiteRT-LM main, 2026-12-07; not run): when a
  Speech2TextSessionConfig sets `language`, even `en`, main's Whisper session rebuilds the prompt from
  Whisper's control tokens. Cohere's tokenizer has no `<|translate|>`, so the session takes Whisper's
  language table (ids from 50258), outside the 16,384-token vocabulary. Leave the session language unset;
  v0.19.0 and MediaPipe 1.2.0 read the prompt from the file only.

MediaPipe 1.2.0's `AudioTranscriber` picks the Whisper session from the file's content:
litert-community/whisper-tiny's `whisper_tiny_30s_i8.litertlm`, copied to `model.litertlm`, gave the same
WER on two clips (0.037) and the same text on the second clip as under its own name (Linux, 2026-12-08; the first
clip's line was not kept).

The `.tflite` (`asr/export_cohere_asr_v2.py`; shapes for -nano, whose decoder has 4 layers of 8 heads × 128):

| signature | inputs | outputs |
|---|---|---|
| `encode` | `args_0` [1, 128, 3000] f32 (the runtime's log-mel, mel-major) | `output_0` [8, 8, 375, 128] f32 (each decoder layer's cross-attention keys and values, computed once per window), `output_1` [1, 1, 1, 375] f32 (0 on the clip's encoder frames, -1e9 on the padding) |
| `decode` | `args_0`, `args_1` = the encode outputs, `args_2` [1, 192] i32 tokens, `args_3` [1, 1, 192, 192] f32 causal mask | `output_0` [1, 192, 16384] f32 logits |

The runtime writes exact zeros after the clip's frames, so the encoder takes the clip's length as 1 + the
index of the last frame with any non-zero mel value and masks what follows where transformers masks it with the
feature extractor's attention mask: after each subsampling convolution, in the self-attention keys, before the
depthwise convolution and in the decoder's cross-attention. The stateless decoder writes at most 186 tokens after
the 6-token prompt into the 192 slots (it stops one slot before the end); transformers wrote 119 transcript
tokens and `<|endoftext|>` for the longest LibriSpeech dummy clip (29.4 s). transformers 5.14.1 has no
`cohere_asr_v2`, so the export reads the checkpoint's safetensors into plain PyTorch modules under the
checkpoint's own tensor names; `--parity <npz>` checks them against an encoder output and decoder logits written
with transformers main.

### Measured (2026-12-08, x86-64 Ubuntu 24.04.5 server, CPU only)

CohereLabs/cohere-transcribe-2.0-nano at `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`:

- against transformers main (`4d3c8dcf`, float32, the first LibriSpeech clip, starting from the features its
  feature extractor wrote): the largest difference of the export's PyTorch modules from transformers' is 3.4e-7 in
  the encoder output (the clip's frames) and 1.81e-5 in the decoder logits (teacher forced over the 32 tokens
  `generate` wrote), with the same argmax at every position; the PyTorch modules and the float32 `.tflite` decode
  the same 25 tokens on that clip from features computed by the export.
- export 76 s; int8 `.tflite` 450,837,312 B; the bundle 451,279,680 B, sha256
  `728798b83f9c634cc300f91ba3c105fdf6a3f83e0f0194d4ddfcd7bee1d6d299`. `scripts/verify_lock.py` on its lock
  rebuilt the same bytes (MATCH, 84 s; the rebuild runs with `--no-gate`). Peak resident set 13.37 GB (13,060,100 KiB), 3:20 for the
  whole run.
- the 73-clip gate (MediaPipe 1.2.0, CPU): WER 0.0278.
- against the author's model (transformers main, `apply_transcription_request(language="en")`, greedy) on
  the first 8 clips: 7 texts the same after the gate's normalization; the 29.4 s clip differs in 3 words of 66
  ("UpGuards and Adam" / "up guards and atom").
- longer audio: 3 files of 64.0, 70.1 and 59.6 s made of consecutive dummy clips (0.3 s gaps), one transcribe call
  each, so the runtime splits each into 2 or 3 windows: 4/151, 4/152 and 1/145 word edits (WER 0.0201).
- the same export with `--language auto` (before the review changes of the exporter): the 73-clip gate WER 0.0287;
  against the author's model with `language=None` on the first 8 clips, 7 texts the same, 5 word edits of 198.

## Cohere Transcribe 03-2026 (`cohere_asr`)

The first Cohere Transcribe (CohereLabs/cohere-transcribe-03-2026 and its finetunes, such as
CohereLabs/cohere-transcribe-arabic-07-2026) is another attention encoder-decoder: a FastConformer encoder
(48 × 1280, relative-position attention, LayerNorm, batch norm) and an 8-layer Transformer decoder (LayerNorm, ReLU
feed-forward, a stored position table, an output projection with bias). transformers 5.14.1 reads it itself, the
original NeMo-style `config.json` and tensor names included, so `asr/export_cohere_asr.py` loads it with
`CohereAsrForConditionalGeneration` and writes the same Whisper-type file as the Cohere Transcribe 2 export (the
same signatures, the encoder's own padding mask, the stateless decoder), with the arithmetic written out so that
the padding is masked with a finite key bias. The decoder prompt is transformers' `CohereAsrProcessor` prompt,
10 tokens: `▁ <|startofcontext|> <|startoftranscript|> <|emo:undefined|> <|en|> <|en|> <|pnc|> <|noitn|>
<|notimestamp|> <|nodiarize|>` for English (`--language` picks another of the model's languages).

The two Cohere repos of this type are gated (sign-in, approved automatically), and convert.py refuses gated repos
before this route; an ungated finetune takes it by itself.

Measured (2026-12-08, the same server), CohereLabs/cohere-transcribe-arabic-07-2026 at
`b4ed00974b7adaf3089eb34eaecb9c7f955b49e7`, through the export, the pack and the 73-clip check as separate steps (the repo is
gated):

- against transformers 5.14.1 on the first LibriSpeech clip: largest differences 7.15e-7 in the encoder output and
  2.10e-5 in the decoder logits, the same argmax at every position; the PyTorch arithmetic and the float32 and int8
  `.tflite` decode the same 22 tokens.
- export 837 s, peak resident set 54.65 GB (53,371,532 KiB); int8 `.tflite` 2,054,280,752 B. One graph serves every language: the
  English and the Arabic files carry the same graph and tokenizer and differ in 3 bytes, the header's uuid and the
  prompt's two language ids (2,054,723,120 B each).
- the English file: the 73-clip gate WER 0.0183; against the author's model (transformers 5.28.0.dev0,
  `processor(audio, language="en")`, greedy, at most 448 new tokens; 16 to 117 were used) on the first 8 clips,
  7 texts the same after the gate's normalization (6 letter for letter once the leading space of the author's text is stripped), 1 word edit of 199.
- the Arabic file on the repo's two Arabic examples (`examples/sample1.wav`, `sample2.wav`): the same text as the
  author's model with `language="ar"` on both, once the leading space of the author's text is stripped.
- the one-command route writes the English prompt and checks on English LibriSpeech. A finetune for another
  language converts and passes that check with the English prompt (efwkjn/cohere-asr-ja-v0.1: WER 0.0209), which
  says nothing about its own language; `asr/export_cohere_asr.py --language` writes another prompt, refusing a
  language outside the checkpoint's `supported_languages`.

## Not done yet

- A GPU form (the LayerNorm composites, the float16 LayerNorm rescale of the parakeet-ultra entry) and any
  speed comparison against litert-community's file.
- The PyPI package (`uvx hf-to-litertlm`) carries the route from 0.1.2 on; 0.1.1 does not. A wheel
  built locally from `45e3905` (`pypi/build.py`'s payload) ran `hf-to-litertlm nvidia/parakeet-tdt-0.6b-v3
  --revision 541d1f99… --smoke` to the same bundle bytes (`06547994…`, 0 word errors) and `hf-to-litertlm
  verify` on its lock to MATCH. Its first run installs two environments: the converter's (`uv.lock`) and
  `asr/` (25 packages: mediapipe 1.2.0 brings jax, jaxlib, opencv-contrib-python and matplotlib).
- Phones: MediaPipe on Android and iOS is not run here. `omni_runner` on Android (2026-12-08, CPU, one process
  per clip): the CohereLabs/cohere-transcribe-2.0-nano file (sha256 `728798b8…`) on a Pixel 11 Pro (Android 17)
  through LiteRT-LM v0.19.0's `omni_runner` (arm64, built from the v0.19.0 tag with the Linux NDK),
  `--model_name=whisper`: the first three gate clips came out with the reference words. The
  nvidia/parakeet-tdt-0.6b-v2 file (`--model_name=parakeet-tdt`) on all 73 gate clips: the same text on a Galaxy S26
  (Android 16) and a Pixel 11 Pro through `omni_runner` built from LiteRT-LM main at 583d8bae, and on the Galaxy S26
  through the v0.19.0 build too, WER 0.0304; the nvidia/parakeet-tdt-1.1b file on the Pixel 11 Pro, WER 0.0357
  (REPRODUCE.md, both entries). On the GPU (`--backend=gpu`, OpenCL) the 0.6b-v2 file exited 0 with an empty
  transcript (Galaxy S26, one clip) and with 2 of 3 transcripts differing from the CPU's (Pixel 11 Pro): the route's
  Parakeet files run on the CPU.

# Kokoro-82M speech synthesis

Convert the pinned v1.0 generator with a preset voice. The default is float32 with the US English `af_heart` preset.

```bash
uv run python scripts/convert.py hexgrad/Kokoro-82M --voice af_heart --out out/kokoro
uv run python kokoro_work/speak.py out/kokoro hello.wav --phonemes 'həlˈO.'
```

`--task tts` and `--task kokoro-tts` select the same writer for this checkpoint. Use `--recipe fp16` or `--recipe int8` to compact the waveform decoder. Text and prosody stay in float32 in both recipes. The int8 recipe stores convolution filters per output channel and dequantizes to float for inference. A successful default conversion runs a synthesis smoke check and records source and artifact hashes in `Kokoro-82M.lock.json`. Use `--check` for a configuration preflight or `--no-gate` for a build without the smoke. `KOKORO_SNAPSHOT` can point to a local copy of the pinned model. The writer checks SHA-256 for the configuration, weights and selected voice before export.

## Host and graph contract

The upstream configuration has no `model_type`. The writer selects the exact Hub ID and revision. The [model card](https://huggingface.co/hexgrad/Kokoro-82M/blob/f3ff3571791e39611d31c381e3a41a3af07b4987/README.md) declares Apache-2.0 for the weights. The pinned model tree contains no separate LICENSE file. The [upstream implementation](https://github.com/hexgrad/kokoro/tree/dfb907a02bba8152ca444717ca5d78747ccb4bec) ships the Apache-2.0 text.

| Stage | Contract |
|---|---|
| Host frontend | Phonemize with Kokoro's KPipeline. Choose the preset pack row at phoneme string length minus one. Filter through the model vocabulary and add the two boundary tokens. |
| `text.tflite` | Unpadded token IDs, positions and repeated 128-dimensional prosody style → duration estimates, predictor features and acoustic text features. The ALBERT layer reuses its weights across 12 passes. |
| Host regulation | Divide by speed, round ties to even and clamp to one frame per token. Repeat both feature sequences along time. |
| `prosody.tflite` | Expanded predictor features plus prosody style → pitch and noise curves at twice the regulated frame rate. |
| Host excitation | Construct nine noisy harmonics, apply the learned source projection and compute centered 20-point Hann STFT magnitude and phase. |
| `decoder.tflite` | Expanded acoustic features, pitch, noise, the other 128 style channels and the harmonic spectrum → mono float32 waveform, 600 samples per regulated frame at 24 kHz. |

The three graphs resize to each segment. Reset the sequence LSTM variables for each invocation. The pack and source projection are little-endian float32 tables. The graph runtime and the phoneme-input Python CLI require NumPy and `ai-edge-litert`. English text input additionally needs the host phonemizer. In a separate CPU environment with Python 3.12:

```bash
uv venv --python 3.12 .kokoro-ref
uv pip install --python .kokoro-ref/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.8.0'
uv pip install --python .kokoro-ref/bin/python \
  'kokoro @ git+https://github.com/hexgrad/kokoro@dfb907a02bba8152ca444717ca5d78747ccb4bec' \
  'misaki[en]==0.9.4' 'transformers==4.51.3' 'ai-edge-litert==2.1.2' soundfile librosa \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
.kokoro-ref/bin/python kokoro_work/speak.py out/kokoro hello.wav --text 'Hello from Kokoro.'
```

Only English was evaluated. Other presets use the same graph interface. Their text frontends may need language-specific Misaki dependencies.

## Reproduce the comparison

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.kokoro-ref/bin/python kokoro_work/reference.py "$KOKORO_SNAPSHOT" kokoro_work/gate_texts.json out/reference
.kokoro-ref/bin/python kokoro_work/compare.py out/kokoro out/reference out/lite
mkdir -p out/asr
cp out/reference/ref_*.wav out/lite/litert_*.wav out/asr/
.kokoro-ref/bin/python tts/asr_score.py out/asr kokoro_work/gate_texts.json --json out/asr.json
```

The reference runs upstream KModel in eval mode, seed 42 and speed 1.0. It saves the unmodified upstream output and captures the random excitation draws. The LiteRT comparison reuses only these draws and the phoneme strings. All durations, pitch, features and samples are predicted independently. SNR uses every unaligned float sample with no gain adjustment. Whisper-small.en is pinned at `e8727524f962ee844a7319d92be39ac1bd25655a`.

## Android arm64

Build the API 28+ executable on Linux with the NDK. Prepare an utterance using the same pack and vocabulary as the device. The phone needs the executable, the shared library, the converted folder and the segment file.

```bash
ANDROID_NDK_HOME=/path/to/ndk bash kokoro_work/phone/build.sh out/android
.kokoro-ref/bin/python kokoro_work/phone/prepare.py out/kokoro out/android/hello.ids --text 'Hello from Kokoro.'
# After copying the files to the phone, run in the directory containing kokoro.
LD_LIBRARY_PATH=. ./kokoro model hello.ids hello.wav
```

The Android runner uses speed 1, four CPU threads and a seeded native excitation generator. Its optional fourth argument accepts the upstream Gaussian draws as a raw little-endian float32 file for paired comparisons. PCM WAV output is 16-bit.

## Eight-sentence gate

Upstream and LiteRT produced identical durations for every token in all eight sentences. Whisper returned zero word errors for each waveform in every column (106 words per form). The table shows waveform SNR in dB against upstream.

| Sentence beginning | Words | Float32 | FP16 decoder | Int8 decoder |
|---|---:|---:|---:|---:|
| Hello! This is a small test… | 12 | 33.60 | 33.60 | 29.64 |
| The meeting moved… | 15 | 34.41 | 34.41 | 28.53 |
| Could you tell me… | 17 | 38.27 | 38.26 | 29.72 |
| Please call me back… | 9 | 39.67 | 39.58 | 29.65 |
| She opened the window… | 14 | 32.62 | 32.62 | 28.51 |
| If you have any questions… | 14 | 33.69 | 33.68 | 29.44 |
| The library closes early… | 12 | 34.27 | 34.25 | 29.25 |
| We walked along the river… | 13 | 32.62 | 32.65 | 28.75 |

The three graphs total 315.60 MiB in float32, 211.20 MiB with fp16 decoder weights and 173.16 MiB with int8 convolution filters. An experiment storing all three graphs in fp16 retained exact durations but reduced minimum SNR to 14.77 dB.

## Linux GPU probe

The Linux host exposed Mesa llvmpipe (software Vulkan) and a CPU OpenCL device. LiteRT 2.1.2's WebGPU path refused the text and prosody graphs at load because their fused sequence LSTMs have variable state tensors. For the decoder, it logged GATHER shape mismatches and failed to compile the broadcast batch coordinate. No hardware GPU RTF was measured.

The writer implements each transposed convolution as a convolution over three neighboring input samples followed by a phase interleave. For stride `s`, output phase `p`, input offset `j` and transposed-convolution padding `a`, the forward kernel uses tap `p+a-s*j` when that tap exists. The grouped stride-two upsampler uses depthwise filters. The iSTFT uses real sine and cosine, a fixed inverse-DFT/Hann convolution and overlap normalization. Snake activations retain their sine. The download-free tests check the polyphase and iSTFT results against PyTorch at several lengths.

The measured four-thread host CPU RTF was 0.238 (float32), 1.513 (fp16 decoder) and 0.532 (int8 decoder) on a shared Xeon Platinum 8488C with LiteRT 2.1.2. Timing includes English phonemization, length regulation, random excitation and all three graphs. Each recipe had one warm-up, then three passes over all sentences. RTF uses the median time per sentence and total audio length.

## Optional INNO voice enrollment

The pinned Remsky tuner has its own converter. It emits a CC BY-SA 3.0 WeSpeaker graph, an Apache-2.0 style-head graph, blend tables and attribution. The original preset generator needs only its own six model files. [Source and license details](../kokoro_work/INNO-ATTRIBUTION.md)

```bash
uv run python scripts/convert.py remsky/kokoro-inno-clone-tuner --task kokoro-enroll --out out/inno
uv pip install --python .kokoro-ref/bin/python \
  'inno-kokoro @ git+https://github.com/remsky/inno-kokoro@099eb0460438bbb31ad547758723333942b88b6f'
.kokoro-ref/bin/python kokoro_work/enroll.py out/inno reference.wav my-voice.f32
.kokoro-ref/bin/python kokoro_work/speak.py out/kokoro hello.wav --voice-pack my-voice.f32 --text 'Hello.'
```

The host computes the 80-bin filterbank, pitch statistics, blend and complete 510 × 1 × 256 pack using the pinned INNO frontend. The LiteRT graphs compute the speaker embedding and style projection. A separate copy of the phone model folder can use the enrolled pack as its `voice.f32`.

The two eight-second LibriTTS-R fixtures in the upstream code checkout (speakers 1272 and 1462) yielded identical blend weights to PyTorch. Maximum absolute error over the entire voice pack was 3.28e-7 and 3.05e-7, respectively. Rendering gate sentence one with the first pack and sentence two with the second produced exact durations and 36.53 and 32.89 dB waveform SNR. Whisper returned zero word edits on all four WAVs.

To check another clip, point `KOKORO_INNO_SNAPSHOT` at the pinned INNO checkpoint and run `kokoro_work/check_enrollment.py "$KOKORO_INNO_SNAPSHOT" out/inno reference.wav out/pack-check` with the reference Python. It writes `reference.f32` and `enrolled.f32`. Pass those to `reference.py --voice-pack` and `compare.py --voice-pack` respectively when checking audio with the commands above.

# Gradium Phonon 31M English

The route converts the English checkpoint and its default voice to three LiteRT signatures. The model card and LICENSE at the pinned revision specify Apache-2.0. The processor loads a separate Mimi decoder. The model, processor, voice, decoder and evaluation checkpoint have immutable revisions and per-file SHA-256 digests. [Model card](https://huggingface.co/gradium/phonon-31m-en/blob/0a1604157a6c659480e779361a61f809451d0d49/README.md) · [License](https://huggingface.co/gradium/phonon-31m-en/blob/0a1604157a6c659480e779361a61f809451d0d49/LICENSE) · [Source pins](../phonon_tts_work/sources.json)

## Convert and speak

Run from the repository on Linux x86-64 with uv and Python 3.12. The converter runs the Phonon exporter, PyTorch reference and Whisper in a separate locked environment. The default recipe builds float32. The INT8 recipe applies TensorFlow Lite dynamic-range weight quantization. Both use float32 signature tensors.

```sh
model=gradium/phonon-31m-en
uv run --frozen python scripts/convert.py "$model" --task tts --recipe float32 --out out/phonon-f32
uv run --frozen python scripts/convert.py "$model" --task tts --recipe int8 --out out/phonon-int8
kit=out/phonon-int8/int8
uv run --project phonon_tts_work --frozen python "$kit/speak.py" "$kit" 'The train leaves at noon.' speech.wav
```

The exact Hub ID also selects the route automatically. Use `--check` for the entry check, `--smoke` for the first prompt, or `--no-gate` to build only. Each output root has a converter report and an artifact lock. The report points to the reference WAVs, LiteRT WAVs, token IDs, reference latents, per-sentence timings, SNRs and Whisper transcripts. The eight prompts come from the Qwen3-TTS gate.

## Streaming contract

| File | Inputs | Outputs |
|---|---|---|
| `backbone.tflite` | One 512-wide embedding, six layers of K/V, rotary cosines and sines, additive attention mask | Hidden condition, EOS logit, new K/V rows |
| `flow.tflite` | Condition and a 32-wide Gaussian draw scaled by √0.3 | Next LM embedding and denormalized Mimi latent |
| `mimi.tflite` | Latent, two layers of K/V, 14,720 convolution state floats, rotary terms, sliding causal mask | 1,920 mono samples at 24 kHz, new K/V rows and convolution state |

The host tokenizes plain English with the checkpoint's Transformers tokenizer. Its normalizer handles punctuation and capitalization. Spell out numbers and amounts for the Transformers front end. Each utterance starts with 125 projected default-voice rows, the text embeddings, and the projected audio BOS. The three little-endian float32 tables are `voice.f32` (125 × 512), `tokens.f32` (4,001 × 512) and `bos.f32` (512). A loaded Python runner reuses the voice prefix across utterances.

The backbone keeps 512 positions including the prefix. Split text when the upstream frame budget plus prompt exceeds that capacity. Every audio frame takes one Euler step. The host keeps the first frame above the EOS threshold of 4 and one more frame, or three more for up to four normalized words. Mimi advances by 16 subframes, retaining the preceding 250, the transposed-convolution overlap, and the causal convolution history. [Host loop](../phonon_tts_work/speak.py)

## Comparison

The reference calls the model card's PyTorch generation and processor decode with float32 weights on CPU. Each prompt restarts seed 42. The comparison passes the same Gaussian draws to both implementations and verifies the full token sequence. Standalone inference can use its host RNG. Whole-waveform SNR uses unaligned samples with zero padding through the longer tail. The codec-only comparison feeds the author's latents to the streaming LiteRT decoder. Boundary SNR uses 16 samples on either side of internal 80 ms boundaries. CPU real-time factor is wall seconds divided by generated audio seconds. Model load and reusable voice preparation are timed separately.

The float32 gate requires equal lengths and at least 10 dB whole-waveform SNR per prompt. Both forms check finite waveforms, codec-only SNR and its boundaries (60 dB float32, 12 dB INT8), and corpus word error rate within five percentage points of the reference. Whisper small.en runs greedy decoding at the pinned revision. The scorer counts case- and punctuation-normalized edit distances to the requested text and between the two transcripts. INT8 autoregressive timing and phase can change even when the transcript agrees. [Waveform comparison](../phonon_tts_work/compare.py) · [ASR scorer](../phonon_tts_work/score.py)

On the eight Qwen3-TTS prompts (106 words), the source and both LiteRT forms scored zero word errors. The graph totals were 151.8 MB float32 and 39.0 MB INT8 in decimal units. Tables and tokenizer add 8.8 MB. The float32 runs reproduced the source duration on all eight prompts.

## Android arm64 and Linux GPU

The native host reads the same model directory and runs tokenization and all three graphs locally. Build it with the pinned LiteRT headers and shared library, Rust with the Android arm64 target, and Android NDK r29 for Android. A Linux build uses the same source. [Build script](../phonon_tts_work/phone/build.sh) · [Runtime revision and SHA-256](../phonon_tts_work/phone/runtime.json)

```sh
# LITERT_SRC is a checkout at e017548d4fb39670fff2d0bb19293b94ad3fcfe2.
# LIBS contains libLiteRt.so from that revision's litert/prebuilt/android_arm64/.
rustup target add aarch64-linux-android
export ANDROID_NDK_HOME=/path/to/android-ndk-r29
phonon_tts_work/phone/build.sh android "$LITERT_SRC" "$LIBS" out/arm64
# On Android, in the kit directory containing bin/, lib/ and model/:
LD_LIBRARY_PATH="$PWD/lib" ./bin/phonon "$PWD/lib" model 'The train leaves at noon.' speech.wav
```

The optional `gpu` argument requests full delegation and fails on a CPU partition. Linux testing used LiteRT 2.4.2 WebGPU over Mesa llvmpipe/Vulkan with float32 precision. In the original graph, WebGPU refused `STRIDED_SLICE` with a shrink-axis mask. Static extents followed by a reshape preserve the same cache rows and convolution shapes. A separate same-input test found that the delegate repeated the upsampler's first filter phase during a broadcast multiply. Expressing all 32 channelwise products separately preserved the source phases. All three corrected graphs delegated. Handset latency and Android GPU placement require a device measurement.

# Magenta RealTime 3 codec, style and music generator graphs

The CPU route builds a Depthformer generator and three float32 SpectroStream streaming graphs. The default generator uses float32 weights. It also copies the five MusicCoCa LiteRT graphs and the SentencePiece model from Google’s pinned release. Run the following from the converter checkout on Linux x86-64 with Python 3.12 and uv.

```sh
uv run python scripts/convert.py google/magenta-realtime-3 --revision d432ee581d834114ee99e1b11cca1b1d91f5b61b
```

Use `--check` to print eligibility, verified cache entries and missing files without downloading weights. A conversion fetches the model card, the generator checkpoint, the three standalone SpectroStream safetensors and the MusicCoCa resources. It verifies each digest, runs the pinned source in a separate CPU environment and writes the verified graphs, source comparison, initial state, attribution and lock under `out/magenta-realtime-3/`. An existing local snapshot may be supplied with `MRT3_SNAPSHOT`. [Model card and Terms of Use](https://huggingface.co/google/magenta-realtime-3/blob/d432ee581d834114ee99e1b11cca1b1d91f5b61b/README.md) · [Pinned source](https://github.com/magenta/magenta-realtime/tree/2adbefaa4d312f8f795deb201d239560e58370eb)

## Streaming interface

SpectroStream takes 48 kHz stereo audio. The host duplicates mono channels, scales integer PCM by its positive maximum, right-pads to SciPy’s next fast real FFT length for resampling, resamples both channels, trims to the source duration and discards an incomplete 1,920-sample frame. For each step it prepends the previous 480 samples and computes four periodic Hann-windowed, 960-point real FFTs at a 480-sample hop. It keeps DC, drops Nyquist, and interleaves real and imaginary values for the left and right channels. The host passes the spectrum and four validity flags to the learned encoder. One trailing silent step flushes the encoder. The host discards the stale first output. [Host implementation](../mrt3_work/host.py)

| Graph | Inputs | Outputs per 40 ms step |
|---|---|---|
| Encoder | Stereo STFT `[1,4,480,4]`, validity `[1,4]`, 38 state tensors | Continuous features `[1,1,256]` and next state |
| Residual quantizer | Continuous features `[1,256]`, 12 integer codes to dequantize | 64 encoder codes and a 256-value dequantized embedding |
| Decoder | Dequantized embedding `[1,1,256]`, 29 state tensors | Stereo waveform `[1,1920,2]` and next state |

Use the initial-state arrays supplied with each graph. The host represents mask tensors as int32 at the interface. The model’s encoder computes all 64 residual codebooks. The pinned MRT3 decoder consumes the first 12. The isolated decoder check supplies source tokens. A separate whole-clip run uses the converted encoder’s own codes. Both keep the source streaming delay.

MusicCoCa lowercases text and adds the start token, limits the sequence to 128 IDs and supplies a padding mask. The optional mapper consumes the raw embedding and seeded noise. The audio path averages channels, resamples to 16 kHz with resampy and zero-pads the four-second prompt to a ten-second clip for the shipped preprocessor. The style quantizer accepts a normalized 768-value embedding and returns 12 integer codes.

## Fixed host checks

For each four-second clip, float32 requires at least 99.9% agreement across all frame and codebook entries, maximum dequantized embedding error at most 0.001, and at least 40 dB decoded SNR in each channel. The int8 thresholds are 95% agreement and 20 dB in each channel. MusicCoCa requires exact tokens and maximum embedding error at most 0.00001 on each prompt. Float32 also requires at least 40 dB per channel on its default encode-then-decode path, measured against the upstream codec’s own reconstruction. The scores use exactly two channels and equal sample counts. An exact channel scores 999 dB in JSON. A silent reference channel with nonzero noise scores −999 dB. Embedding error uses the route’s own codes. [Limits](../mrt3_work/limits.py) · [Fixtures and recording licences](../mrt3_work/fixtures/sources.json)

## Linux CPU results

The reference used the pinned source’s MLX CPU implementation, standalone SpectroStream safetensors and original MusicCoCa LiteRT files. Each recording supplied 100 aligned codec frames. The stereo SNR comparison decoded the same first 12 source codes in each implementation.

| Clip | Matching tokens | Agreement | Max embedding error | Source-code SNR, L / R (dB) | Own-code SNR, L / R (dB) |
|---|---:|---:|---:|---:|---:|
| libri1 | 6400/6400 | 100.00000% | 0 | 112.194 / 111.974 | 112.194 / 111.974 |
| vibeace | 6400/6400 | 100.00000% | 0 | 116.199 / 117.706 | 116.199 / 117.706 |
| nutcracker | 6400/6400 | 100.00000% | 0 | 118.474 / 119.691 | 118.474 / 119.691 |
| humpback | 6400/6400 | 100.00000% | 0 | 121.454 / 121.447 | 121.454 / 121.447 |

| Style prompt | Equal RVQ tokens | Max embedding error | Result |
|---|---:|---:|---|
| Soft brushed jazz drums | 12/12 | 0 | pass |
| SOLO cello in a stone chapel | 12/12 | 0 | pass |
| syncopated bass, bright horns | 12/12 | 0 | pass |
| Ambient café — slow and spacious | 12/12 | 0 | pass |
| vibeace.wav | 12/12 | 0 | pass |

Dynamic int8 quantized both activations and weights in the convolution and fully connected kernels. Token agreement ranged from 1.02% to 4.44%. Layer probes showed feature drift growing through the encoder’s spatial convolutions. One retry kept those filters in float32 and retained dynamic int8 in the pointwise convolutions and affine layers. All retry decodes cleared 20 dB, while all four token comparisons fell below 95%. Requesting int8 returns a refusal with the pinned float32 command.

| Clip | Matching tokens | Agreement | Max embedding error | Left SNR (dB) | Right SNR (dB) | Result |
|---|---:|---:|---:|---:|---:|---|
| libri1 | 2833/6400 | 44.26562% | 7.47354 | 22.023 | 23.186 | fail |
| vibeace | 2432/6400 | 38.00000% | 5.608532 | 28.342 | 29.151 | fail |
| nutcracker | 2078/6400 | 32.46875% | 5.261219 | 29.607 | 31.098 | fail |
| humpback | 2322/6400 | 36.28125% | 5.314013 | 33.315 | 33.262 | fail |

The route records static GPU inspection for all eight graphs in `check/gpu-inspection.json`. The figures above measure Linux CPU inference. These eight graphs comprise the codec and style stage.

## Whole clips and live state

`SpectroStream.frames(stereo, decode_codes=None)` processes one whole clip per call. It requires at least one complete 1,920-sample frame. It expects floating-point samples shaped `[samples, 2]` at 48 kHz, starts from the supplied initial states, drops a partial final frame and flushes once. Raw column-mono arrays are refused. The WAV loader duplicates mono. Its resampling follows the pinned loader’s squeeze and trim operations, including the single-sample case. Empty style prompts are refused.

Continuous streaming state is exposed only through the graphs. A live host must retain unfinished samples, the 480-sample STFT overlap, the encoder and decoder state tensors, and the initial-step validity and delay across calls. Supply the final silent step at the end of the clip. Decoder overrides require an integer array shaped `[frames, 12]` with entries from 0 through 1,023.

## RVQ midpoint reproducer

On the pinned MLX and LiteRT CPU implementations, take the float32 midpoint of entries 1 and 462 of the first SpectroStream codebook. MLX chooses 462 and the exported graph chooses 1. Their nearest-neighbor searches accumulate float32 distances with different kernels. A near tie can therefore change the selected code. This example uses the pinned source `codec` and the LiteRT quantizer `runner`.

```python
book = np.array(codec.quantizer.embedding[0])
x = ((book[1] + book[462]) * np.float32(0.5))[None]
seq = sl.Sequence(mx.array(x[:, None]), mx.ones((1, 1), dtype=mx.bool_))
source = codec.quantizer.embeddings_to_codes(seq, num_quantizers=1).values.item()
converted = runner(x, np.zeros(12, np.int32))[0][0]
```

The four float32 clips had 0 differing codes across 25,600 entries. The comparison counts every difference, including those caused by near ties.

## Phone fixture files

The one-shot CPU runner takes a runtime directory, graph, input directory and output directory. Typed fixture files use numeric filenames such as `0.f32`. Each manifest entry records the original tensor name, type, shape, tensor index, subgraph ordinal and `runner_ordinal`. Inputs use the graph’s signature order and outputs use primary subgraph order. Both mapper inputs have the fixed shape `[1, 768]`, or 3,072 bytes each. An input error reports the tensor’s name, shape and expected byte count. [Runner](../mrt3_work/phone/once.cc) · [Signature mapping](../mrt3_work/phone/ordinals.py)

## Music generator

The route exports one 25 Hz step of the 2,306,516,694-parameter Depthformer. It reads only the generator weights from the verified checkpoint. The file stores large weight buffers at 64-bit offsets after the LiteRT operator tables. The conditioning encoder and temporal decoder each have ten 3072-wide layers. Six 1024-wide depth layers predict twelve codebooks in succession for each frame.

Supply the int32 conditioning tensor shaped `[1,1,24]`, int32 forced unique IDs shaped `[1,12]`, and the 186 state arrays from `generator-initial.npz` in numerical order. Convert initial boolean masks to int32. The conditioning row packs twelve MusicCoCa codes and eight audio codes, all offset by seven, followed by the role and three scale tokens. The checked case uses masked role 6 and scale IDs 26, 16 and 21 for style, audio and role. Every forced ID of −1 selects the graph's argmax for that codebook. Codebook q's unique ID is its raw audio code plus 6+1024q.

Each step returns unique IDs shaped `[1,1,12]`, logits shaped `[1,1,12,1024]` and the next state. Reuse the step for sequential prefill. A forced prefix must use the unique IDs above. The decoder carries its previous output frame across steps, independently of the current encoder audio input. Depth attention starts fresh within each frame.

The CPU check crosses four source clips with the five stage 1 style prompts, starting from SOS for every pair. It compares all twelve first-frame logits with matched prefixes and all 600 token positions in an independent, free-running two-second generation. Each float32 pair requires a maximum absolute first-frame logit error of 0.001 and at least 99.9% greedy token agreement. The separate dynamic int8 experiment requires at least 95% agreement per pair. [Fixed limits](../mrt3_work/limits.py)

The float32 step matched 12,000 of 12,000 generated tokens. Its largest fixed-input logit error was 8.5830688e-05. When each runtime carried its own state across the 50 frames, the largest logit difference was 0.001868844. Every argmax decision still matched. At the frame with that largest difference (libri1, syncopated bass, frame 42 counting from zero), replaying the step with the upstream input state and codebook prefix on both sides gave a maximum logit error of 0.0000610352. Each table entry gives matching token positions out of 600.

**Float32 token agreement**

| Clip | Soft brushed jazz drums | SOLO cello in a stone chapel | syncopated bass, bright horns | Ambient café — slow and spacious | vibeace.wav |
| --- | ---: | ---: | ---: | ---: | ---: |
| libri1 | 600 | 600 | 600 | 600 | 600 |
| vibeace | 600 | 600 | 600 | 600 | 600 |
| nutcracker | 600 | 600 | 600 | 600 | 600 |
| humpback | 600 | 600 | 600 | 600 | 600 |

**Dynamic int8 token agreement**

| Clip | Soft brushed jazz drums | SOLO cello in a stone chapel | syncopated bass, bright horns | Ambient café — slow and spacious | vibeace.wav |
| --- | ---: | ---: | ---: | ---: | ---: |
| libri1 | 71 | 110 | 21 | 62 | 67 |
| vibeace | 45 | 69 | 72 | 85 | 90 |
| nutcracker | 45 | 89 | 37 | 45 | 55 |
| humpback | 44 | 137 | 49 | 33 | 54 |

The generator-only dynamic int8 trial quantized fully connected weights per output channel and activations at runtime. Agreement ranged from 3.50% to 22.83%, with 0/20 pairs reaching 95%. The full route refuses int8 before fetching weights. The CPU graph's maximum tensor rank is five. Static GPU inspection recorded 1,300 findings.

Parity covers the greedy step (temperature 0, top-k 1) with the measured conditioning. The upstream default sampler (temperature 1.3, top-k 40) samples differently by design. The four clips and five prompts use masked role and embedded guidance 3/1/2. Separate first-frame fixtures change the role to bass and set each guidance scale to zero individually. A forced branch overrides codebook zero with a non-greedy ID and compares the remaining decisions and the following frame.

The shared-prefix comparison checks all 50 steps. If a greedy ID differs, the checker also carries a state forced to the upstream trajectory. The independent greedy rollout supplies the 600 token decisions and its final state supplies a 51st comparison. Float32 allows 0.01 maximum absolute rollout logit error. Float16-weight trials keep the codec and generator arithmetic in float32 and require at least 99.9% agreement per pair and at most 0.0625 absolute logit error. At 600 decisions per pair, 599 matches give 99.833% and fail. [Limits and rounding budgets](../mrt3_work/limits.py)

The historical task name `mrt3-codec` now exports stage 2, including the generator. The lock records `mrt3_stage: 2`. To reproduce a stage 1 codec-only lock, check out its `converter.repo_commit` and run `python scripts/verify_lock.py PATH_TO_LOCK` in the pinned environment.

## Float16 generator weights

Add `--recipe float16` to the checked command above. The codec and style graphs use the same files as the float32 recipe. The generator stores most learned weights in binary16. Each such tensor feeds a LiteRT DEQUANTIZE operation whose output is float32. All floating-point activations and streaming state stay in float32.

Rounding every weight produced 10,907/12,000 free-running token matches. Keeping the normalization parameters in float32 brought the maximum shared-prefix logit error from 0.041568 to 0.029490. That trial matched 10,473/12,000 free-running IDs across 14 exact pairs. One changed early token can affect the rest of a rollout.

The mixed recipe also retains eleven projections in the depth decoder. Layer numbers start at zero. Layer 0 retains query and combined key/value. Layer 1 retains query, key/value, attention output and the second feed-forward projection. Layer 2 retains attention output and the first feed-forward projection. Layer 3 retains key/value. Layer 4 retains attention output and the second feed-forward projection. On the 1,000 upstream-prefix frames used to select these layers, the mixed depth decoder chose all 12,000 source IDs. The export checks the full float32 value digest of every retained checkpoint parameter. The checked command publishes only after the 20 greedy rollouts, continuations and conditioning fixtures pass. [Retained checkpoint parameters](../mrt3_work/generator-float16.json)

## Stage 2 generator on a phone CPU

The generator runner maps the graph read-only and uses a persistent, device-local XNNPACK packed-weight cache. A builder holds a file lock and renames the staging file after successful inference. The runner calls `MADV_DONTNEED` on clean graph and cache mappings before each invocation and when RSS sampled during inference exceeds 3 GiB. The kernel can bring these pages back on demand. The reported peak is the process high-water mark.

| Phone | Cold, cache creation (KiB) | Warm, cache reuse (KiB) |
| --- | ---: | ---: |
| Pixel 11 Pro | 3,146,792 | 4,516,096 |
| Pixel 8a | 3,148,460 | 4,517,896 |

These single steps ran on 2026-12-15 with Android LiteRT 2.3.2 and four CPU threads. Cold used the `libri1` fixture and warm used `vibeace`. Both phones matched every x86 integer output. Across all float outputs the largest absolute difference was 3.910065e-5 (about 3.9e-5). The earlier Linux CPU measurements were 3.24 GiB cold and 4.32 GiB warm.

The paged runner is the default in the stage 2 phone bundle. A rollout loads the graph once, takes one conditioning row per frame, selects the graph's greedy unique IDs and feeds its own state back for the next step. The kit starts at the sixteenth frame of two checker pairs. A separate x86 run uses the route's `GeneratorRunner` and `checked_step` to record each frame's IDs and twelve top-two logit margins. Linux replay matched all 96 unique IDs and all 186 final state tensors per pair. The four-step Pixel 8a budget is 122 s cold plus 96 s warm. [libri1 reference](../mrt3_work/phone/fixtures/libri1/rollout.json) · [vibeace reference](../mrt3_work/phone/fixtures/vibeace/rollout.json)

Build on x86 Linux with LiteRT 2.4.1 (`ai-edge-litert`), NumPy, SciPy, Python 3.11 or later, the Android NDK 29.0.14206865 and the LiteRT v2.3.2 C headers. Set `SDK` to the header root containing `litert/c` and the generated `litert/build_common/build_config.h`. Use the checked mixed-weight phone fixture folder, its x86 replay JSON and the matching export's `check/` directory. The output directory must be new and on the same filesystem as the fixtures for hard links.

```sh
export SDK=/path/to/litert-headers NDK=/path/to/android-ndk
python3 mrt3_work/phone/build_phone.py /path/to/phone-float16 \
  /path/to/float16/check /path/to/host-replay.json phone
mrt3_work/phone/paged/build.sh linux ./ftfl_paged
```

The Android build targets arm64 API 28. The paged backend derives from the stage 1 CPU backend at revision `0fb61a10`. The kit includes the graph, fixtures, runtime, rebuilt executable, sources, reference IDs, comparison scripts and SHA-256 sums. [Phone commands and result formats](../mrt3_work/phone/RUN.md) · [Backend source](https://github.com/john-rocky/LiteRT-Models/tree/0fb61a10b2f34b0a1aaf4d1a2db7596f0de7baca/interpreter-vs-compiledmodel/runner)

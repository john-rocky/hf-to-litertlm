# VoxCPM2 default-voice speech at 48 kHz

Use any public full checkpoint with the VoxCPM2 graph dimensions and English support.
[openbmb/VoxCPM2 at 7936080](https://huggingface.co/openbmb/VoxCPM2/tree/7936080b41163874f38610f46f438e2c0757f9fd)
is the default revision of the base. Other checkpoints need an explicit commit SHA.

The route selects on `architecture: voxcpm2` in `config.json`, irrespective of
`model_type`, `architectures` or unrelated files. Before fetching the LM it checks
the dimensions in [structure.json](../tts/voxcpm2/structure.json), reads the
`model.safetensors` header by HTTP range and checks all 577 names, shapes and dtypes
(BF16 or F32). LoRA-only and quantized checkpoints are unsupported. It checks
`tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json` for the
73,448-entry vocabulary and special IDs. A different `audiovae.pth` must have the
same state dictionary keys and shapes. All PyTorch checkpoint reads use `weights_only=True`.

The export includes the original README and the checkpoint's LICENSE. Without a license
file, the README must state the same Apache-2.0 or MIT license in its metadata and body.
For Apache-2.0 the license text comes from the pinned `voxcpm==2.0.3` wheel, as for the
base. For MIT the original declaration and attribution are preserved in a copy of the card.
If the card specifies languages they must include English.
Label the resulting speech as AI-generated.
The tested inputs are short, plain English sentences with no reference audio, prompt transcript or cloning.

## Convert and run

Use Linux x86-64, Python 3.12 and uv. The route creates a separate environment from
[tts/voxcpm2/uv.lock](../tts/voxcpm2/uv.lock). It verifies the selected data files against
the Hub tree at the requested commit. The base and Whisper also have fixed SHA-256
digests in [sources.json](../tts/voxcpm2/sources.json). It runs the
writer, reference and scoring processes offline. No Hub Python files are loaded.

```bash
uv run python scripts/convert.py openbmb/VoxCPM2 --check
uv run python scripts/convert.py openbmb/VoxCPM2 --task tts --recipe float32
uv run --frozen python scripts/convert.py alejandro-hp/AlephTTS \
  --revision 8283dfb69c189adeae5d2667a9c2f1cd1ec2f31f --task tts --recipe int8 --out out/AlephTTS
kit=out/VoxCPM2/float32
uv run --frozen --project tts/voxcpm2 python "$kit/speak.py" "$kit" \
  'Please call me back when you get this message.' speech.wav
uv run python scripts/verify_lock.py out/VoxCPM2/VoxCPM2.lock.json
```

Use `--recipe int8` or `--recipe int4` for smaller LMs. Use separate `--out` directories to retain
each lock. The output folder holds 13 LiteRT graphs, tokenizer, tables and a NumPy host.
The standalone host needs `ai-edge-litert==2.4.1`, `numpy`, `tokenizers` and `soundfile`.
It writes mono float WAVs. Model load and XNNPACK weight packing can require several times
the file size in RAM. The context limit is 256 positions including text, token 101 and generated
patches. A missing stop, duration overrun or exhausted cache is an error.

`--check` validates arguments offline for the pinned base. Elsewhere it checks the
header and auxiliary files without downloading the LM. `--smoke` compares the first check sentence.
The default check runs all eight. `--no-gate` builds and locks without scoring.
`convert_report.json` points to the evidence directory. The reference and candidate each
include numerical arrays and WAVs, with steps shaped [patches, 10, 4, 64], final frames,
conditioning vectors and token IDs. The candidate also includes reference-history traces,
`comparison.json` and `asr.json`. To compare several builds against one reference, using
local snapshots verified against the pins above, run from the repository root.

```bash
work=tts/voxcpm2
uv run --frozen --project "$work" python "$work/reference.py" "$MODEL_DIR" kokoro_work/gate_texts.json ref
for recipe in float32 int8 int4; do
  uv run --frozen --project "$work" python "$work/compare.py" "out/VoxCPM2/$recipe" ref "eval-$recipe"
done
uv run --frozen --project "$work" python "$work/score.py" "$WHISPER_DIR" ref eval-float32 eval-int8 eval-int4
```

## Graph contract

* The host widens BF16 token rows losslessly and reads F32 rows directly. It feeds one row
  per call through seven four-layer text shards and two four-layer residual shards.
  The host appends 16 new K/V rows per shard into [16, 255, 128] history.
  The last mask column always exposes the current row. Each KV head serves eight query heads.
  The base LM uses LongRoPE. The residual LM has no rotary embedding.
* The bridge applies finite scalar quantization only on audio positions, projects the
  concatenated semantic and acoustic features and predicts stop. The local encoder processes
  a special token followed by four latent frames. Both local transformers use noncausal attention.
* Seed 42 is reset per sentence. The export saves only independent Gaussian noise and the fixed
  time schedule. Each new patch starts with fresh noise. Upstream CFG-Zero* leaves step one
  unchanged. Nine calls to the shared diffusion graph each compute both velocity branches,
  their projection scale, guidance 2.0 and an Euler update. Timestep MLPs are folded into the
  schedule. The graph takes the previous patch, both LM projections, the current latent, time
  embedding and step size. All intermediate tensors have rank at most four.
* AudioVAE V2 uses the 48 kHz conditioning bucket. Every call consumes four 64-channel
  frames and returns 7,680 samples and 161,856 floats of state. Initialize state once to zero
  per sentence. The decoder retains the input tail of each causal convolution, including
  earlier history when the new chunk is shorter than the tail. A transpose convolution
  with kernel width twice its stride becomes a fully connected projection of adjacent rows.
  Output phase j uses taps stride+j of the previous row and j of the current row.
* Only the 252 transformer projections in the two LMs change in the quantized recipes.
  Int8 uses symmetric per-output-channel weights. Int4 uses signed pairs, low nibble first,
  with a normal float16 scale per 32 weights. Both use LiteRT hybrid fully connected kernels.
  Activation interfaces, the local models, bridge and VAE remain float32.

## Full-checkpoint results

On 2026-12-18 both int8 exports passed the eight-sentence gate on Linux x86-64
(Intel Xeon E5-2620 v2, four-thread PyTorch and LiteRT 2.4.1 XNNPACK). The
AlephTTS revision in the command above supplied its own LICENSE. Both checkpoints
had the same AudioVAE SHA-256. The text and diffusion replays with the native
Linux CPU runner had zero maximum absolute error against the saved LiteRT
outputs for both models. These are CPU measurements; the Android replay is below.

| Checkpoint | Export, GB | RTF | Lowest codec SNR, dB | Lowest forced step cosine | Whisper edits, reference / LiteRT | Peak process tree, GiB |
|---|---:|---:|---:|---:|---:|---:|
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2/tree/7936080b41163874f38610f46f438e2c0757f9fd) | 3.942 | 24.40 | 111.63 | 0.95560 | 0 / 0 of 106 | 19.82 |
| [AlephTTS](https://huggingface.co/alejandro-hp/AlephTTS/tree/8283dfb69c189adeae5d2667a9c2f1cd1ec2f31f) | 3.942 | 10.87 | 113.13 | 0.92713 | 0 / 0 of 106 | 19.16 |

The peak is cgroup v2 `memory.peak` for the whole conversion, including file
cache. Timing varied with host load. The forced cosine threshold applies only
to float32. Some free-run patch counts differ from the earlier measurements
below, even with the same base weights.

## Base precision comparison

Measured on 2026-12-15 on a shared Linux x86-64 host, Intel Xeon Platinum 8488C.
PyTorch and LiteRT 2.4.1 XNNPACK used four CPU threads. RTF is total synthesis
wall time divided by generated audio duration, including text processing and decoding,
excluding model setup, WAV writes, forced runs and scoring. The host was shared with
other work, so timings are indicative. Size is the sum of exported file sizes in decimal GB.

| Run | LM graphs, GB | Export, GB | RTF | Whisper edits / words |
|---|---:|---:|---:|---:|
| PyTorch | — | — | 5.37 | 0 / 106 |
| float32 | 6.804 | 9.030 | 5.58 | 0 / 106 |
| int8 | 1.716 | 3.942 | 4.51 | 0 / 106 |
| int4 | 0.965 | 3.191 | 4.08 | 0 / 106 |

Free-running results below follow the [gate text order](../kokoro_work/gate_texts.json).
The patch and word-edit columns show **reference / float32 / int8 / int4**.
Each precision column gives **trajectory cosine / final-frame cosine / waveform SNR in dB**.
The final-frame cosine compares the overlapping patches at Euler step ten.
A displayed 1.000000 is rounded.

| Sentence | Patches | float32 | int8 | int4 | Edits |
|---|---|---|---|---|---|
| 1. Hello | 27 / 27 / 26 / 24 | 0.999536 / 0.998707 / 15.49 | 0.767384 / 0.498255 / -0.44 | 0.745947 / 0.445360 / -0.73 | 0 / 0 / 0 / 0 |
| 2. Meeting | 23 / 24 / 25 / 24 | 0.963749 / 0.891115 / 1.00 | 0.843059 / 0.581007 / -1.90 | 0.798456 / 0.493500 / -4.42 | 0 / 0 / 0 / 0 |
| 3. Train | 24 / 24 / 25 / 22 | 1.000000 / 1.000000 / 80.21 | 0.865517 / 0.669116 / -1.52 | 0.763145 / 0.420093 / -1.65 | 0 / 0 / 0 / 0 |
| 4. Message | 14 / 14 / 14 / 14 | 1.000000 / 1.000000 / 87.32 | 0.933247 / 0.818681 / 2.99 | 0.916354 / 0.787775 / 0.50 | 0 / 0 / 0 / 0 |
| 5. Window | 32 / 32 / 27 / 26 | 0.972962 / 0.937735 / 8.60 | 0.689498 / 0.365064 / -2.15 | 0.673065 / 0.326529 / -1.91 | 0 / 0 / 0 / 0 |
| 6. Order | 24 / 24 / 24 / 24 | 1.000000 / 1.000000 / 57.76 | 0.852119 / 0.675847 / -1.58 | 0.862463 / 0.693943 / -2.58 | 0 / 0 / 0 / 0 |
| 7. Library | 23 / 23 / 23 / 21 | 0.999997 / 0.999994 / 56.30 | 0.927084 / 0.842676 / 4.10 | 0.691796 / 0.373873 / -0.46 | 0 / 0 / 0 / 0 |
| 8. River | 24 / 24 / 22 / 24 | 1.000000 / 1.000000 / 98.18 | 0.828434 / 0.641442 / 1.16 | 0.690350 / 0.346726 / -2.54 | 0 / 0 / 0 / 0 |

Feeding reference history isolates the accumulated effect of prior generated patches.
The table shows the cosine at step ten and the decoder SNR when given reference frames.
The decoder file is identical across recipes.

| Sentence | float32 | int8 | int4 | Decoder SNR, dB |
|---|---:|---:|---:|---:|
| 1 | 0.99999999938 | 0.98436 | 0.95959 | 113.27 |
| 2 | 0.99999999999 | 0.97532 | 0.93224 | 112.64 |
| 3 | 1.00000000000 | 0.99131 | 0.97130 | 112.28 |
| 4 | 1.00000000000 | 0.99749 | 0.96979 | 114.02 |
| 5 | 0.99999999992 | 0.98568 | 0.94586 | 112.96 |
| 6 | 0.99999999999 | 0.97163 | 0.97030 | 114.69 |
| 7 | 0.99999999999 | 0.99395 | 0.98620 | 121.35 |
| 8 | 1.00000000000 | 0.99475 | 0.93773 | 117.58 |

The free runs diverge even in float32. On sentence 2 an extra patch changes timing and
the sample comparison falls to 1.00 dB. Using reference history restores cosine above
0.999999999 at every float32 step. The smaller LMs change duration and latent trajectories more
substantially. Negative SNR means the squared error exceeds the signal energy.

### Reading the results

The upstream reference is `VoxCPM2Model.generate` in PyTorch 2.10.0+cpu.
The test overrides the model's bfloat16 configuration to float32 **before** constructing caches
and rotary embeddings. No retry, denoiser, prompt or silence trimming is used.
The same eight strings appear in `scripts/tts_route.py` and `kokoro_work/gate_texts.json`.

The comparison checks that the IDs and Gaussian noise match exactly. It computes cosine on the
common patch prefix at each of the ten Euler states and also over the full trajectory. Free runs
use each model's own previous frames and stop predictions. The second run feeds the reference
frame history through the LiteRT encoder and both cached LMs, with all nine diffusion evaluations
still computed by LiteRT. The decoder check streams the reference frames through LiteRT and
compares against the upstream single-call decode. Waveform SNR uses the reference signal power
and the squared difference, with zero padding at the end of the shorter signal and no alignment
or gain change.

The check requires exact tokens and noise, finite scores, at least four patches, a decoder SNR
of at least 60 dB on every sentence and, for float32, at least 0.99 cosine at each step with
reference history. For speech it uses the existing Qwen3-TTS margin of five percentage points
of corpus word error rate above the reference. If the reference itself exceeds
20% corpus word error rate the comparison fails as inconclusive. Whisper transcribes complete free-run WAVs after
polyphase resampling to 16 kHz. Decoding is greedy with
[openai/whisper-small.en at e872752](https://huggingface.co/openai/whisper-small.en/tree/e8727524f962ee844a7319d92be39ac1bd25655a)
and the word normalization in `tts/asr_score.py`. Quantized frame trajectories and free-run SNR
are diagnostics. The error counts describe intelligibility on this small set only.

## Replay on Android

The gate saves the first text and diffusion calls of sentence one in
`check/{base_lm_0,diffusion}.{input.npz,reference.npy}`. Each reference is the
Linux LiteRT CPU result of the same graph from `<out>/<recipe>/`, including
the quantized text shard for int8 or int4. The text result concatenates hidden
and KV rows. Diffusion returns the next latent. Build the small replay runner
with the LiteRT checkout and NDK described below. This mode needs no Rust tokenizer.

```bash
src=/path/to/LiteRT
export VOXCPM2_RUNNER_LIBS="$src/litert/prebuilt/android_arm64"
bash tts/voxcpm2/build.sh android "$src" "$VOXCPM2_RUNNER_LIBS" arm64 --check
export VOXCPM2_RUNNER="$PWD/arm64/voxcpm2-check"
bash tts/voxcpm2/phone_check.sh "$SERIAL" out/AlephTTS cpu int8
```

Supply the passed conversion root, backend `cpu` or `gpu` and variant `float32`,
`int8` or `int4` (defaults gpu and int8). The library folder needs `libLiteRt.so`
and, for GPU, `libLiteRtClGlAccelerator.so`. GPU requires full delegation.
`VOXCPM2_REMOTE_DIR` can name a new scratch directory directly under
`/data/local/tmp`; any other path exits 2 before the phone is touched. The script transfers one graph at a time and removes its scratch directory.
Exit 2 indicates a setup or argument error, 1 a runner or comparison failure,
and 0 a pass. Inspect `check/phone_<variant>_<backend>.json` and
`check/phone-logs/<variant>_<backend>/`. Both graphs must return finite outputs
with cosine at least 0.999, including each text output separately.
On a Pixel 8a the int8 kits of `openbmb/VoxCPM2` and `alejandro-hp/AlephTTS`
passed on both backends (cosine against the CPU reference):

| Model | Backend | Text hidden | Text KV | Diffusion |
|---|---|---:|---:|---:|
| openbmb/VoxCPM2 | CPU | 1.000000 | 1.000000 | 1.000000 |
| alejandro-hp/AlephTTS | CPU | 1.000000 | 1.000000 | 1.000000 |
| openbmb/VoxCPM2 | GPU | 0.999975 | 0.999504 | 1.000000 |
| alejandro-hp/AlephTTS | GPU | 0.999967 | 0.999511 | 1.000000 |

A text graph cut to 100 kB made the runner crash and the script exit 1.

## Native runner and delegation

Build from a clean [LiteRT checkout](https://github.com/google-ai-edge/LiteRT/tree/e017548d4fb39670fff2d0bb19293b94ad3fcfe2)
with the shared libraries materialized from Git LFS. The script verifies the header commit
and library hashes in `phonon_tts_work/phone/runtime.json`. It reuses that route's C API wrapper
and Rust tokenizer. The native English runner removes the tokenizer's automatic BOS.
It uses a two-thread CPU configuration. Install Rust with the `aarch64-linux-android` target
and set `ANDROID_NDK_HOME` to the Linux NDK directory (tested with r27c).

```bash
src=/path/to/LiteRT
bash tts/voxcpm2/build.sh linux "$src" "$src/litert/prebuilt/linux_x86_64" native
bash tts/voxcpm2/build.sh android "$src" "$src/litert/prebuilt/android_arm64" arm64
mkdir phone
cp arm64/voxcpm2 "$src/litert/prebuilt/android_arm64/libLiteRt.so" phone/
cp -r out/VoxCPM2/int4 phone/
(cd phone && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum >SHA256SUMS)
```

For a high-memory arm64 phone with that folder at `/data/local/tmp/voxcpm2`, run

```bash
adb shell 'cd /data/local/tmp/voxcpm2 && sha256sum -c SHA256SUMS && chmod 755 voxcpm2 && LD_LIBRARY_PATH=. ./voxcpm2 int4 "Please call me back when you get this message." speech.wav'
```

The program writes 48 kHz mono PCM16 and never plays it. It keeps all graphs resident.
This was not run on a physical phone. On the same Linux host, the native runner and Python
runner both produced 107,520 samples on sentence 4. SNR against Python after writing PCM16
was 78.09 dB for int8 and 81.04 dB for int4. Both native WAVs had zero Whisper errors.

On 2026-12-15 the only Vulkan adapter was Mesa llvmpipe (LLVM 20.1.2, CPU software).
The LiteRT WebGPU probe checks full delegation, executes one synthetic input per graph
and checks a nonzero finite output norm. All 13 float32 graphs and the nine distinct int8
LM shards passed. Raw blockwise int4 aborted during WebGPU initialization with
`munmap_chunk(): invalid pointer`, reproduced on an isolated `FULLY_CONNECTED`.
There was no per-op refusal list. Use the following fallback on the LM shards only.

```bash
libs="$src/litert/prebuilt/linux_x86_64"
export LD_LIBRARY_PATH="$libs"
mkdir -p expanded
for f in out/VoxCPM2/int4/*lm_*.tflite; do
  dest=expanded/$(basename "$f")
  uv run --frozen --project tts/voxcpm2 python tts/voxcpm2/expand_int4.py "$f" "$dest"
  native/voxcpm2 --probe-gpu "$libs" "$dest"
done
```

The rewrite sign-extends each nibble, multiplies by its stored block scale in float32,
removes quantization from the weight tensor and replaces the hybrid FC with float32 FC.
The stored weight values are exact. Activation arithmetic changes. All nine expanded
shards passed, growing from 964,864,580 to 6,910,280,948 bytes. This is a software
delegation check only. Hardware GPU speech quality, latency and memory remain unmeasured.

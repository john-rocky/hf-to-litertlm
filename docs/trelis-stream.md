# Trelis streaming transcription

From a checkout with uv and a C++17 compiler on PATH, run

```bash
uv run --frozen python scripts/convert.py Trelis/streaming-transcription-1 \
  --revision 653644a05787ee9443c39587f748c41a292c4f36 --out out/trelis
```

Use a fresh output directory. The default is dynamic int8. For float32 add
`--recipe float32` and choose another folder. `--check` checks the arguments without
fetching weights. `--no-gate` builds the locked artifacts and skips the audio comparisons.
Only a full passing check produces `converted_pass`. Exit codes are 0 for success,
1 for a failed comparison, 2 for a refusal and 3 for a build or check error.

The [pinned release](https://huggingface.co/Trelis/streaming-transcription-1/tree/653644a05787ee9443c39587f748c41a292c4f36)
has 2,349,217,408 stored BF16 parameters, including separate embedding and output
matrices. Its LICENSE is Apache-2.0. The card lists 20 languages. The check covers
clean English only. The model declares `qwen3_asr`, but its streaming config requires
480 ms encoder chunks and a decoder that yields between chunks. The offline Qwen3-ASR
loop cannot do that. The route takes this repo at this SHA only.

## Files and streaming state

The converter reads the checkpoint anonymously, verifies the SHA-256 of each input,
loads the original layers with the checkpoint's tensor names and exports one graph per
process. For int8, LiteRT Quantizer applies `dynamic_wi8_afp32` to the in-memory float32
export. Each graph's weight types and signatures are checked before the process exits.
The ten files live directly in the output directory.

| File | Signature | Operation |
| --- | --- | --- |
| audio.tflite | encode | Map 128 × 48 log-mels to six 2048-wide vectors. Attend over the current chunk and up to 96 previous vectors. |
| embed.tflite | embed | Look up eight int32 IDs, ignoring padding on short calls. |
| block0.tflite through block6.tflite | prefill, decode | Four decoder layers per file. Process eight positions together or one token at a time. |
| head.tflite | head | Normalize and project the final hidden state to 151,936 logits. |

Both attention paths take additive masks as inputs (zero or −30000) and return
new keys and values. The host shifts the encoder history by six. It keeps the prompt
in the decoder's 128 positions and evicts the oldest complete audio/text chunk on
overflow. Rotary positions continue from the absolute token count. Each audio prefill
wraps the six vectors between IDs 151669 and 151670. Greedy ID 151669 yields,
151645 or 151643 stops immediately. A chunk with no yield or stop in 32 decisions
fails. Otherwise decoding ends with the last padded chunk.

Run the copied host with NumPy and ai-edge-litert 2.4.1. It reads mono 16 kHz PCM16
WAV and writes text. `prompts.json`, `tokens.bin` and `tables.bin` hold encoded prompts,
ByteLevel pieces, Hann, Slaney and rotary tables. The host joins token bytes before
decoding UTF-8. It accepts `--language auto` or a name in the prompts file and
`--mode clean` or `--mode verbatim`.

```bash
uv run --frozen python out/trelis/host.py speech.wav
uv run --frozen python scripts/verify_lock.py out/trelis/streaming-transcription-1.lock.json
```

`Recognizer.stream(chunks)` consumes float32 arrays shaped [128, 48] and yields
each chunk's token decisions, including the final control ID. The WAV frontend
uses a centered 400-sample FFT, hop 160 and recording-wide log floor. It needs
the whole waveform. FFT rounding can change greedy decisions across frontends.
The lock records the converter commit, scripts, toolchain, sources, graph and
host file hashes. Replay rebuilds without the check and compares the root artifacts.

## CPU check

The source is [LibriSpeech test-clean](https://www.openslr.org/resources/12/test-clean.tar.gz),
SHA-256 `39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23`.
LibriSpeech © 2014 Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The archive is cached under `HF_HOME/trelis-stream`. The first ten filenames from each
of 1089-134686, 1188-133604, 121-121726 and 1221-135766 give 40 clips, 368.5050625 s
and 924 human words. SoundFile from the frozen asr project decodes the FLACs. Keep
every sample, pad to the next multiple of 7,680 samples and append two silent chunks.

The checkpoint's Whisper feature extractor computes each recording's features once.
The original weights run in eager PyTorch float32 through the fixed streaming layers.
LiteRT runs the exported files independently. Both use the same host, features,
19-token clean English prompt, fresh caches, greedy loop and four CPU threads.
`asr_gate.json` records labels, texts, IDs, grouped decisions, evictions, file sizes,
edits and timings. CPU seconds sum process time across threads. Wall seconds measure
elapsed time. Both rates divide loop time by unpadded duration, excluding setup and
feature extraction.

Lowercase and extract `[a-z0-9']+`. Sum word Levenshtein edits per clip and divide by
the total words of the corresponding reference. All 40 distinct cases must be present.
The check uses unrounded counts and requires all three conditions.

* LiteRT WER against the labels ≤ original WER against the labels + 0.01 absolute.
* LiteRT WER against the original's own transcript ≤ 0.02.
* No empty LiteRT transcript where the original produced text.

## Android CPU check

The checked build includes `phone/` with C++ source, an arm64 API 24 build script
and `baseline.json`. The first ten cases have `check/<id>.input.npz` with signed
16-bit PCM under `pcm` and `check/<id>.reference.json` with the original transcript
and LiteRT CPU transcript and IDs. The latter use the runner's portable FFT compiled
on the host with contraction disabled. The phone recomputes these features from PCM.

With the Android NDK r29 at `ANDROID_NDK_HOME`, Python 3.11 or newer, curl, tar and
one authorized device, run

```bash
bash out/trelis/phone/build.sh
trelis_stream_work/phone_check.sh SERIAL out/trelis cpu int8
```

The build fetches and checks the LiteRT 2.4.1 headers and Android library. Use
`float32` or `f32` for the optional recipe. The check covers CPU only. GPU is
unverified and the script refuses `gpu`.

Run `phone/build.sh` from the conversion output being checked. The converter
generates `phone/prompt.h` from the same clean English token IDs it writes to
`prompts.json` and uses for the reference. The build compiles that header into
the runner. To reuse a built runner across conversions, confirm that their clean
English prompt IDs match the IDs in the header it was built with. The check does
not read the prompt compiled into the runner.

`TRELIS_RUNNER` and `TRELIS_RUNNER_LIBS` can point to the built runner and the
directory containing `libLiteRt.so`. They default to `OUT_DIR/phone/runner`
and `OUT_DIR/phone`. Otherwise the check reads only the ten graphs, `tables.bin`,
`tokens.bin`, `convert_report.json`, the lock and the ten fixture pairs in
`check/`. It uses `adb` on `PATH`, or `adb.exe` on WSL with `wslpath` for host paths.

Set `TRELIS_REMOTE_DIR` to use a specific fresh `/data/local/tmp/<name>`
directory on the device. Use a name that starts with a letter, digit or
underscore and contains only letters, digits, underscores, dots, plus signs
or hyphens. The default is a unique directory. The check verifies the pushed
files, runs four CPU threads, pulls JSONL and removes its directory, also when
SIGTERM stops it during a device step. It plays no audio, changes no settings and sends no expected answers.
`check/phone_int8_cpu.json` reports each case's edits, token equality and elapsed
seconds per audio second under `images`. Each case must have WER ≤ 0.02 against
the portable LiteRT reference. Token equality is diagnostic. Exit 0 requires
all ten cases to pass and a successful runner and transport. Other results exit 1.

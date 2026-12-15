# Inworld Voice Isolator

Export both v1 checkpoints for mono speech at 48 kHz. The converter accepts only this [Hub release](https://huggingface.co/inworld/voice-isolator/tree/9b0285b3fe8403aa8e2f1dbb2165a80a4294c970). Use Python 3.12, uv and a fresh output directory.

```sh
uv run --frozen python scripts/convert.py inworld/voice-isolator --revision 9b0285b3fe8403aa8e2f1dbb2165a80a4294c970 --out out/voice-isolator
uv run --frozen python scripts/verify_lock.py out/voice-isolator/voice-isolator.lock.json
```

The route downloads the public files anonymously and verifies [their SHA-256 digests](../voice_isolator_work/source-sha256.json). It also checks the archive digest of the [inference package and example audio](https://github.com/inworld-ai/voice-isolator/tree/c73b3fab81a870410cbac50d2f05f25edc4d10aa) before extracting code. The cache is under `$HF_HOME/voice-isolator`. The source includes the architecture in each safetensors header. The exporter and reference run in a separate [frozen uv project](../voice_isolator_work/pyproject.toml) with LiteRT Torch 0.11.1 and the plain PyTorch selective scan on CPU.

The output contains `denoiser-float32.tflite`, `denoiser_realtime-float32.tflite`, `host.py`, `LICENSE` and `NOTICE`. The lock records those five artifacts, the sources, scripts and environment. Replay builds in a fresh directory and compares bytes. `--check` tests eligibility without downloading weights. `--no-gate` builds float32 for replay with status `built`. Only a successful CPU check yields `converted_pass` in `convert_report.json`.

## Run on CPU

The [host](../voice_isolator_work/host.py) requires only NumPy and the LiteRT interpreter. From the output directory, supply a 1-D array of finite float32 samples at 48 kHz. For example, use a saved input from the check.

```sh
uv run --no-project --with numpy==2.5.5 --with ai-edge-litert==2.4.1 python host.py denoiser-float32.tflite check/sample_14.npy isolated.npy
```

Use `Runner(path).offline(audio)` for a complete recording. To push variable-size pieces into a stream, keep one session per recording.

```python
import numpy as np
from host import Runner, Stream

session = Stream(Runner("denoiser_realtime-float32.tflite", threads=4))
audio = np.load("check/sample_14.npy")
parts = [session.push(audio[i:i+24000]) for i in range(0, len(audio), 24000)]
parts.append(session.flush())
isolated = np.concatenate(parts)
```

Each graph runs the band encoders, seven alternating attention and Mamba blocks, and decoder heads. The host uses a centered 2,048-point periodic Hann STFT with hop 480. The `serving_default` signature takes float32 `args_0` shaped `[1,1025,T,2]` in batch, frequency, time, real/imaginary order. Float32 `output_0` is `[1,1025,T,4]`, the mask delta and residual as complex pairs. The host applies the bounded mask and residual, inverse FFT, Hann overlap-add with squared-window normalization, and adds the input waveform.

### Offline

`T = 101` per independent one-second window. The host uses reflection at both ends. For a short last segment, the final full window ends at the clip end and only its new suffix is kept. Clips shorter than one second are zero-padded first and trimmed afterward. This fixed forward has less context than the package's default 8-second render with 2-second overlaps. Window boundaries may be audible.

### Realtime

`T = 50` per call (500 ms of frame hops). The host starts with zeros and pads the final block, keeping only valid predictions. It waits for a full block during normal pushes, so an early push can return an empty array. Keep the two pending spectra for the trained 20 ms look-ahead, then repeat the last valid prediction on flush. The host retains unfinished samples, synthesis overlap and envelope, and the frame counter. The block adds buffering delay. The checkpoint name does not imply live throughput on CPU.

| Inputs | Outputs | Float32 shape | Meaning |
|---|---|---|---|
| `args_1` | — | `[50,1250]` | Additive mask, 0 visible and −1e9 otherwise |
| `args_2/3`, `6/7`, `10/11`, `14/15` | `output_1/2`, `5/6`, `9/10`, `13/14` | `[46,8,1200,64]` each | Unrotated keys and values of four time attention layers |
| `args_4/5`, `8/9`, `12/13` | `output_3/4`, `7/8`, `11/12` | `[46,1024,3]` and `[46,1024,16]` | Three convolution tails and selective-scan states |

Initialize all 14 state tensors to zero. Feed each `output_i` for `i = 1…14` back to `args_(i+1)`. One state set occupies about 873 MiB. Allow several GiB for the interpreter, copies and working memory. Keys are rotated inside the graph relative to the current block. The mask excludes unused slots, future frames and lags of 1,200 frames or more.

## Acceptance check

[Reference](../voice_isolator_work/reference.py) and [comparison](../voice_isolator_work/check.py) use the same two complete noisy speech examples from the pinned source. Sample 14 lasts 10.77 s and sample 15 lasts 9.02 s. Offline uses the original network on the same one-second windows. Realtime uses the package's `Stream` on successive 24,000-sample pushes and a final flush. Both streams carry their own state for the whole clip. Each nonempty LiteRT emission, including the flush, is scored against the corresponding samples of the concatenated source output. The check also scores each complete recording. No gain or time alignment is fitted.

| Precision | Waveform maximum absolute error | Waveform cosine | STFT magnitude relative L2 |
|---|---:|---:|---:|
| float32 | ≤ 0.001 | ≥ 0.9999 | ≤ 0.01 |
| dynamic int8 | reported | ≥ 0.999 | ≤ 0.05 |

Cosine is the normalized dot product. Relative L2 divides the norm of the magnitude difference by the reference magnitude norm, with the same FFT, hop and window and centered reflection padding for scoring. The check requires finite float32 waveforms of equal length. It also verifies the signature and the dense and depthwise weight types. `check/compare.json` contains all scores, offsets, graph sizes and four-thread CPU milliseconds per second of audio. Timing covers both clips including host work and state transfer, excluding interpreter construction, file I/O and scoring. The `check/` folder retains input, reference and LiteRT arrays.

Use `--recipe int8` with a separate output directory to try `dynamic_wi8_afp32`. This recipe always runs the check. When either graph misses a limit, the command refuses the pair with exit 2, preserves the comparison and records failing measurements in the report. No graphs or lock are delivered on that path. On an Intel Xeon Platinum 8488C with LiteRT 2.4.1 CPU on Linux (2026-12-15), the realtime trial missed the limits on quiet emissions, including the end of sample 14 (cosine 0.473804, STFT relative L2 1.46918).

## Pixel 11 Pro results

On 2026-12-16 a separate test build ran the realtime float32 graph on a Pixel 11 Pro with LiteRT 2.4.1 CompiledModel. It fed the 22 blocks of sample 14 with the state carried on the phone and compared each `output_0` with the Linux LiteRT output.

| Accelerator | Max error | Min cosine | Median ms per 500 ms block |
|---|---:|---:|---:|
| CPU, 4 threads | 4.80e-06 | 0.9999999999999 | 3,137 |
| GPU | 2.46 | 0.949 | 16,134 |

The CPU output matches Linux but takes about 6 s per second of audio, so the realtime graph cannot keep up with live input on this phone. The GPU accelerator placed 1,629 of 6,952 nodes on the GPU in three partitions and returned wrong values.

Inworld AI's code and weights are Apache-2.0. See the [upstream notice](../voice_isolator_work/NOTICE). The examples mix generated noise with LibriSpeech recordings © 2014 Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The check copies the source attribution into its output.

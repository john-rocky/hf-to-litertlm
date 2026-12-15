# Overtone stereo bandwidth extension

```sh
uv run --frozen python scripts/convert.py mrfakename/overtone --revision 779a51098736eab030fc2985e0e359009a55e47a --out out/overtone
uv run --frozen python scripts/verify_lock.py out/overtone/overtone.lock.json
```

Use a fresh output directory. The route checks the SHA-256 of both checkpoints, their configurations, the card and its five inputs from the [Apache-2.0 release](https://huggingface.co/mrfakename/overtone/tree/779a51098736eab030fc2985e0e359009a55e47a). It verifies the [inference source archive](https://github.com/fakerybakery/overtone/tree/61fa5b7069d7b17a7230debda6c37b4e92a8534e) before loading the model. The exporter and reference run in the frozen Python 3.12 environment in `overtone_work/`. For local inputs set `OVERTONE_SNAPSHOT` to the Hub snapshot directory and `OVERTONE_ARCHIVE` to the pinned GitHub tar.gz. The same hashes apply. `--check` only checks eligibility and cached Hub files.

## Run a graph

The conversion writes `overtone-base-f32.tflite` (30.8M parameters), `overtone-small-f32.tflite` (18.7M) and their shared `hann.npy` window. Keep the window next to the graphs. The [host](../overtone_work/host.py) needs NumPy and ai-edge-litert at inference time. Supply 48,000 Hz stereo float32 samples shaped `[2, N]`. The result has the same shape, without output clipping.

```python
import numpy as np
from overtone_work.host import Forward, enhance

forward = Forward("out/overtone/overtone-small-f32.tflite")
restored = enhance(np.load("stereo-48k.npy"), forward, seed=42)
np.save("restored.npy", restored)
```

Each graph contains the complete learned forward including the Axial DiT. The `serving_default` signature uses float32 throughout.

| Tensor | Shape | Meaning |
|---|---|---|
| `args_0` | `[1, 4, 1024, 255]` | Current state |
| `args_1` | `[1, 4, 1024, 255]` | Input spectrum |
| `args_2` | `[1]` | Time, 0 or 0.5 |
| `output_0` | `[1, 4, 1024, 255]` | Predicted endpoint |

The host advances 97,536 samples per 130,048-sample chunk. It reflects a short final chunk to the fixed size, including a whole input shorter than one chunk. The upstream single-chunk path uses the input length directly. The comparison covers eight-second inputs only.

The host normalizes RMS to 0.1 and transforms mid and side with a centered 2,048-point periodic Hann STFT at hop 512. It drops Nyquist and packs real and imaginary mid, then real and imaginary side, with cube-root magnitude compression. Small FFT rounding differences near zero are amplified by this compression. The [NumPy forward FFT](../overtone_work/fft.py) uses fixed radix stages and float32 rounding matched to the Linux AVX2 CPU reference.

The prior adds frequency-shaped Gaussian noise with seed 42 plus the chunk index. The first Euler step moves halfway to the prediction at time 0. The second takes the prediction at time 0.5 from that updated state. The host reverses compression, inserts a zero Nyquist bin, computes the inverse STFT, restores stereo and gain, and combines chunks with cosine fades.

## CPU check

The [check](../overtone_work/check.py) decodes Dreams, Get Lucky, Jigsaw Falling Into Place, Levitating and Take Five with the pinned loader. For each checkpoint it runs the author's float32 `Overtone.enhance` with two Euler steps and seed 42. The NumPy host independently restores the same decoded samples through the LiteRT CPU interpreter. Each clip takes four chunks and eight forward calls.

For `converted_pass`, every clip of each float32 graph must have waveform maximum absolute error ≤ 0.001, waveform cosine ≥ 0.99999 and 9–24 kHz relative L2 ≤ 0.001. Waveform metrics flatten both channels. The spectral metric uses linear magnitudes from the final left and right channels, the same centered Hann window and hop, and bins 384 through 1024 inclusive. It divides the L2 norm of the magnitude difference by the PyTorch magnitude norm. These are numerical checks. They do not measure listening quality.

The optional `--recipe int8` also quantizes both graphs with `dynamic_wi8_afp32()`. Each int8 clip must have 9–24 kHz relative L2 ≤ 0.02. If either candidate fails, the command exits 2 with both errors, retains the checked float32 graphs and writes a float32 lock. The default builds float32 only.

`check/compare.json` contains per-clip results. `convert_report.json` gives the worst errors and minimum cosine independently per graph. Lock replay rebuilds both float32 graphs and the shared window in a new directory with `--no-gate` and compares sizes and SHA-256 digests.

## Linux CPU results

On 2026-12-16, the four-thread CPU check on an Intel Core Ultra 9 386H under WSL2 measured the following extrema across the five clips. The optional int8 candidates exceeded the high-band limit on Take Five. The route retained only the two float32 graphs.

| Graph | Bytes | Max waveform error | Min waveform cosine | Max 9–24 kHz relative L2 | Result |
|---|---:|---:|---:|---:|---|
| `overtone-base-f32.tflite` | 123,737,984 | 2.05785e-05 | 0.99999999999592 | 2.739064e-05 | Pass |
| `overtone-small-f32.tflite` | 75,264,432 | 1.811981e-05 | 0.99999999999723 | 1.929246e-05 | Pass |
| `overtone-base-int8.tflite` | 32,497,632 | 0.07298917 | 0.99981502983428 | 0.1740504 | Refused |
| `overtone-small-int8.tflite` | 19,873,344 | 0.08759878 | 0.99989197379250 | 0.1727386 | Refused |

## Android CPU forward check

```sh
overtone_work/phone_check.sh SERIAL out/overtone cpu f32
```

Set `OVERTONE_RUNNER` to an Android build of the [one-shot LiteRT runner](../mrt3_work/phone/once.cc) and `OVERTONE_RUNNER_LIBS` to the directory containing its `libLiteRt.so`. The checked build saves the inputs and predictions for the small graph's two steps on the first Dreams chunk in `check/fixtures/step0` and `step1`. Each directory holds three little-endian float32 tensors in signature order and one Linux LiteRT prediction.

The script pushes the small graph and the three fixed inputs per step. It compares each returned tensor independently with its Linux prediction. Both must have the expected size, finite values and maximum absolute error ≤ 0.001. This covers two forwards only. The script writes `check/phone_f32_cpu.json` and prints a JSON line with `passed`, `step0` and `step1`. Exit codes are 0 for a pass, 1 for a failed run or comparison and 2 for usage or missing files. The phone check has not been run.

## Pixel 8a results

On 2026-12-16 a separate test build ran both float32 graphs on a Pixel 8a with LiteRT 2.4.1 CompiledModel, eight forwards each, compared with the Linux LiteRT outputs.

| Graph | Accelerator | Max error | Min cosine | Median ms per forward |
|---|---|---:|---:|---:|
| small | CPU, 4 threads | 4.95e-05 | 0.99999999997 | 4,272 |
| base | CPU, 4 threads | 9.67e-05 | 0.99999999986 | 13,622 |
| small | GPU | 3.29 | 0.570 | wrong output |
| base | GPU | 3.24 | 0.662 | wrong output |

The CPU results match Linux. Each 2.03 s chunk takes two forwards, so the CPU needs about 4.2 s (small) and 13.4 s (base) per second of audio. The GPU accelerator placed 268 of 1,502 nodes (small) and 326 of 2,010 nodes (base) on the GPU and returned wrong values on every forward. Use the CPU.

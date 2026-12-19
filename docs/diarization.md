# Speaker diarization and segmentation

Use the repository checkout and Python 3.12. The reference environment is
created automatically with its own frozen lock.

```bash
uv sync --frozen
uv run --frozen python scripts/convert.py pyannote-community/speaker-diarization-community-1 --revision 8a527374977391da736e0daaef26855d949d9685 --out out/meeting
uv run --frozen python scripts/verify_lock.py out/meeting/speaker-diarization-community-1.lock.json
uv run --frozen python out/meeting/run.py meeting.wav --out turns
```

A local model directory also works. Use a fresh output directory. The model
card is copied with its stated license and source revision. Review the terms
before use. The route makes no licensing decision.

## Inputs and outputs

The route recognizes the YAML model declaration for PyanNet with
`pytorch_model.bin`, a single Lightning checkpoint, or SpeakerDiarization
with local segmentation, WeSpeakerResNet34 and PLDA weights.

On the Hub, the library or tags must identify `pyannote-audio` or
`pyannote.audio`, unless all four bundled weight paths and `config.yaml`
are present. Unmarked YAML and checkpoint filenames are shared with
unrelated converters. For an unmarked standalone model, use a local
folder with the exact PyanNet declaration or a Lightning archive with
PyanNet architecture metadata. `--check` reports `accepted` at the
metadata gate. It downloads no weights and runs no reference model.
Conversion verifies the checkpoint architecture and tensor shapes.
Source parameters may be float32, float16 or bfloat16. Only BatchNorm
batch counters may be scalar int64.

Config names are checked against a closed list. The reference uses weights-only loading
with Specifications, Problem, Resolution and the TorchVersion string
used by older Lightning checkpoints, then strict tensor loading
into the corresponding trusted classes. It runs the original model or
SpeakerDiarization object on in-memory audio with telemetry disabled.
Remote component references, other model classes, quantized and converted
inputs are refused.

The output folder is portable. Run `run.py` with NumPy, SciPy and
ai-edge-litert. It accepts a mono 16 kHz WAV, pads the last chunk and
writes ordinary and exclusive RTTM files. Standalone models produce
speech and overlap plus a separate local-speaker RTTM with chunk-specific
labels. A local speaker number has no identity across chunks.

Segmentation takes a batch of one waveform with one channel. It uses
independent forward and reversed sequence LSTMs and resets state every
window. The check times both batch-major and time-major layouts on CPU,
measures decoded frames for each, and selects the faster passing layout by
median thread CPU time. The lock replays the chosen layout and precision.
Embedding shares the ResNet trunk across the chunk's speakers. Its inputs
are the centered Kaldi filterbank and binary masks sampled at pooling
resolution. Empty and one-frame masks have zero standard deviation. The
host follows the configured clean-frame fallback and uses PLDA, centroid
linkage, VBx, constrained assignment and count-based reconstruction.

## Check

The default checks float32 and fp16 storage, using fp16 when it passes.
The fp16 recipe keeps small constants and the analytically generated
Sinc filters in float32. Compute is float32. Select one recipe with
`--recipe float32`, `--recipe fp16` or `--recipe int8`. The optional int8
weights use per-channel scales and the stricter float32 cosine floor.
A failed precision is excluded. `--no-gate` produces an unchecked build.

See [audio sources and changes](../diarization_work/ATTRIBUTION.md).
The check requires 99.9% matching decoded frames overall and 99.5% for
each recording. Full pipelines additionally require every embedding to
reach cosine 0.9999 in float32 or 0.999 in fp16, matching speaker counts,
DER against the original at most 1% per recording and 0.5% overall, and
an increase of at most 0.5 percentage points against truth. An original
DER above 30% makes the comparison inconclusive. The scorer uses optimal
assignment, no collar and scored overlap. The offline fixture compares
it with pyannote.metrics. Inspect `check/diarization_check.json` for the
turns, individual measurements and decisions. The evaluation notice is
in `check/ATTRIBUTION.md`, including for failed comparisons.

For standalone segmentation, compare speech and overlap against the
true turns without matching identities. At every instant count active
truth speakers, capped at two. The prediction counts the active speech
and overlap tracks. Integrate the absolute difference over time and
divide by the integrated capped truth count across all recordings,
including false alarms in the numerator. No collar is applied. A silent
reference on speech has 100% error. Above 30% reference error the result
is inconclusive and fails. The converted error may exceed the reference
by at most 0.5 percentage points. The same rules apply to the selected
phone recording.

On Linux x86-64 CPU the community pipeline above matched 412,887 of
412,889 frames with float32 weights and 412,877 with fp16. The minimum
cosines over 2,103 embeddings were 0.9999999996 and 0.99999378,
respectively. Both gave 16.2249% DER against truth, matching the original
over the eight recordings. The generated Kaldi front end differed from
torchaudio by at most 0.000279 on the seeded probe. The conversion report
records the full corpus results of each run.

## Native check

```bash
NDK=/path/to/ndk diarization_work/build_android.sh out/android
export DIARIZATION_RUNNER="$PWD/out/android/diarization"
export DIARIZATION_RUNNER_LIBS="$PWD/out/android"
export DIARIZATION_REMOTE_DIR=/data/local/tmp/diarization-check
diarization_work/phone_check.sh "$SERIAL" out/meeting cpu fp16
diarization_work/phone_check.sh "$SERIAL" out/meeting gpu fp16
```

Use the published variant shown in `decisions.precision`. The script
requires an unused remote folder. It runs the complete bjruf fixture,
pulls segmentation before preparing changed masks and writes the result
to `check/phone_<variant>_<backend>.json`. Before starting the runner,
the script makes private copies of the graphs, parameters, any PLDA tables,
audio, reference arrays, reference and truth RTTMs and any embedding
inputs and targets. It checks each copy against the selected conversion
lock (`artifacts` and `phone_inputs`) and uses only these copies.
The CPU interpreter handles recurrent state. The GPU mode
requests GPU acceleration for embedding and fails if no nodes delegate.
Embedding timing is amortized across the masks in a single call. No
hardware GPU measurement is claimed.

For a Linux x86-64 CPU runner, set `LINUX_LIBS` to the ai_edge_litert
package directory and use a separate build directory. This uses the
PyPI tflite-runtime 2.14 C++ interpreter for segmentation and LiteRT
2.4.1 CompiledModel for embedding. The Python wheel with the latter
library exports no interpreter C API. The Linux build links the system
libpython3.12 to resolve the wheel's unused Python bindings.

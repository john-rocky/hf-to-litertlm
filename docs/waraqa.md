# Waraqa Arabic line recognition

Start with an image of one line. The reader returns Unicode in logical reading
order, including mixed Arabic and Latin text. It does no page segmentation.

```sh
uv run --frozen python scripts/convert.py ieasybooks-org/waraqa --revision 6b7b57c6ce46d284612b5995106e5c7d3964c816 --out out/waraqa
uv run --frozen python scripts/verify_lock.py out/waraqa/waraqa.lock.json
uv run --frozen --project waraqa_work python waraqa_work/read_lines.py out/waraqa waraqa_work/lines/*.png
```

Omit `--revision` to resolve the current Hub commit. Substitute a compatible
repository ID to convert another reader. Automatic detection inspects
safetensors headers by range request when the repository also has an ONNX
file and the config has no `model_type`. The header must contain a JSON
alphabet list and a JSON config with `line_height`, `heads`, `n_classes`,
`d` and `layers`. The search includes subdirectories. A single reader
must match the embedded JSON alphabet and config and the complete tensor
inventory. Use `--task ocr-line-reader --check` for just that preflight and
the presence of an ONNX candidate. Full conversion verifies source digests,
loads the checkpoint strictly and checks the ONNX files themselves. It runs
no source repository Python.

The [inference port](../waraqa_work/NOTICE) uses the checkpoint's class count,
hidden dimension, depth, head count and line height. It disables the PyTorch
attention fast path for export, adds zero or −10,000 to attention scores and
uses a bounded row maximum for log-softmax. Every exported subgraph is checked
for non-finite constants and constants outside the binary16 range.

## Output

* `reader-f32.tflite` and, when it passes, `reader-int8.tflite` (dynamic int8
  weights with floating-point activations). Both use the same interface.
* `reader.json` describes the source, strides and shapes. Pass float32
  `image` of shape `[1, 1, H, W]` with ink 1 and paper 0, padded on the right.
  Pass int32 `width` of shape `[1]` containing the unpadded pixel width.
  The float32 output holds log probabilities over CTC classes. Keep the first
  `ceil(width / 4)` frames, collapse adjacent repeated argmax IDs, remove
  blank 0 and look up each remaining ID minus one in `alphabet.json`.
* The `line` signature is 16 times the line height in width. The
  `long_line` width is the metadata maximum, defaulting to 32 times the
  height, rounded up to a multiple of four. When the exporter cannot share
  weights, the report records the fallback to `long_line` alone.
* The output includes the CPU reader and its environment. Run
  `uv run --project out/waraqa --frozen python out/waraqa/read_lines.py out/waraqa IMAGE --variant int8`
  to use the smaller file. The default is float32.

## Checks

Every conversion runs these checks, including lock rebuilds and conversions
with `--no-gate`. The [locked reference environment](../waraqa_work/uv.lock) runs ONNX Runtime
on CPU. The reader must match the alphabet and input height, accept the
Waraqa image and widths inputs and contain floating-point weights. The
converter skips files listed as book models or dynamic int8 variants.
The checkpoint and ONNX metadata must agree on version and maximum width
when both specify them. Float32 takes precedence over half precision.
Within a precision, the checkpoint filename stem breaks ties. Remaining
ties stop conversion and list the candidates.

The ONNX and LiteRT runs receive the same line crops, resizing and padding.
If a signature gets no crops, it also runs the first crop at its own padded
width. This extra comparison stays separate from the saved phone inputs.
See the [rendering notes](../waraqa_work/ATTRIBUTION.md) for the source
of the check images.

The original must have at most 30% character error across the suite after
NFC normalization and removal of Arabic vowel marks. Float32 must match
every collapsed CTC ID. The maximum absolute difference from ONNX across
all class log scores on valid frames (`max_abs_error`) must be at most 1.0
for float32. The report also records this value for dynamic int8 without
applying a score limit. Dynamic int8 may differ on at most one line and
use at most 1% edits across all reference IDs. Each check requires finite
outputs including padding. An int8 miss leaves a checked float32 conversion
with the measured miss in `convert_report.json`. The lock includes
`check/*.input.npz`, valid-frame `check/*.reference.npy` and
`check/compare.json`, so replay repeats the check.

On Linux x86-64 CPU, the pinned command above selected the half-weight
`models/v1.onnx`. Both files matched all 505 reference IDs across 16 lines.
The original and each export had zero edits across 465 normalized characters.
One line reached 1,218 pixels after resizing and used `long_line`.

| File | Bytes | Constant bytes shared across signatures | Largest absolute constant |
|---|---:|---:|---:|
| Float32 | 47,423,424 | 47,069,916 | 10,000 |
| Dynamic int8 | 12,723,104 | 11,835,132 | 10,000 |

## Optional Android check

Use the unchanged [native runner](../irodori_tts_work/phone/dit.cc).
Set `LITERT_SOURCE` to a LiteRT checkout and `WARAQA_RUNNER_LIBS` to the
Android library directory containing `libLiteRt.so` and, for GPU,
`libLiteRtClGlAccelerator.so`. With the Android NDK configured, run

```sh
bash irodori_tts_work/phone/build.sh android "$LITERT_SOURCE" "$WARAQA_RUNNER_LIBS" out/runner
export WARAQA_RUNNER=out/runner/dit
export WARAQA_RUNNER_LIBS
bash waraqa_work/phone_check.sh "$SERIAL" out/waraqa gpu f32
bash waraqa_work/phone_check.sh "$SERIAL" out/waraqa cpu int8
```

The script runs only on a folder whose last conversion passed, and only
with the model file and comparison that its lock lists. It creates a fresh
directory on the device, optionally named by
`WARAQA_REMOTE_DIR`, and removes it on exit. Failure to remove it fails
the check. Before running, the script verifies the complete set of lines
and signatures, the inputs and the valid-frame reference shapes. It sends
`image.<stem>.raw` and `width.<stem>.raw` to the runner with the suffix
`.<stem>.raw`. Each line must have finite
scores and match the CTC IDs of either the same file on Linux CPU or the
original. The JSON in `check/phone_<variant>_<backend>.json` names the
model file by SHA-256 and reports the smaller edit count and the maximum
valid-frame score error against ONNX.
See `check/phone-logs/<variant>_<backend>/run.txt` for the runner log.

For a local transport test, build with `build.sh linux` and the Linux LiteRT
libraries, point the two runner variables at those files and set
`WARAQA_TEST_OUT=out/waraqa` to an existing checked conversion. Run
`uv run --frozen --with pytest python -m pytest tests/test_waraqa_route.py -k test_phone`.
The tests substitute a local file transport. Linux CPU checks do not establish
Android execution or GPU delegation.

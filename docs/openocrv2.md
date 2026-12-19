# OpenOCRv2 detector and CTC recognizer

From the repository root, with uv and Python 3.12, run the following commands.

```sh
uv run --frozen python scripts/convert.py Yesianrohn/OpenOCRv2 \
  --revision e315659c76f611c02b1062e11cc95d4d71aab605 --out out/ocr
uv run --frozen python scripts/verify_lock.py out/ocr/OpenOCRv2.lock.json
uv run --project openocr_work --frozen python openocr_work/ocr.py out/ocr ocr_pages/notice.png
uv run --project openocr_work --frozen python openocr_work/ocr.py out/ocr ocr_pages/table.png --profile full --json
```

Supply another public repo and commit for a finetune. The automatic probe runs
after the other rootless model routes, only for repositories without a top-level
`config.json` or `adapter_config.json`. The file list must include
`config.json` and `model.safetensors` in both `det/` and `rec_ctc/`. The model types
are `openocrv2_det` and `openocrv2_rec` with variant `ctc`. The latter config supplies
the character table, including the blank at index zero. The decoder width must agree
with the table. The autoregressive recognizer in `rec_ar/` is outside this route.

Use `--check` to inspect the small configs and the two modeling blob IDs. Conversion
also verifies every downloaded file against the pinned tree and checks every tensor
name and shape before export. Only the two reviewed modules execute, in a separate
Python process with isolated imports. The worker sets `HF_HUB_OFFLINE=1` and
installs a Python audit hook that blocks socket connect, address lookup, sendto
and bind events. These controls provide no operating-system network isolation.
Native code can bypass the hook and uv can download packages before startup.
The process verifies the Git blob IDs again on the bytes it executes. A
changed module needs review first. The writer reads safetensors directly. It folds
evaluation BatchNorm and validates its training counters. It uses the LiteRT schema
and built-in operators throughout.

## Files and calls

* `det.tflite` has three signatures sharing float32 weight buffers. In height by
  width order they are `scene` 640 × 640, `document` 960 × 704 and `full` 1600 × 1600.
  The input is a top-left letterboxed, normalized RGB image in NHWC order.
  Deformable convolution gathers four neighbors per sample and interpolates with a
  zero border. The output holds dense and sparse logits, sparse coefficients and
  the checkpoint's dense regression channels. As in the original, decoding uses
  both scores and just the sparse coefficients. The host applies `basis.npy`,
  suppresses overlapping boxes, sorts by top-left corner and rectifies the crops.
* `rec.tflite` has a `ctc` signature with float32 probabilities. The writer tries
  half-precision weight storage with float32 computation first. It records a
  half-precision overflow, nonfinite output, failed page comparison or a
  missed accuracy limit before
  retrying with float32 weights. Structural errors stop the build. `ocr.py` packs
  crops into a 64 × 640 strip, separates adjacent crops by 12 pixels,
  masks spatial padding and supplies active positions, inverse indices, local
  rotary coordinates, line IDs and pooling weights. Cross-line attention gets
  an additive mask of −10,000. Greedy CTC collapse uses `characters.json`.
* The reference measures the maximum squared input to each RMS normalization.
  For a peak above 16,000 at a downsampling convolution the writer divides both
  kernel and bias by a power of two d and the epsilon by d². Dividing the
  numerator and denominator by the same positive d preserves the output.
  The check compares all probabilities from the scaled and unscaled float32
  graphs on the three fixed strips for exact equality.
* `ocr.json` records sources, shapes, thresholds, precision, divisors and the default
  signature. The reader prints lines in order. With `--json` it prints one object
  per image including polygons, crop boxes and both scores.

## CPU comparison

Every page in [pages.json](../ocr_pages/pages.json) is letterboxed onto every canvas.
The original runs the published detector, decode, cropper and recognizer on CPU.
Only the rectangular canvas needs a different letterbox. The LiteRT Interpreter
uses the same host as the reader. For each signature the checks require all of

* at least 95% of the larger total box count matched one to one at quad IoU ≥ 0.90
* at most 1% Unicode character edits on crops from the original boxes
* identical ordered line lists, including empty lines, on at least 90% of pages.

The comparisons above always use every page. For accuracy against page text and
the choice of default, the pinned model card's `language` metadata selects pages
by language code or name. A missing list or `multilingual` includes every page.
A list with no matching pages stops conversion. The revision above has no language
list. See `decisions.coverage` in the report and `recipe.coverage` in the lock for
the list, selected filenames and character count.

Join the units and the predicted lines with one space on each side of the comparison.
Sum Levenshtein edits over pages and divide by the total number of reference
characters. The original at full size must stay at or below 30% error.
The default is the smallest canvas whose pooled error is at most one percentage
point above that original. See `convert_report.json` under `decisions.original_full`
and `decisions.signatures` for per-page results. Lock verification repeats the
comparison with the recorded thread count because it determines the default and
generates the check files. Once the pair is identified, a new conversion retires
the kit, check files and phone results owned by an earlier OpenOCRv2 lock.
Use `--check` to inspect a pair without retiring these files.

On 2026-12-19, the command above on Linux x86_64 CPU with LiteRT
2.5.0 and 4 threads selected `scene` with half-precision recognizer weights.
The full-size original made 26 edits in 2,835 characters (0.92% CER). Each LiteRT
row compares boxes, crops and lines to the original at that row's canvas.

| Detector | Matched boxes | Same-crop edits / characters | Exact pages | Edits / characters against pages.json | CER |
|---|---:|---:|---:|---:|---:|
| scene | 105/105 | 0/2747 | 17/17 | 24/2835 | 0.85% |
| document | 105/105 | 0/2747 | 17/17 | 34/2835 | 1.20% |
| full | 106/106 | 0/2748 | 17/17 | 26/2835 | 0.92% |

The table accounts for all edits at the two smaller sizes. All three canvases
read the same set of table cells as the annotation, but sorting by the top-left
corner changes the order within rows. Full resolution also has two edits on
the Arabic page. These differences remain in the reported error rates.

## Device replay

Build the existing runner with the matching LiteRT source and shared libraries.
The GPU check also needs the OpenCL accelerator library. Use a fresh temporary
device directory if setting `OPENOCR_REMOTE_DIR`.

```sh
irodori_tts_work/phone/build.sh android "$LITERT_SOURCE" "$LIBS" out/phone
export OPENOCR_RUNNER="$PWD/out/phone/dit" OPENOCR_RUNNER_LIBS="$LIBS"
bash openocr_work/phone_check.sh "$SERIAL" out/ocr gpu mixed
```

Use `cpu` for CPU replay. The variant must match the report's `recipe`. Use
`mixed` for half-precision recognizer weights or `float32` for the retry.
Before transfer the script checks the example metadata against the lock and
verifies SHA-256 for both graphs, the character table, basis, settings, inputs
and references. Keep the lock and report with the kit.

Each of `scene` and `document` uses `paragraph.png` if the original finds a box
there, otherwise the first page with a box. The three `ctc` calls use the first
strips from original crops with at least one nonempty decoded line, in canvas
and page order. The report records expected counts in `decisions.examples`.
All five calls must produce finite outputs and match the positive box or line
counts. Each detector call must meet the box rule above and every decoded strip
line must match. Cosine and maximum absolute error are diagnostics.

The command above writes `check/phone_mixed_gpu.json` and
`check/phone-logs/mixed_gpu/run.txt`. A failed remote cleanup fails the check.
A Linux replay with a fake transport exercises the runner and scoring without
measuring a phone.

```sh
irodori_tts_work/phone/build.sh linux "$LITERT_SOURCE" "$LIBS" out/linux
OPENOCR_RUNNER="$PWD/out/linux/dit" OPENOCR_RUNNER_LIBS="$LIBS" OPENOCR_TEST_OUT="$PWD/out/ocr" \
  uv run --frozen --with pytest python -m pytest tests/test_openocrv2_route.py
```

The host functions in `helpers.py` are adapted from the Apache-2.0
[OpenOCRv2 modules](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/e315659c76f611c02b1062e11cc95d4d71aab605).
Converted weights retain their source license.

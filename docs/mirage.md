# Mirage document OCR

From the repository root with Python 3.12 and uv, convert and check the model, then read a page.

```sh
uv sync --frozen
uv run --frozen python scripts/convert.py Cactus-Compute/mirage --task document --out out/mirage
uv run --frozen python out/mirage/run.py out/mirage docling_v2_work/fixtures/list.png --ocr-only
uv run --frozen python scripts/convert.py Cactus-Compute/mirage --recipe int8 --out out/mirage-int8
uv run --frozen python scripts/verify_lock.py out/mirage-int8/mirage.lock.json
```

The model ID selects the document route automatically. The default is float32. The smaller
recipe stores some weights as signed int8 and computes in float32. Both use four static
LiteRT graphs and a host loop. LiteRT-LM's text decoder interface lacks Mirage's four
residual lanes, dilated lookup history and separate CTC reader.

The runner prints one JSON record per image. Each item in `lines` has a `string` and
`box` in left, top, right, bottom order, measured in thousandths of the source width
and height. Proposals are in descending detector confidence order. A page can contain
duplicates, missing lines or imperfect spelling. Omit `--ocr-only` to also generate an
English scene description with region references. The scene decoder does not transcribe
the page. Its raw token IDs and EOS status are separate from the greedy CTC strings.
The standalone runner needs NumPy, Pillow and ai-edge-litert.

## Sources and reproduction

The [pinned model card](https://huggingface.co/Cactus-Compute/mirage/blob/3d03cee88c0acbe4e71b94b567ab14e6e55f40c9/README.md)
declares Apache-2.0. This revision has no separate license file. The
[linked Cactus license](https://github.com/cactus-compute/cactus/blob/f16bf49d96925a636cfc296c6512a4cc7f08836f/LICENSE)
is byte-identical to the Apache-2.0 license copied from this repository. The
[Cactus Python binding](https://github.com/cactus-compute/cactus/blob/f16bf49d96925a636cfc296c6512a4cc7f08836f/cactus/agent/mirage.py)
calls a native engine. There is no official PyTorch forward pass in those sources.
The baseline uses the independent Apache-2.0
[Oasis PyTorch implementation](https://huggingface.co/phanerozoic/oasis/blob/3d7967510c10fcdbca48a6ab325287ce3307d9fb/reference.py)
with the original Mirage tensors, including the original reader. It follows the
reference's raw detection and read path, using all proposals up to the model limits.
These comparisons measure conversion fidelity to that implementation. They do not
establish accuracy against document ground truth or parity with the Cactus binary.

`--check` verifies just the card and config. A full conversion fetches all 216,370,504
bytes of `mirage.safetensors` and the 110,563-byte alphabet and tokenizer tail of
`mirage.cact` (entries 804 and 805). No compact weights or checkpoint Python are
loaded. The CLI checks all four SHA-256 digests, records the files and range in
`mirage.lock.json`, and writes `convert_report.json` and `comparison.json`. To repeat
offline or regenerate the baseline, prepare the same snapshot and optionally fetch
the two reference modules. Only the explicit reference command imports those modules
after checking their digests.

```sh
export MIRAGE_SNAPSHOT="$PWD/out/mirage-source"
mkdir -p "$MIRAGE_SNAPSHOT" out/oasis
uv run --frozen python - <<'PY'
import os
from pathlib import Path
from scripts.mirage_route import HASHES, fetch
for name in HASHES:
    fetch(Path(os.environ["MIRAGE_SNAPSHOT"]), name)
PY
for file in reference.py oasis.py; do
    curl -fsSL "https://huggingface.co/phanerozoic/oasis/resolve/3d7967510c10fcdbca48a6ab325287ce3307d9fb/$file" -o "out/oasis/$file"
done
uv run --frozen python -m mirage_work.reference_cpu "$MIRAGE_SNAPSHOT" out/oasis out/torch.json
uv run --frozen python scripts/convert.py Cactus-Compute/mirage --out out/mirage
```

## Graph boundaries

* `vision.tflite` takes one top-left aligned, bilinearly resized RGB page (NHWC
  512 × 512, pixels divided by 127.5 and shifted by −1, zero canvas padding) and
  five valid masks at strides 2 to 32. The convolutional stem uses symmetric padding.
  Sixteen spatial blocks mix depthwise convolutions, Walsh-domain gated projections
  and global response normalization. Twelve attention blocks use 2D rotary positions
  and four registers. The level sum and feature pyramid produce cell and dense features
  plus ten detection channels. The host takes 3 × 3 peaks with thresholds 0.5 for
  objects and 0.35 for text, clips to the valid canvas and suppresses overlaps above
  IoU 0.5 within each class. Limits are 64 objects and 32 text boxes.
* `reader.tflite` takes one RGB crop window of 48 × 320 and emits 80 × 307 logits.
  The host crops the original pixels from rounded boxes, follows the reference's
  224-pixel stepping and overlap trimming, then collapses repeated labels and
  CTC blank 0 across the stitched sequence. The alphabet has 306 characters.
* `cross.tflite` projects 256 image cells and 96 fixed slots into eight pairs of
  cross-attention keys and values. The host provides a normalized pooling matrix
  and the dense feature and Fourier box coordinates for each region. Empty slots
  are masked out and their reference IDs are forbidden.
* `decode.tflite` takes one token at a time with a 512-position bucket including
  BOS and the English token. The host caches keys, values and the previous two
  raw Q/K/V projections per layer. At layers 3 and 7 it hashes bigrams and trigrams
  into `engrams.npy` and supplies three previous value projections at dilation 3.
  The graph applies the taps, grouped attention, gated cross-attention, Kronecker
  MLP and four-lane mixing. Twenty Sinkhorn iterations use alternating row and
  column normalization. Greedy sampling stops at EOS or after 511 predictions.
  Larger buckets, segmentation, forms and speculative heads are outside this route.

## CPU comparison

The eight source images are four [Docling fixtures](../docling_v2_work/fixtures/)
and four [MiniCPM fixtures](../mirage_work/fixtures/) rendered with
[make_fixtures.py](../minicpmocr_work/make_fixtures.py) and the bundled DejaVu
fonts (Matplotlib 3.11.2, Pillow 13.0.0). The latter are the A4 page, damaged
paragraph, receipt and white-padded title. The [reference records](../mirage_work/reference.json)
include image hashes, strings, boxes and token IDs. Each recipe must reproduce the
ordered string list and scene token IDs, reach EOS and attain mean box IoU ≥ 0.99
on every page. CER uses [Unlimited-OCR's Levenshtein implementation](../unlimitedocr2_work/lev_fast.py)
on newline-joined strings with case, spaces and punctuation intact, divided by the
reference character count. Geometry is matched independently by largest remaining
IoU, one to one. Unmatched boxes contribute zero.

Linux x86-64, Intel Xeon Platinum 8488C, four threads, 2026-12-15. Each timing
is elapsed milliseconds for one CPU pass with models loaded. Within each pair the
first number is OCR and the second includes the additional scene generation.
PyTorch 2.13.0 and LiteRT 2.2.0 with XNNPACK use the same page order. The exact,
CER and IoU columns apply to **each** LiteRT recipe against PyTorch.

| Page | Boxes | Scene tokens | Exact OCR | CER | IoU | PyTorch ms | Float32 ms | Mixed int8 ms |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| formula | 1 | 81 | yes | 0 | 1.000 | 635 / 1401 | 116 / 410 | 69 / 362 |
| list | 4 | 93 | yes | 0 | 1.000 | 1004 / 1883 | 77 / 390 | 81 / 411 |
| page_en | 8 | 135 | yes | 0 | 1.000 | 2641 / 3910 | 139 / 596 | 154 / 635 |
| para_en_photo | 16 | 140 | yes | 0 | 1.000 | 2684 / 4005 | 126 / 631 | 122 / 644 |
| paragraph | 4 | 93 | yes | 0 | 1.000 | 1140 / 2010 | 82 / 471 | 88 / 421 |
| receipt | 25 | 343 | yes | 0 | 1.000 | 2203 / 5685 | 128 / 1579 | 116 / 1339 |
| table | 9 | 142 | yes | 0 | 1.000 | 993 / 2330 | 97 / 659 | 83 / 570 |
| title_en_p448 | 1 | 80 | yes | 0 | 1.000 | 697 / 1445 | 82 / 403 | 71 / 351 |

All 68 strings and boxes and all 1,107 generated IDs matched, with EOS on every
page. The locked artifacts total 216,091,269 bytes for float32 and 155,225,209
bytes for mixed int8, excluding lock and run reports. Vision and cross graphs
are 39,998,984 and 16,875,836 bytes, respectively. Decode is 75,736,320 bytes.
Reader shrinks from 7,877,252 to 2,454,520 bytes and lookup tables from
75,497,600 to 20,054,272 bytes including scales.

Quantizing the vision projections changed proposals and yielded no exact pages
in the initial trial. On the damaged paragraph it returned 9 of 16 expected
regions with mean IoU 0.470. Quantizing the whole reader lost a space in the
receipt date. The selected int8 recipe keeps the final CTC projection in float32
and quantizes only the reader's pointwise and feed-forward matrices per output
channel, plus groups of 64 in the two lookup tables. It retains float32 vision,
cross and decoder graphs. Quantizing cross and decoder projections changed five
of eight scene sequences, even with matching OCR.

## Linux GPU probe

```sh
uv run --frozen python -m mirage_work.gpu_probe out/mirage --output out/probe.json
uv run --frozen python -m mirage_work.gpu_probe out/mirage --default-precision
```

On Linux on 2026-12-15 the only Vulkan adapter was Mesa llvmpipe (LLVM 20.1.2,
CPU software rendering). LiteRT 2.2.0 WebGPU refused multidimensional `GATHER`
indices and a `LOGISTIC` with constant input. Flattened constant indices still
failed shader generation on the batch axis. The exporter now uses 32-channel
blocks with sliced and concatenated neighbors for the 65-tap bands, two fixed
permutation matrices for the MLP and precomputed gate sigmoids. The decoder
also hit an unsupported `BATCH_MATMUL` case. The Kronecker factors now use
transposes and fully connected layers, and the lane outer product uses broadcast
multiplication. These rewrites preserved all CPU outputs in the comparison.

All four float32 graphs then reported full delegation. The probe replays the
first real invocation of each graph on the list fixture and exits nonzero for
partial delegation, non-finite values or a maximum absolute error of 0.01 or
more. Default precision produced non-finite vision values. With enforced float32
only the reader passed (maximum absolute logit difference 0.000014). Detection
and decoder logit errors exceeded 60 and 100 respectively. Use CPU. There is no
hardware GPU speed or accuracy claim.

## Android arm64 CPU

Build with NDK r29. The build script verifies the LiteRT 2.3.0 SDK and Android
library hashes. The prepared page holds four little-endian dimensions, the
normalized canvas and the source RGB bytes. The executable runs detection,
nonmaximum suppression, resampling of the original crops, CTC and the optional
decoder. Run from the directory containing the converted files and `libLiteRt.so`.

```sh
NDK=/path/to/android-ndk-r29 bash mirage_work/build_android.sh out/android
uv run --frozen python mirage_work/prepare.py docling_v2_work/fixtures/list.png out/list.page
# In the staged graph directory on the device
LD_LIBRARY_PATH=. ./mirage list.page --ocr-only
LD_LIBRARY_PATH=. ./mirage list.page
```

The JSON contains OCR lines, optional scene IDs and EOS, peak memory and cold
timings including model setup. The Linux x86-64 build of the same C++ code
matched the eight reference pages with the mixed recipe. The Android build
has not been run on a phone.

# Pleias-OCR on LiteRT CPU

Run from the checkout with uv and Python 3.12. Use a fresh output directory.

```sh
uv run --frozen python scripts/convert.py PleIAs/Pleias-OCR --revision 1b64b7684b082493708657aab7dd6fb39103ef70 --out out/pleias
uv run --frozen python scripts/verify_lock.py out/pleias/Pleias-OCR.lock.json
```

The model ID selects the document route before config lookup. This revision has no
`config.json`. Only the explicit revision above and float32 are supported. The route
downloads the [pinned source](https://huggingface.co/PleIAs/Pleias-OCR/tree/1b64b7684b082493708657aab7dd6fb39103ef70)
anonymously. To use a local snapshot, set `PLEIAS_OCR_SNAPSHOT` to the directory
containing `torch/`, `pleias_ocr/` and `samples/`. In both cases the converter
stages only files listed in `pleias_ocr_work/source.json`, verifies their SHA-256
digests, then runs the author's model definitions and package. This executes
checkpoint code. Use `--check` for a card and manifest preflight only.

The model card states MIT. The unchanged package is included with the output from
the download and retains the Apache-2.0 LICENSE and NOTICE for
`pleias_ocr/omr_runtime`, including [KobiMusic's copisteria](https://github.com/kobimusic/copisteria).
No package files are vendored in this repository. Music recognition belongs to a
different checkpoint.

## Read a page

The folder contains `engine.py`, `shapes.py`, 14 LiteRT files, vocabulary and
configuration tables, the layout embedding table, the host package and the model
card. Keep them together. This command uses an isolated runtime without PyTorch.

```sh
uv run --no-project --python 3.12 --with ai-edge-litert==2.2.0 --with numpy==2.5.4 --with pillow==13.0.0 --with opencv-python-headless==5.1.0.95 --with onnxruntime==1.24.4 python out/pleias/engine.py page.jpg
```

The runner prints Markdown. For structured results, import `engine` from the
output folder and call `engine.load("out/pleias", threads=4).predict_file("page.jpg")`.
The returned dictionary contains `markdown` and `json`. The unchanged host imports
`onnxruntime` at startup. All network calls use LiteRT, with no ONNX sessions,
ONNX weights or PyTorch fallback. The export and check subprocesses add the
same OpenCV and ONNX Runtime pins to the frozen converter environment via uv.

## Graph boundaries

The exporter loads all 12 safetensors checkpoints through the CPU torch engine.
Routing and Math1D each use two graphs. The host still performs rotation, detection
postprocessing, crop selection, routing decisions, greedy CTC, formula token
selection, layout decoding, reading order and table formatting. It averages
rows from `rel2_gemb.npy`, extracted from the torch layout embedding weights.

The eight pages determine the supported signature sizes. Image inputs are NCHW
float32. Strip sizes below give batch × height × width with one channel.

| Graph | Fixed signatures or capacity |
|---|---|
| orient2_page | 512×512 |
| det | 1024×768, 768×1024, 1472×2016, 1664×1280 (height × width) |
| orient2_line | 30×32×384 |
| route_v2_enc | 32×32×512 |
| route_v2_page, rel2 | 256 lines, plus the router's page token |
| rec_base | 8×64×768, 2×64×2688 |
| rec_cjk | 4×64×768, 1×64×2048 |
| rec_rtl | 4×64×768, 2×64×2304 |
| rec_world, rec_hw_latin | 2×64×2688 |
| linenet | 1600×1120 (height × width) |
| math_enc | 4×96×2048 |
| math_dec | 8 rows, 256 memory positions, 319 previous tokens and one new token |

LiteRT-Torch 0.9.4 failed on symbolic widths in `arange` and symbolic line counts
in `mul` and `view`. The adapter splits batches, pads and trims. The exporter
inserts plain torch masks before spatial convolutions and attention softmax so
extra columns cannot affect the original boundary or receive attention. The
formula step appends one new cache entry after the padded history. The host
retains only the live entries. Adaptive detector canvases and LineNet inputs
must match a listed size. New pages can exceed these limits. Unsupported shapes
raise an error with the network name.

## Check and lock

The check runs the LiteRT page pipeline before importing torch, then runs the
author's CPU torch engine on the same eight JPEGs. Both use the default Markdown
output without running furniture. Each page must have **CER ≤ 0.01** and **equal
line counts**. CER is Levenshtein distance on raw Unicode code points divided
by the reference character count (minimum denominator one). Lines are counted
with `splitlines()`, including blank lines. There is no normalization or averaging
across pages.

For each torch call the check also runs the LiteRT adapter with exactly those
input arrays. It records maximum absolute difference and minimum cosine across
calls for every output and network. Each cosine uses one flattened output.
Equal zero vectors score one. These are diagnostics without a numerical
threshold. Shape mismatches, non-finite results and missing graph coverage fail.
Three branches are normally idle. The check probes world-script and handwriting
recognition with two actual first-page recognition crops and runs the LineNet
preprocessor on page one. These supplemental calls are labeled separately and
do not change the page results.

See `check/comparison.json` for the scores, timings and calls, and `check/*.md`
for both texts. Only a passing check gives `converted_pass` in `convert_report.json`.
A failed page check returns 1. A conversion error stops the route. The lock records
source digests, exporter scripts, host dependencies, toolchain and artifact sizes
and hashes. Replay rebuilds in a fresh directory with `--no-gate` (status `built`)
and compares all runtime artifacts. Timings and comparison files are excluded
from byte comparison.

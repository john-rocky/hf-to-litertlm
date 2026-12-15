# NVIDIA Nemotron Parse 2.0 on a phone CPU

**Go for CPU testing at 1024 × 1280.** The default float32 export took 2.20 GB peak process RSS end to end on Linux. Use int8 when disk space matters. It stored 0.92 GB of graphs and used 2.72 GB peak RSS. Neither number measures Android. The runner processes one page at a time and releases each graph before loading the next.

## Convert and read one page

From a clone, run

```sh
uv sync --frozen
model=nvidia/NVIDIA-Nemotron-Parse-2.0
rev=4e021c03edc92e715d5d788921a927d0cbb4b4d1
uv run --frozen python scripts/convert.py "$model" --revision "$rev" --task document --out out/parse
uv run --frozen python nemoparse_work/run.py out/parse docling_v2_work/fixtures/table.png
uv run --frozen python scripts/verify_lock.py out/parse/NVIDIA-Nemotron-Parse-2.0.lock.json
```

The exact model ID selects this route automatically. Use `--recipe int8 --out out/parse-int8` for per-output-channel int8 linear weights with float32 compute. Use separate output directories. `--check` verifies just config.json and LICENSE. `--no-gate` omits the four-page comparison. Set `NEMOPARSE_SNAPSHOT` to a local copy for offline conversion. The converter verifies every file it reads against pinned SHA256 values. It loads safetensors directly and never executes checkpoint Python.

The output directory contains eleven .tflite files, the original tokenizer and configs, license and origin notices, a lock and a conversion report. A checked build also writes comparison.json. Use the supplied runner for these graphs. The LiteRT-LM text CLI cannot drive the mBART cross cache. To run separately, install ai-edge-litert, NumPy, Pillow and tokenizers. The runner prints JSON with all token IDs, the decoded layout stream, ordered blocks with labels and pixel boxes, joined text, EOS status and timings. Check the exit code. Missing blocks or a context limit without EOS return 1. The raw layout remains available for inspection.

## Graph contract

* Use the Docling v2 fixtures at their original size. Reduce oversized RGB images with bilinear filtering and center on a white canvas without upscaling. Apply the checkpoint mean and standard deviation. Input is float32 [1, 3, 1280, 1024]. The smaller canvas overrides the processor’s 1664 × 2048 default. Invert both padding and resize for every XYXY box. Output text retains Markdown and LaTeX.
* As in the Granite Docling route, keep encoder and adapter separate. Eight sequential shards each contain four ViT-H blocks. The first creates 5120 patches and prepends eight special tokens. Positional embeddings are interpolated to an 80 × 80 square and cropped to 80 × 64. Two heads at a time attend to all 5128 tokens. One float32 score tensor thus occupies 210 MB instead of 1.68 GB. The adapter combines groups of four horizontal patches and appends a projection of the first three summary tokens, giving [1, 1281, 1024].
* Run cross.tflite once. It emits 20 float32 tensors [16, 1281, 64] in layer order, K then V (104.94 MB total). Keep them unchanged through generation. Feed the six NVIDIA prompt tokens then one greedy token per decode.tflite call. A 1.1 repetition penalty applies once per seen ID. The decoder uses tied embeddings and no learned position table. Each of ten layers consumes self K, self V, cross K, cross V. The mask exposes the populated prefix and the last slot for the current token. Copy each of 20 new self KV rows from the outputs into the next prefix position. Self history uses 83.80 MB. Reset both caches for a new page.
* This first route allows 1024 decoder input positions including the prompt, up to 1019 generated tokens. NVIDIA allows up to 9000 new tokens. Long or dense pages can truncate. The four examples finished after 31–66 new tokens.

## Evidence and limits

Linux x86-64, Intel Xeon Platinum 8488C, four threads per run, 2026-12-15. The author baseline used the pinned model's CPU Transformers pipeline (5.6.1, timm 1.0.22, torch 2.10.0+cpu, C-RADIO code 0d8f4c18c877166eda07ddae1386bcad256b7a6a). The CPU script requests float32 but both submodels load in bfloat16. The saved reference uses this behavior. An additional run set both nested dtypes to float32 before loading. For both, use the image processor's final_size (1280, 1024), rebuild its transforms, use the model card’s no-text-in-picture prompt and generation config, and pass target_w=1024 and target_h=1280 to the author's box inversion.

The standalone LiteRT vision comparison used ai-edge-litert 2.4.1 with XNNPACK after the neck, flattening all 1281 × 1024 values against that explicit float32 PyTorch run. Max error is absolute. Peak RSS includes loading, invocation and output retrieval across all four pages, measured in a fresh process per precision. All GB and MB here are decimal.

| Vision | Graph GB | Peak GB | Lowest cosine | Largest max error |
|---|---:|---:|---:|---:|
| Float32 | 2.587 | 1.238 | 0.99999968 | 0.09871 |
| Int8 weights | 0.673 | 1.358 | 0.974086 | 7.36287 |

End to end on the repo's ai-edge-litert 2.2.0 CPU interpreter. CER counts Unicode edits on joined block text including spaces and line breaks. Reading order compares class sequence and ordered lines ignoring whitespace within each line. Pair boxes in generation order with equal classes, scoring missing or extra boxes as zero. The conversion check requires EOS, matching order, CER ≤ 5% and IoU ≥ 0.90 on every page. These are regression checks on four small synthetic pages. Each reference has one block, so ordering between multiple blocks remains untested.

| Docling page | Float32 CER | Float32 IoU | Int8 CER | Int8 IoU | Order, both |
|---|---:|---:|---:|---:|---|
| Formula | 0% | 1 | 3.33% | 1 | One line |
| List | 0% | 1 | 0% | 0.9382 | Match |
| Paragraph | 0% | 1 | 0% | 1 | Match |
| Table | 0% | 0.9881 | 0% | 1 | Match |

Float32 matched every token of the explicit float32 reference. Relative to the author CPU run, the table bottom moved 1.92 px. Int8 lost a space in the formula and moved the list bottom by 8.96 px. Weight dequantization and packing can increase resident memory even when files shrink.

For a 3.5 GB app budget, adding 0.5 GB for app and platform overhead to measured peaks gives planning estimates of 2.70 GB float32 and 3.22 GB int8. For a GPU with 7 GB free, a sequential working-set estimate allows three copies of the largest float32 graph (0.884 GB), 0.38 GB for doubled caches and 1 GB for driver and scratch, about 4.03 GB. Vision separately allows three copies of 0.345 GB, two 0.210 GB attention buffers, 0.5 GB other activations and 1 GB scratch, about 2.96 GB. These assumptions require the same serial schedule and memory reuse. Delegate partitioning, parallel head evaluation, allocation limits or compilation can change the result. No GPU support or speed is claimed.

## Android arm64 CPU smoke test

On a Linux host with NDK r29 set `NDK` to its absolute directory and run

```sh
bash nemoparse_work/build_android.sh out/parse-bin
uv run --frozen python nemoparse_work/page.py prepare docling_v2_work/fixtures/table.png out/table.f32
```

The build verifies the LiteRT 2.3.0 SDK and AAR downloads and extracts the runtime notices. For a local device test, place `parse`, `libLiteRt.so`, the eleven graphs and `table.f32` together in an executable directory. Run `LD_LIBRARY_PATH=. ./parse table.f32 >table.json` there. Bring the result back to the host and run

```sh
uv run --frozen python nemoparse_work/page.py decode out/parse docling_v2_work/fixtures/table.png table.json
```

The device does all model computation and reports elapsed seconds, peak KiB and IDs. The host supplies pixels and decodes the IDs with the unchanged tokenizer. Keep the [NVIDIA license](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0/blob/4e021c03edc92e715d5d788921a927d0cbb4b4d1/LICENSE), attribution, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) tokenizer notice and applicable runtime notices with redistributed files.

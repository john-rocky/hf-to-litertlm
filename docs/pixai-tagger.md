# PixAI image tagger

PixAI Tagger v1.0 predicts tags for a single image. This command exports two LiteRT graphs, float32 and dynamic int8, and checks both against the pinned PixAI pipeline on four drawings. Both graphs have been tested on a Pixel 11 Pro.

```sh
uv run python scripts/convert.py pixai-labs/pixai-tagger-v1.0 --revision 9fe10addf9326e292da8a85a98ea74cd91b41771
```

Use the GPU at its default precision, or the CPU. The Pixel 11 Pro results below use LiteRT 2.3.2 CompiledModel with the same two files and four drawings.

| Backend | Float32 | Int8 | Time per image |
|---|---|---|---|
| CPU, 4 threads | 4/4 passed | 4/4 passed | About 25 s float32, 10 s int8 |
| GPU, OpenCL default precision | 4/4 passed | 3/4 passed (one overall Jaccard of 0.87) | About 4.4 s float32, 5.4 s int8, including the output read |
| GPU, fp32 precision | Wrong tags on all four | Wrong tags on all four | — |
| GPU, fp16 precision with fp32 accumulation | Output read failed | Output read failed | — |

With fp16 precision and fp32 accumulation, `clEnqueueMapBuffer` returned `-14`.

To repeat the phone check after a checked conversion, run `pixai_work/phone_check.sh SERIAL out/pixai-tagger-v1.0 [cpu|gpu] [f32|int8]` (default `gpu f32`). It needs `adb`, and a LiteRT CompiledModel runner for Android set in `PIXAI_RUNNER` with its libraries in `PIXAI_RUNNER_LIBS`; the script header gives the runner's arguments. It writes `check/phone_<variant>_<backend>.json` and exits 0 only when all four drawings pass.

On the phone, passed means at least 18 of the source's top 20 tags and an overall tag Jaccard of at least 0.9. On the GPU at default precision the sigmoid scores differ from the source by up to 0.17, more than the CPU check allows (0.0001 float32, 0.05 int8). Times are the median of three runs.

The route exports `tagger-f32.tflite` and `tagger-int8.tflite` to `out/pixai-tagger-v1.0/`, along with the source vocabulary in `config.json`. Both files use the same input and output. The int8 file stores the convolution filters as per-channel int8 weights and uses float32 activations.

The converter accepts the pinned Hub model or a local copy with matching configuration and pipeline hashes. A local build also verifies the preprocessor and checkpoint before running the pinned code. [Pinned model and source](https://huggingface.co/pixai-labs/pixai-tagger-v1.0/tree/9fe10addf9326e292da8a85a98ea74cd91b41771)

## Input

Supply one RGB image as NHWC float32 `[1, 1008, 1008, 3]`, with values in `[0, 1]`.

1. Composite transparency over white and convert to RGB. Scale the channels to float32 in `[0, 1]`.
2. Multiply the width and height by `min(1008 / width, 1008 / height)` and truncate each result to an integer. Resize the tensor with bilinear interpolation and antialiasing as in the pinned torchvision processor.
3. Center the resized image in a black 1008×1008 frame. Split the padding evenly, placing an odd extra pixel on the right or bottom.

The graph applies `2*x - 1` internally. [Source processor](https://huggingface.co/pixai-labs/pixai-tagger-v1.0/blob/9fe10addf9326e292da8a85a98ea74cd91b41771/tagger_pipeline.py)

## Output

The output is float32 logits of shape `[1, 30877]`. Apply sigmoid independently to every logit. In vocabulary order (`config.json` field `tags`), select a tag when its probability is strictly `>` its category threshold. Each of the four rating logits uses this same comparison. [Source configuration](https://huggingface.co/pixai-labs/pixai-tagger-v1.0/blob/9fe10addf9326e292da8a85a98ea74cd91b41771/config.json)

| Category in output order | Logits | Threshold |
|---|---:|---:|
| General | 15,043 | 0.17 |
| Character | 8,308 | 0.27 |
| Copyright | 2,460 | 0.24 |
| Style | 4,917 | 0.15 |
| Meta | 145 | 0.17 |
| Rating | 4 | 0.41 |

## Checks and reproducibility

The source pipeline runs on the [PNG fixtures](../pixai_work/fixtures/) and writes its exact input tensors, sigmoid vectors and returned tags under the output folder's `check/` directory. The CPU check verifies each graph against the SHA-256 in the build lock and checks its filter type and finite float32 logits. Each image must retain at least 18 of the top 20 tags and reach overall Jaccard 0.9. Each non-empty source category must also reach 0.9, with an exact match for ratings. The four drawings cover character and copyright tags only when the source returns them. The maximum absolute sigmoid difference across all outputs must be at most 0.0001 for float32 and 0.05 for int8. The largest int8 difference on the four drawings was 0.0433 (sailboat).

The static GPU check inspects operator compatibility, tensor ranks and fixed shapes. The per-image scores and inspection results are in `check/compare.json`. To rebuild and compare both graphs and the vocabulary, use the lock verifier.

```sh
uv run python scripts/verify_lock.py out/pixai-tagger-v1.0/pixai-tagger-v1.0.lock.json
```

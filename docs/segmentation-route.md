# BEN3 foreground segmentation

A single LiteRT graph takes RGB `pixels` in NCHW order, float32 `[1,3,1024,1024]` in [0,1]. Signature `serving_default` returns foreground probability `masks` of the same shape and three raw ranking `logits` of shape `[1,3]`. Choose the mask at the highest logit. All three forms use the same float32 interface.

BEN3 requires the `segmentation` extra for OpenCV’s Lanczos4 resize (install the wheel with `pip install "hf-to-litertlm[segmentation]"`).

```sh
uv run --frozen --extra segmentation python scripts/convert.py PramaLLC/BEN3 \
  --revision 65375e59851e9ce58ca5033bfa44f4ff75aa00d5 \
  --task segmentation --recipe fp16 --out out/ben3-fp16
```

Choose `float32` (default), `fp16`, or `int8`. Use a separate output directory for each recipe. The route fetches and verifies the pinned configuration, Python source and safetensors by SHA-256. To reuse a local snapshot, set `BEN3_SNAPSHOT` to the directory containing those three files. The output includes one model, its comparison JSON, `BEN3.lock.json` and `convert_report.json`.

For GPUs that produce incorrect masks at `TRANSPOSE_CONV`, build the float32 subpixel variant in its own directory.

```sh
uv run --frozen --extra segmentation python scripts/convert.py PramaLLC/BEN3 \
  --revision 65375e59851e9ce58ca5033bfa44f4ff75aa00d5 \
  --task segmentation --recipe float32 --upsample subpixel --out out/ben3-subpixel
```

`ben3-subpixel.tflite` uses a stride-one `CONV_2D` followed by `DEPTH_TO_SPACE` for each of the three upsamplers. The convolution uses the checkpoint weights rearranged by output pixel offset, with the learned bias repeated for each offset. The default `--upsample transpose` keeps the original operators. On LiteRT 2.2.0 CPU (XNNPACK), the subpixel and default float32 graphs had identical ranking logits and selected-alpha IoU 1.0 on all eight photos. The largest absolute difference across the 24 ordered probability maps was 1.1921e-6.

The graph includes ImageNet normalization, DINOv3 ViT-B/16, DPT, the mask sigmoid and the ranking head. The author reads hidden-state entries 2, 5, 8 and 11, discards the class and four register tokens, and reconstructs four 64 × 64 grids. These entries use the hidden-state tuple’s numbering, which includes the embedding output. The unused final encoder block has no path to either output and drops out during export. The author’s Python class loads the complete checkpoint. LiteRT-Torch 0.9.4 traces the segmentation module at the fixed input size. Two equivalent substitutions remove operations flagged by the GPU check. The rotary module reads the author’s precomputed sine and cosine at the 64 × 64 grid. A spatial mean replaces adaptive 1 × 1 average pooling in the score head. Before export, every one of the 24 maps and 24 logits matched the untouched PyTorch class exactly (maximum absolute difference 0). The checked route writes the per-image maxima to an equivalence JSON file.

## Original eight-photo CPU comparison

The reference uses the pinned author's `BEN3` class in FP32 on CPU and saves all three maps, the ranking logits, and the original-size alpha. OpenCV Lanczos4 resizes EXIF-oriented RGB inputs. Postprocessing selects each runtime's own top hypothesis, bilinearly resizes it to the original dimensions with `align_corners=False`, clamps to [0,1], multiplies by 255 and rounds. The float32 limits are MAE ≤ 0.001 separately for each ordered map, top-index agreement on 8/8, original-size alpha MAE ≤ 1 level per photo, and foreground IoU ≥ 0.995 at alpha ≥ 128. Empty union scores 1. Measurements use LiteRT 2.2.0 CPU with XNNPACK. The smaller forms have descriptive measurements only. [Fixture sources and licences](../ben3_work/fixtures/SOURCES.md)

| Weights | MiB | Top matches | Worst single-map MAE | Worst alpha MAE | Lowest IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 413.81 | 8/8 | 3.64090e-7 | 0.00002956 | 1.000000 |
| FP16 | 208.51 | 8/8 | 0.00007416 | 0.003525 | 0.999536 |
| Dynamic INT8 | 113.09 | 7/8 | 0.038242 | 2.602228 | 0.803020 |

FP16 is the shipping choice on these measures. It saves 205.29 MiB, preserves every top index and keeps the worst alpha MAE below 0.004 levels. INT8 changes the selection on the motion-blurred clock. Its lowest IoU occurs on the rocket even though that image retains the same top index.

FP16 stores 127 weight buffers at half precision and keeps the rotary position tables in float32. The FP32 compiler folds the spatial mean’s factor of 1/262,144 into the first score matrix. Before rounding the weights to half, the FP16 writer restores the spatial mean and the original matrix. This preserves the precision of the learned score weights. Dynamic INT8 uses per-output-channel weights at all 68 fully connected and 36 convolution operators. The three transposed convolutions retain float weights. All three files use one subgraph.

### float32

| Photo | Map 0 MAE | Map 1 MAE | Map 2 MAE | Top, ref → LiteRT | Max logit error | Alpha MAE (levels) | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| astronaut | 2.00903e-08 | 2.02991e-08 | 1.99682e-08 | 2 → 2 | 3.33786e-06 | 3.8147e-06 | 1.000000000 |
| camera | 2.30683e-08 | 2.27361e-08 | 2.30221e-08 | 0 → 0 | 5.24521e-06 | 3.8147e-06 | 1.000000000 |
| chelsea | 1.02001e-07 | 2.38475e-07 | 1.23301e-07 | 2 → 2 | 1.32322e-05 | 2.95639e-05 | 1.000000000 |
| clock_motion | 4.57103e-08 | 4.1132e-08 | 4.44327e-08 | 0 → 0 | 1.48416e-05 | 8.33333e-06 | 1.000000000 |
| coffee | 1.92236e-08 | 1.94954e-08 | 1.93904e-08 | 2 → 2 | 5.36442e-06 | 0 | 1.000000000 |
| cola | 3.73113e-08 | 3.0641e-08 | 3.2998e-08 | 2 → 2 | 1.78814e-06 | 2.54079e-06 | 1.000000000 |
| glass | 3.26105e-08 | 3.07152e-08 | 3.1444e-08 | 1 → 1 | 9.53674e-06 | 2.9408e-06 | 1.000000000 |
| rocket | 4.86106e-08 | 3.6409e-07 | 9.36476e-08 | 0 → 0 | 9.11951e-06 | 1.09778e-05 | 1.000000000 |

### fp16

| Photo | Map 0 MAE | Map 1 MAE | Map 2 MAE | Top, ref → LiteRT | Max logit error | Alpha MAE (levels) | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| astronaut | 9.58919e-07 | 1.00972e-06 | 9.10287e-07 | 2 → 2 | 0.000242591 | 0.000232697 | 1.000000000 |
| camera | 3.34494e-06 | 3.27574e-06 | 3.17997e-06 | 0 → 0 | 0.00036633 | 0.000896454 | 1.000000000 |
| chelsea | 4.2419e-06 | 7.80226e-06 | 5.30751e-06 | 2 → 2 | 0.000189245 | 0.00137472 | 1.000000000 |
| clock_motion | 1.3823e-05 | 8.69748e-06 | 1.10929e-05 | 0 → 0 | 0.000259519 | 0.003525 | 1.000000000 |
| coffee | 1.18145e-06 | 1.18865e-06 | 1.27068e-06 | 2 → 2 | 0.000222206 | 0.0003625 | 1.000000000 |
| cola | 3.67897e-06 | 2.50451e-06 | 2.92918e-06 | 2 → 2 | 0.000198841 | 0.000745176 | 0.999996472 |
| glass | 5.57075e-06 | 3.27748e-06 | 4.15025e-06 | 1 → 1 | 0.000648975 | 0.000795782 | 0.999996517 |
| rocket | 1.12387e-05 | 7.41555e-05 | 1.57678e-05 | 0 → 0 | 0.00148018 | 0.00277371 | 0.999535618 |

### int8

| Photo | Map 0 MAE | Map 1 MAE | Map 2 MAE | Top, ref → LiteRT | Max logit error | Alpha MAE (levels) | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| astronaut | 0.000196433 | 0.000194717 | 0.000183963 | 2 → 2 | 0.0183628 | 0.0448494 | 0.999684230 |
| camera | 0.000679566 | 0.000619934 | 0.000621685 | 0 → 0 | 0.0258482 | 0.171329 | 0.998172202 |
| chelsea | 0.00562376 | 0.00952368 | 0.0062862 | 2 → 2 | 0.0230913 | 1.60245 | 0.991703813 |
| clock_motion | 0.00218871 | 0.00188453 | 0.00207187 | 0 → 1 | 0.0492522 | 1.78974 | 0.945169166 |
| coffee | 0.00027804 | 0.000283188 | 0.000280605 | 2 → 2 | 0.0484706 | 0.0680292 | 0.999368814 |
| cola | 0.000881975 | 0.000502966 | 0.000646623 | 2 → 2 | 0.0609903 | 0.16266 | 0.999538571 |
| glass | 0.000458462 | 0.000339614 | 0.000383417 | 1 → 1 | 0.0165385 | 0.0847484 | 0.999653122 |
| rocket | 0.0102544 | 0.038242 | 0.017416 | 0 → 0 | 0.243012 | 2.60223 | 0.803020109 |


## Android GPU coverage

The original float32 graph on a Galaxy S26 left 42 of 938 ops on CPU. The three transposed convolutions shared opcode version 4 because the mask upsampler fused a ReLU. LiteRT 2.4.2 ML Drift accepts biased version 3. The default export emits the ReLU separately, preserves the learned biases and retains the transposed convolutions. [LiteRT operator versioning](https://github.com/google-ai-edge/LiteRT/blob/v2.4.2/tflite/converter/tools/versioning/op_version.cc)

Each of the 11 used encoder blocks keeps its attention output and MLP down projection at `[1,4101,768]` through LayerScale. This preserves the token axis through ML Drift’s conversion of linear layers to 1×1 convolutions. In the mask head, one zero column extends the 1024² refinement filter from 3×3 to 3×4. Stride-one SAME padding still has one column on the left. This selects direct convolution and avoids a 288 MiB half-precision Winograd scratch buffer.

Request **FP32 GPU arithmetic for all three weight formats**. On astronaut, first-block attention scores exceed 133,000 before softmax. FP16 arithmetic produced nonfinite attention values and nearly constant final masks. The LiteRT Android option is `CompiledModel.GpuOptions(precision = CompiledModel.GpuOptions.Precision.FP32)`.

All three exports ran the eight photos fully delegated on an RTX 5080 Laptop GPU using Linux LiteRT 2.4.1 WebGPU through Mesa Dozen. The tagged 2.4.2 changes leave the ML Drift parsers and GPU kernels used here unchanged. Physical Android placement, memory and latency for the revised graphs require a device run. [LiteRT release comparison](https://github.com/google-ai-edge/LiteRT/compare/v2.4.1...v2.4.2)

| Weights | Desktop GPU top matches | Worst map MAE | Worst alpha MAE | Lowest IoU |
| --- | ---: | ---: | ---: | ---: |
| Float32 | 8/8 | 5.52e-7 | 0.000025 | 1.000000 |
| FP16 | 8/8 | 0.00007455 | 0.003517 | 0.999536 |
| Dynamic INT8 | 6/8 | 0.009349 | 1.553175 | 0.952612 |

On the same Linux XNNPACK CPU, the original and revised graphs returned byte-identical ordered masks and logits on all eight photos for each weight format. Both INT8 files selected the author’s top hypothesis on 5/8 on this machine. The original CPU measurements above record 7/8 on the earlier host.


## Source terms

BEN3’s card identifies the implementation and public hypothesis generator as MIT subject to third-party terms. Its checkpoint includes the DINOv3 encoder weights. Section 1(b)(i) of Meta’s licence requires distribution of the materials or derivatives under the DINOv3 agreement with a copy of the agreement. [BEN3 card, line 234](https://huggingface.co/PramaLLC/BEN3/blob/65375e59851e9ce58ca5033bfa44f4ff75aa00d5/README.md#L234) · [DINOv3 licence, line 28](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/blob/5931719e67bbdb9737e363e781fb0c67687896bc/LICENSE.md#L28)

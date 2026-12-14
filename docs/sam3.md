# SAM 3 image segmentation comparison

One image and one short phrase produce instance masks, xyxy boxes in original image coordinates and scores. The reference uses Transformers 5.14.1 Sam3Model and Sam3Processor on CPU. The processor uses its default instance score and mask thresholds.

Each of the eight pairs must have the same number of instances as the source. Each instance has one score, one xyxy box and one binary mask with the source dimensions. One-to-one assignment maximizes total mask IoU, using total box IoU to break ties.

| Precision | Minimum matched mask IoU | Maximum error per box corner coordinate | Maximum score error |
| --- | ---: | ---: | ---: |
| float32 | 0.98 | 1 px | 0.001 |
| int8 | 0.90 | 2 px | 0.05 |

Each graph in the int8 recipe must contain at least one int8 fully connected or convolution weight. The float32 recipe requires zero. Across the 18 pinned graphs per precision, no two tensor records refer to the same nonempty constant buffer.

The host compares every element of each raw head before score or mask filtering. The table gives the worst absolute error across eight pairs in the calibration run. For int8 and the two float32 mask heads, round the measured maximum up to one significant digit and double it. The other three float32 heads use 0.001, the minimum float32 limit. The comparison also records maximum relative error using a denominator floor of 1e-6.

| Raw head | Float32 measured | Float32 limit | Int8 measured | Int8 limit |
| --- | ---: | ---: | ---: | ---: |
| `pred_logits` | 0.000546455 | 0.001 | 1.653416 | 4 |
| `presence_logits` | 0.0000400543 | 0.001 | 0.281979 | 0.6 |
| `pred_boxes` | 0.000534534 | 0.001 | 0.919017 | 2 |
| `pred_masks` | 0.0487785 | 0.1 | 55.5963 | 120 |
| `semantic_seg` | 0.00180626 | 0.004 | 6.47540 | 14 |

The mask heads have larger absolute errors because their logits span a wider range, with maximum absolute source values of 109.589729 for `pred_masks` and 29.658970 for `semantic_seg` across the eight pairs. Both checked conversions passed the raw and instance comparisons on all eight pairs.

| Fixture | Credit | Present phrase | Absent phrase |
| --- | --- | --- | --- |
| [Chelsea](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/chelsea.png) | Stefan van der Walt, CC0 | cat | airplane |
| [Camera](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/camera.png) | Lav Varshney, CC0 | person | elephant |
| [Coffee](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/coffee.png) | Rachel Michetti, CC0 | coffee cup | bicycle |
| [Horse](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/horse.png) | Andreas Preuss, CC0 | horse | refrigerator |

[Fixture credits and licences](https://scikit-image.org/docs/stable/api/skimage.data.html)

## Host and graph interface

The host converts the image to RGB, resizes it to 1008 × 1008 with antialiased bilinear interpolation, and normalizes the uint8 channels by subtracting and dividing by 127.5. The checkpoint's CLIP tokenizer supplies start, end and right-padding tokens for the 32-token text input. Longer prompts are refused, counting the start and end tokens. The image encoder accepts 8-bit PNG input and refuses 16-bit PNGs. Four vision blocks or four text blocks per graph keep FlatBuffers small enough for a phone runner to open individually. The feature pyramid, DETR encoder, DETR decoder and mask head each have their own graph. Global attention uses chunks of query rows, each attending to every key.

The host multiplies sigmoid query confidence by sigmoid presence confidence when available and keeps scores strictly above 0.3. It scales xyxy box coordinates by the original width and height, bilinearly resizes mask probabilities to the original size for kept instances, then applies a strict 0.5 threshold. Empty masks retain the source processor's shape of 0 × 288 × 288.

After conversion, run a local image and save the three arrays in an NPZ file.

```sh
uv run python sam3_work/segment.py out/sam3 image.png 'coffee cup' instances.npz
```

The conversion copies the pinned SAM License and tokenizer beside the graphs. The model credit is Meta SAM 3. The image reference and detector head definitions follow Transformers 5.14.1. [Transformers SAM 3 implementation](https://github.com/huggingface/transformers/tree/v5.14.1/src/transformers/models/sam3)

## Pixel 11 Pro

On 2026-12-14 the phone ran every graph with the LiteRT 2.2 runtime shipped in the phone folder, using four CPU threads. The run log records **2 m 33 s** wall time for one pair across both precisions. The saved dumps contain one tensor file per invocation and provide no per-graph timing summaries. GPU execution remains unverified.

The host split the Pixel decoder and mask dumps in manifest output order, applied the standard postprocessing and compared the instances with Transformers.

| Precision | Pair | Source / Pixel instances | Min mask IoU | Max corner error (px) | Max score error | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| float32 | chelsea-cat | 1 / 1 | 1 | 0.00003052 | 0.0000001192 | pass |
| float32 | coffee-bicycle | 0 / 0 | — | — | — | pass |
| int8 | chelsea-cat | 1 / 1 | 0.995053 | 0.209395 | 0.00190157 | pass |
| int8 | coffee-bicycle | 0 / 0 | — | — | — | pass |

Each phone invocation consumed host-captured inputs. For chelsea-cat the saved `vision-04` input already differs from the preceding Pixel output by up to 0.00002289 at float32 and 0.09695 at int8. Reconstructing an end-to-end Pixel result requires running each dependent graph on the phone with the preceding phone outputs.

The int8 rows use the measured decoder with SHA-256 beginning `3e7d5fdeef01`. The rebuilt decoder (`093f47c2433e`) sets the dynamic input quantization option on each fully connected operator that reuses a weight. The new decoder passed the host comparison. Its Pixel result is pending a device run with those bytes.

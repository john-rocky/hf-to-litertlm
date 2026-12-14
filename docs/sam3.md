# SAM 3 image segmentation comparison

One image and one short phrase produce instance masks, xyxy boxes in original image coordinates and scores. The reference uses Transformers 5.14.1 Sam3Model and Sam3Processor on CPU. Both sides use the source defaults of score > 0.3 for keeping instances and probability > 0.5 for binarizing masks. The semantic comparison applies sigmoid, bilinear resizing to the original image size with `align_corners=False`, then the same strict probability threshold.

Every pair must have the source instance count. One-to-one matching maximizes total mask IoU, using total box IoU to break ties. For each matched instance and for the whole semantic map, the check counts pixels whose binary values differ and divides by the original image area. Two masks with an empty union have IoU 1. The semantic map is checked even when there are zero instances. Its IoU is recorded for context.

| Precision | Minimum IoU per matched instance | Maximum changed pixels per instance (% of image) | Maximum changed semantic pixels (% of image) | Maximum box corner error | Maximum score error |
| --- | ---: | ---: | ---: | ---: | ---: |
| float32 | 0.99 | 0.1% | 0.1% | 1 px | 0.001 |
| int8 | 0.95 | 1% | 1% | 2 px | 0.05 |

Float32 and int8 passed all eight image–phrase pairs on LiteRT 2.2.0 CPU on 2026-12-14. Keeping the final 1×1 semantic projection in float32 reduced the `camera-elephant` semantic difference from 2,997 to 2,523 of 262,144 pixels (0.962448%), within the 1% limit. The float32 instance and semantic masks matched every source pixel.

| Image and phrase | Instances (source / int8) | Instance IoU | Changed instance pixels (% of image) | Semantic IoU | Changed semantic pixels (% of image) |
| --- | ---: | ---: | ---: | ---: | ---: |
| chelsea-cat | 1 / 1 | 0.995053 | 493 (0.364375%) | 0.997423 | 269 (0.198817%) |
| chelsea-airplane | 0 / 0 | — | — | 0.999445 | 75 (0.055432%) |
| camera-person | 1 / 1 | 0.996143 | 308 (0.117493%) | 0.998090 | 156 (0.059509%) |
| camera-elephant | 0 / 0 | — | — | 0.974150 | 2,523 (0.962448%) |
| coffee-coffee-cup | 1 / 1 | 0.995875 | 158 (0.065833%) | 0.998899 | 56 (0.023333%) |
| coffee-bicycle | 0 / 0 | — | — | 0.995805 | 984 (0.410000%) |
| horse-horse | 1 / 1 | 0.998869 | 49 (0.037348%) | 0.999117 | 39 (0.029726%) |
| horse-refrigerator | 0 / 0 | — | — | 0.999355 | 84 (0.064024%) |

The raw comparison records maximum absolute and relative errors before instance filtering, with a denominator floor of 1e-6 for relative error. Float32 requires maximum absolute error ≤ 0.001 for `pred_logits`, `presence_logits` and `pred_boxes`. All other float32 raw outputs and all int8 raw outputs are diagnostics. Each int8 graph must contain at least one int8 fully connected or convolution weight. Float32 graphs require zero. Across the 18 pinned graphs per precision, no two tensor records refer to the same nonempty constant buffer.

| Raw head | Largest float32 absolute error | Largest int8 absolute error |
| --- | ---: | ---: |
| `pred_logits` | 0.000546455 | 1.653416 |
| `presence_logits` | 0.0000400543 | 0.281979 |
| `pred_boxes` | 0.000534534 | 0.919017 |
| `pred_masks` | 0.0487785 | 55.5963 |
| `semantic_seg` | 0.00180626 | 6.4918 |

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

The host decoded the Pixel decoder and mask dumps by manifest ordinal, applied the default thresholds and compared both masks with Transformers. All four captured comparisons met the mask limits.

| Precision | Pair | Source / Pixel instances | Instance IoU | Instance pixels changed (% of image) | Semantic IoU | Semantic pixels changed (% of image) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| float32 | chelsea-cat | 1 / 1 | 1 | 0 (0%) | 1 | 0 (0%) |
| float32 | coffee-bicycle | 0 / 0 | — | — | 1 | 0 (0%) |
| int8 | chelsea-cat | 1 / 1 | 0.995053 | 493 (0.364375%) | 0.996695 | 345 (0.254989%) |
| int8 | coffee-bicycle | 0 / 0 | — | — | 0.995919 | 957 (0.398750%) |

Each phone invocation consumed host-captured inputs. For chelsea-cat the saved `vision-04` input already differs from the preceding Pixel output by up to 0.00002289 at float32 and 0.09695 at int8. Reconstructing an end-to-end Pixel result requires running each dependent graph on the phone with the preceding phone outputs.

The saved Pixel run used earlier int8 decoder (`3e7d5fdeef01`) and mask (`1ed9b6ccd5ae`) graphs. The rebuilt host and phone sets use decoder `093f47c2433e` and mask `216706411db7`. The rebuilt decoder enables dynamic input quantization on each fully connected operator that reuses a weight. The rebuilt mask keeps the final semantic projection in float32.

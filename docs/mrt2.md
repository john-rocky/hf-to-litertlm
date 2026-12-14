# Magenta RealTime 2 on Linux CPU

Run this command from the converter checkout with Python 3.12. The default size is small. Choose `--size base` to fetch the base checkpoint. The output directories include the size. Each lock names the selected checkpoint and pins its SHA-256. Use `--check` for a download-free inspection or set `MRT2_SNAPSHOT` to the root of a local snapshot.

```sh
uv run python scripts/convert.py google/magenta-realtime-2 --task mrt2-codec --size small --revision 696c73aabc7e667da01503ed99fa93be70a3b97e
```

SpectroStream and MusicCoCa use the same nine resource files, audio framing, style preprocessing and fixture limits as RealTime 3. Both generator sizes produce twelve 1024-way decisions per 40 ms stereo frame. [Codec, style and fixtures](mrt3.md) · [Checkpoint release](https://huggingface.co/google/magenta-realtime-2/tree/696c73aabc7e667da01503ed99fa93be70a3b97e) · [Source implementation](https://github.com/magenta/magenta-realtime/tree/2adbefaa4d312f8f795deb201d239560e58370eb)

## Generator inputs and state

Supply an int32 conditioning tensor of shape `[1,1,144]`, followed by forced IDs of shape `[1,12]` and the arrays from the selected generator's initial state in numeric order. Use int32 for boolean masks. Feed each returned state into the next call.

| Conditioning positions | Values |
| --- | --- |
| 0–11 | Twelve style RVQ codes plus 7 |
| 12–139 | One value per MIDI pitch. Add 7 to the raw state (−1 masked, 0 off, 1 held, 2 onset, 3 on with optional onset). |
| 140 | Drum state plus 7 (−1 masked, 0 off, 1 hit) |
| 141–143 | Style, note and drum guidance IDs. Defaults 26, 16 and 8 select scales 3, 1 and 1. |

The conditioning encoder combines the style and MIDI embeddings, normalizes them and passes them through an identity body. The small temporal decoder has twelve 1024-wide layers with a 41-frame per-layer horizon and two 768-wide depth layers. Base has twenty 3072-wide temporal layers with a 25-frame horizon and six 1024-wide depth layers. Each depth decoder starts fresh within the frame. The temporal state carries previous IDs and attention caches. Both sizes use learned attention sink embeddings.

A forced ID of −1 selects the argmax. To prefill with audio, pass its first twelve SpectroStream indices plus their codebook offsets (`6 + 1024*q`) as forced output IDs. The graph returns unique IDs, float32 logits of shape `[1,1,12,1024]` and the next state.

## Checks

The same four recordings and five style prompts as RealTime 3 yield twenty independent runs. From SOS, both engines prefill one frame with the recording's first complete codec frame, then generate 50 free frames with masked notes and drums. The checker compares all 600 greedy IDs per pair, every frame's shared-prefix logits, and a 51st free frame from the returned state. Additional fixtures exercise middle C, a drum hit, each guidance scale and a forced first codebook followed by a free frame. The minimum per-pair agreement is 99.9%, which requires 600/600. Float32 allows maximum absolute error 0.001 on the first fixed input and 0.01 across the rollout and continuation. The float16-weight budget is 0.0625. [Comparison implementation](../mrt3_work/generator_check.py) · [Numerical limits](../mrt3_work/limits.py)

## Float16 generator weights

Add `--recipe float16` to either size. Both forms store selected large temporal projections in binary16, expanding them to float32 for inference. All arithmetic, streaming state, the conditioning encoder, decoder embedding, depth decoder and temporal tensors with fewer than 65,536 elements use float32.

Small rounds every large temporal projection, storing 182,452,224 of 229,732,614 parameters in binary16. Base rounds 1,459,617,792 of 2,406,701,830 parameters. The table lists the zero-based base layers stored in binary16 for each projection family.

| Base temporal projections | Layers stored in binary16 |
| --- | --- |
| Self-attention | 0–19 |
| Cross-attention | 0–19 |
| Feed-forward | 3, 8, 13, 18 |

The exporter verifies the SHA-256 of each retained parameter in trace layout. Both sizes and both precisions matched 12,000/12,000 free-running IDs and 240/240 continuation IDs over the twenty pairs on Linux x86-64. All seven MIDI, guidance and forced-output probes passed. The codec and style files are identical across generator forms. [Small retained parameters](../mrt2_work/mrt2_small-float16.json) · [Base retained parameters](../mrt2_work/mrt2_base-float16.json)

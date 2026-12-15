# Mistral Multimodal Embed 1B

Use [Clipstral](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff) to index photos and search them with multilingual text. The two graphs independently produce one unit-length 1,024-dimensional float32 vector per input. Rank pairs by descending dot product. The [checkpoint license](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/LICENSE) is Apache 2.0.

## Export and check

Run from the checkout on Linux. The existing segmentation extra provides OpenCV for the reference processor.

```bash
model=mistralai/Mistral-Multimodal-Embed-1B
rev=bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff
for precision in float32 int8; do
  uv run --frozen --extra segmentation python scripts/convert.py "$model" \
    --task multimodal-embed --revision "$rev" --recipe "$precision" \
    --out "out/mmembed/$precision" || exit 1
done
```

The model ID selects this task automatically. The default is float32. Only the pinned revision is supported. Use separate output directories for each precision. Allow space for the source, both standalone graphs, the bundle, temporary split graphs and the runtime cache. The float32 text graph alone exceeds 3 GB. Load it by filename on a 64-bit host.

* `--check` verifies the license and configuration hashes without fetching weights.
* `--no-gate` builds the artifacts without running the reference or downloading example media.
* Set `MMEMBED_SNAPSHOT` to the downloaded model directory and `MMEMBED_ASSETS` to the [example assets directory](https://github.com/mistralai/mistral-multimodal-embed/tree/efb6abb3c548c395a31062c6f64a798ea57381aa/assets) to run offline. Both directories must match the pinned hashes in [source.json](../mmembed_work/source.json) and [assets.json](../mmembed_work/assets.json). The converter downloads anonymously otherwise.
* To compare a rebuild with the recorded hashes, use `uv run --frozen --extra segmentation python scripts/verify_lock.py out/mmembed/int8/Mistral-Multimodal-Embed-1B.lock.json` in the same environment.

## Run the graphs

```python
from pathlib import Path
from ai_edge_litert.interpreter import Interpreter
from PIL import Image
from tokenizers import Tokenizer
from mmembed_work.host import image_input, text_input

root = Path("out/mmembed/int8")
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
def embed(kind, inputs):
    runtime = Interpreter(model_path=str(root / f"{kind}.tflite"), num_threads=4)
    return runtime.get_signature_runner()(**inputs)["embedding"][0]

query = embed("text", text_input(tok, "iconic windmill"))
with Image.open("photo.jpg") as photo:
    vector = embed("image", image_input(photo))
print(float(vector @ query))
```

| File | Signature and inputs | Processing |
|---|---|---|
| `text.tflite` | `embed_64`, int32 `input_ids[1,64]` | Use the original tokenizer with specials enabled. BOS 1, body, EOS 2, right pad 11. No instruction prefix. Reject inputs exceeding 64 tokens including specials. |
| `image.tflite` | `image`, float32 `pixel_values[1,448,448,3]` and `valid[1,16,16,1]` | Use [host.py](../mmembed_work/host.py) for the default aspect-preserving resize, normalization and top-left placement. Supply 1 for valid 28×28 cells and 0 elsewhere. |
| `text.litertlm` | LiteRT-LM 0.18.0 [EmbeddingEngine](../embedding_engine_work/README.md) | Pass the raw text with `insert_special_tokens=True` and `normalize=False`. The bundle includes the tokenizer and the split lookup and encoder graphs. Use the same length limit. |

The host converts RGB to float32 in [0,1] **before** OpenCV INTER_AREA resize. It scales the long edge to 448, rounds each dimension to the nearest integer, then rounds up to a multiple of 28. It subtracts RGB means (0.48145466, 0.4578275, 0.40821073) and divides by (0.26862954, 0.26130258, 0.27577711). Padding is zero after normalization.

The 14 causal text blocks use 1D RoPE. The first EOS state is pooled and normalized with RMSNorm before projection. The split lookup carries an EOS flag so the encoder can also find an interior EOS. The 24 bidirectional vision blocks use raster-order 2D RoPE and 14×14 patches. Padding is excluded from attention and the final channelwise maximum. A permutation after SPACE_TO_DEPTH restores the source's channel-first 2×2 patch merge. Both graphs include projection and L2 normalization. The int8 recipe uses per-row symmetric lookup weights and per-output-channel dynamic-range FULLY_CONNECTED with float32 inputs and outputs. The patch convolution and norms stay float32.

## What the check measures

The CPU reference uses the hash-checked Transformers code shipped with the model, including its unpadded image path. It reproduces the [card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/README.md) scores to four decimals on images 00 and 01 and video 02. Video is a reference-only check. The export covers text and still images.

The gate compares [16 texts](../mmembed_work/texts.txt) and images 00–07 in numeric order. It checks the host IDs and pixels against the processor, runs each standalone graph once to warm up and times one call per item with four threads. Timing excludes tokenization, resize and loading. The minimum cosine required is 0.9999 for float32 and 0.95 for int8. The text bundle must agree with the standalone graph at 0.9999 or better. Both retrieval directions must reproduce every reference top choice. This measures agreement on this fixture, independent of whether the query has a correct match in the gallery.

* `comparison.json` contains per-item cosine, minimum, mean, zero-based top choices, sizes and CPU timings. `card.json` contains the three reference score rows.
* `reference.npz`, `embeddings.npz` and `inputs.npz` hold source vectors, LiteRT vectors, score matrices and prepared inputs. `phone-texts.txt` and `phone-reference.npy` follow the text encoder phone-check format.
* To probe LiteRT WebGPU, run `python mmembed_work/webgpu.py out/mmembed/float32` and inspect the selected adapter and validation messages on stderr. The probe checks complete delegation and the first pair numerically. Mesa llvmpipe is a software adapter. Use `--image-wait 90` there to defer readback beyond the slow software dispatch.

WebGPU rejected ARG_MAX on int32. A descending position ramp times the EOS mask and REDUCE_MAX select the same first match. Each lookup uses identical IDs across column shards to fit the adapter's 128 MiB binding limit. Quantized shards share the full row scale. Explicit rank-four rotary products prevent a rank-three broadcast from silently applying the first position to every token on llvmpipe.

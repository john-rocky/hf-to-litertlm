"""Single-image SAM 3 inference on LiteRT CPU with host-side image and text processing."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.v2 import functional as tv
from tokenizers import Tokenizer


def preprocess(image, phrase, tokenizer):
    if image.format == "PNG":
        # Pillow exposes RGB16 as RGB. The PNG decoder retains its full channel mode until load().
        wide = image.mode.startswith("I;16") or any("16" in tile.args for tile in image.tile)
        if not image.tile and getattr(image, "filename", None):
            with open(image.filename, "rb") as stream:
                stream.seek(24)  # IHDR bit depth follows width and height.
                wide = stream.read(1) == b"\x10"
        if wide:
            raise ValueError("16-bit PNG input is unsupported by the exported image encoder")
    pixels = tv.pil_to_tensor(image.convert("RGB"))
    pixels = tv.resize(pixels, [1008, 1008], interpolation=tv.InterpolationMode.BILINEAR, antialias=True)
    pixels = (pixels.float() - 127.5) / 127.5
    tokenizer.no_truncation()
    tokenizer.enable_padding(length=32, pad_id=tokenizer.token_to_id("<|endoftext|>"), pad_token="<|endoftext|>")
    tokens = tokenizer.encode(phrase)
    if len(tokens.ids) != 32:
        raise ValueError("Prompt exceeds the 32-token limit of the exported text encoder (including start and end)")
    return dict(pixel_values=pixels[None].numpy(), input_ids=np.array([tokens.ids], np.int32),
                attention_mask=np.array([tokens.attention_mask], np.float32))


def postprocess(raw, size):
    height, width = size
    logits = torch.as_tensor(raw["pred_logits"])[0]
    scores = logits.sigmoid()
    if raw.get("presence_logits") is not None:
        scores = scores * torch.as_tensor(raw["presence_logits"])[0].sigmoid()
    keep = scores > 0.3
    boxes = torch.as_tensor(raw["pred_boxes"])[0, keep] * torch.tensor([width, height, width, height])
    masks = torch.as_tensor(raw["pred_masks"])[0, keep].sigmoid()
    if len(masks):
        masks = torch.nn.functional.interpolate(masks[None], size=(height, width), mode="bilinear",
                                                align_corners=False)[0]
    return dict(scores=scores[keep].numpy(), boxes=boxes.numpy(), masks=(masks > 0.5).long().numpy())


def postprocess_semantic(logits, size):
    """Return the thresholded semantic mask at the original image size."""
    probabilities = torch.as_tensor(logits).sigmoid()
    resized = torch.nn.functional.interpolate(probabilities, size=size, mode="bilinear", align_corners=False)
    return (resized[0, 0] > 0.5).numpy()


def stages():
    for start in range(0, 32, 4):
        yield f"vision-{start:02d}", ["pixel_values" if start == 0 else f"vision_{start}"], [f"vision_{start + 4}"]
    for start in range(0, 24, 4):
        yield f"text-{start:02d}", ["input_ids" if start == 0 else f"text_{start}", "attention_mask"], [f"text_{start + 4}"]
    yield "pyramid", ["vision_32"], ["fine", "middle", "coarse"]
    yield "encoder", ["coarse", "text_24", "attention_mask"], ["encoded", "position"]
    yield "decoder", ["encoded", "position", "text_24", "attention_mask"], [
        "queries", "pred_boxes", "pred_logits", "presence_logits", "decoder_reference_boxes"]
    yield "mask", ["fine", "middle", "encoded", "queries", "text_24", "attention_mask"], ["pred_masks", "semantic_seg"]


def run_stage(path, inputs, outputs, state, threads=4, capture=None):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    ins, outs = it.get_input_details(), it.get_output_details()
    by_name = {d["name"]: d for d in ins}
    if set(by_name) != set(inputs) or {d["name"] for d in outs} != set(outputs):
        raise ValueError(f"{path.name}: unexpected graph interface {list(by_name)}, {[d['name'] for d in outs]}")
    for name in inputs:
        it.set_tensor(by_name[name]["index"], state[name])
    it.invoke()
    for detail in outs:
        state[detail["name"]] = it.get_tensor(detail["index"])
    if capture:
        capture(path, ins, outs, state)


def run(folder, image, phrase, tokenizer, threads=4, capture=None):
    state = preprocess(image, phrase, tokenizer)
    for name, inputs, outputs in stages():
        run_stage(folder / f"{name}.tflite", inputs, outputs, state, threads, capture)
        # The input image and intermediate activations are single-use values.
        for key in inputs:
            if key.startswith(("vision_", "text_")) and key != "text_24":
                del state[key]
    return {k: state[k] for k in ("pred_masks", "pred_boxes", "pred_logits", "presence_logits",
                                   "semantic_seg", "decoder_reference_boxes")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "image", "phrase", "output"):
        parser.add_argument(key)
    args = parser.parse_args()
    folder = Path(args.folder)
    image = Image.open(args.image)
    raw = run(folder, image, args.phrase, Tokenizer.from_file(str(folder / "tokenizer.json")))
    np.savez(args.output, **postprocess(raw, image.size[::-1]))

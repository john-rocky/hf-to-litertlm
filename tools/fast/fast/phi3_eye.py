"""Phi-3 vision keeps every patch of the white-padded page, even on a one-tile sheet."""
from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np

from . import llava_eye, read_hf
from .docling_eye import QUESTION, both, fields, no_room, normalization, require, tile_forms, usable
from .errors import Unusable
from .given import opened
from .ocr_eye import _resize

KIND = "phi3_v"
PREFIX = "model.vision_embed_tokens."
WORD = "<|image_1|>"
PROCESSOR = "processing_phi3_v.Phi3VProcessor"


def grid_for(width, height, limit):
    """Fill the long side with as many whole tiles as the crop budget allows."""
    ratio = max(width, height)/min(width, height)
    scale = 1
    while (scale+1)*math.ceil((scale+1)/ratio) <= limit:
        scale += 1
    across = math.ceil(int(336*scale/ratio)/336)
    return (scale, across) if height > width else (across, scale)


def bilinear(source, target):
    scale = source/target
    distance = np.arange(source)+.5 - (np.arange(target)[:, None]+.5)*scale
    taps = np.maximum(0., 1-abs(distance)/max(1., scale))
    return taps / taps.sum(1, keepdims=True)


def prepare_picture(image, grid):
    """Save these RGB bytes as PNG before LiteRT-LM can stretch away the aspect ratio."""
    require(image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8 and all(image.shape), "RGB input bytes")
    height, width = image.shape[:2]
    portrait = height > width
    if portrait:
        image = image.swapaxes(0, 1)
    rows, cols = grid[::-1] if portrait else grid
    w = 336*cols
    h = int(w/(max(height, width)/min(height, width)))
    if not 336*(rows-1) < h <= 336*rows:
        raise Unusable("This page needs a different --picture-grid for the original resize and padding.")
    sheet = np.full((336*rows, w, 3), 255, "u1")
    top = (len(sheet)-h)//2
    sheet[top:top+h] = _resize(image, h, w, bilinear)
    return sheet.swapaxes(0, 1) if portrait else sheet


@dataclass(frozen=True)
class Vision(llava_eye.Vision):
    kind: str = KIND
    name: str = "Phi-3 vision"

    @property
    def views(self):
        return math.prod(self.grid)+1

    @property
    def slots(self):
        return self.views*self.cells + (self.grid[0]+1)*(self.side//2) + 1

    def short(self, name):
        if name.startswith(PREFIX):
            key = name[len(PREFIX):]
            if key.startswith("img_processor.vision_model."):
                return key.removeprefix("img_processor.")
            return key if key.startswith(("img_projection.", "sub_GN", "glb_GN")) else name

    def shapes(self, *, used=False):
        yield from self.tower_shapes(used)
        yield "sub_GN", (1, 1, 1, 4*self.hidden)
        yield "glb_GN", (1, 1, 4*self.hidden)
        yield from both("img_projection.0", self.text, 4*self.hidden)
        yield from both("img_projection.2", self.text, self.text)


def processor(folder):
    spec = dict(processor_class="Phi3VProcessor", auto_map={"AutoProcessor": PROCESSOR})
    processor = {}
    if (folder/"processor_config.json").is_file():
        processor = read_hf.read_json(folder, "processor_config.json")
        fields(processor, "processor_config", "image_processor", **spec)
    image = processor["image_processor"] if "image_processor" in processor else read_hf.read_json(folder, "preprocessor_config.json")
    require(isinstance(image, dict), "preprocessor_config")
    code = image.get("auto_map")
    require(isinstance(code, dict) and code.get("AutoImageProcessor") in (
        "processing_phi3_v.Phi3VImageProcessor", "image_processing_phi3_v.Phi3VImageProcessor"), "AutoImageProcessor")
    spec["auto_map"]["AutoImageProcessor"] = code["AutoImageProcessor"]
    if "image_processor" in processor:
        image.setdefault("processor_class", processor["processor_class"])
    fields(image, "preprocessor_config", "image_mean image_std num_crops do_convert_rgb",
           image_processor_type="Phi3VImageProcessor", num_img_tokens=144, **spec)
    # The processor always converts the page to RGB before tiling it.
    require(type(image.get("do_convert_rgb", True)) is bool, "do_convert_rgb")
    limit = image.get("num_crops", 1)
    require(type(limit) is int and 1 <= limit <= 16, "num_crops")
    return limit, *normalization(image)


def settings(folder, decoder, a, outer):
    # The authors construct the same CLIP tower as LLaVA, with no vision_config.
    d, inner, heads, depth, size, patch, eps = llava_eye.vision_settings(dict(model_type=KIND))
    fixed = read_hf.read_json(Path(__file__).parent, "phi3_v.json")
    fields(outer.get("embd_layer"), "embd_layer", "", **fixed["embd_layer"])
    image = outer.get("img_processor")
    require(isinstance(image, dict), "img_processor")
    fields({"type_feature": "patch", "layer_idx": -2, **image}, "img_processor", "",
           **fixed["img_processor"], type_feature="patch", layer_idx=-2)
    limit, mean, std = processor(folder)
    cells = (size//patch//2)**2
    c = Vision(d, inner, heads, depth-1, eps, size, patch, 2, (), decoder.hidden, 1., None, (1, 1),
               a.picture_bits, tile_forms(a, cells, "Phi-3 vision"), mean, std, False, depth=depth)
    grid = getattr(a, "picture_grid", None)
    if grid:
        require(all(type(n) is int and n > 0 for n in grid) and len(grid) == 2 and math.prod(grid) <= limit,
                "--picture-grid and num_crops")
    lengths = getattr(a, "prompt_lengths", None)
    for budget in range(limit, 0, -1):
        trial = replace(c, grid=grid or grid_for(1240, 1754, budget))
        if trial.slots + QUESTION <= usable(opened(decoder.cache), lengths):
            return trial
        if grid:
            break
    raise no_room(trial.slots, lengths)

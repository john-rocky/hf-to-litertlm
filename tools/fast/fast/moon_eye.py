"""One fixed MoonViT grid lets the file carry the exact interpolated position table."""
import math
from dataclasses import dataclass

import numpy as np

from . import textures
from .errors import Refused
from .ocr_eye import _resize, affine
from .qwen_eye import image_settings

PATCH = "vision_tower.patch_embed.proj"
TABLE = "vision_tower.patch_embed.pos_emb.weight"
ENCODER = "vision_tower.encoder."
PROJECT = "multi_modal_projector."
PAD = "<|media_pad|>"
DEFAULTS = dict(patch_size=14, init_pos_emb_height=64, init_pos_emb_width=64, hidden_size=1152, intermediate_size=4304,
                num_hidden_layers=27, num_attention_heads=16, merge_kernel_size=[2, 2], model_type="moonvit")
PROCESSOR = dict(AutoImageProcessor="image_processing_kimi_vl.KimiVLImageProcessor",
                 AutoProcessor="processing_kimi_vl.KimiVLProcessor")


@dataclass(frozen=True)
class Vision:
    hidden: int
    inner: int
    layers: int
    heads: int
    patch: int
    table: tuple
    text: int
    grid: tuple
    bits: int
    image_id: int
    forms: frozenset
    name = "MoonViT"
    divisor = 1
    epsilon = 1e-5
    mean = std = (.5, .5, .5)

    @property
    def head(self):
        return self.hidden // self.heads

    @property
    def cells(self):
        return math.prod(self.grid)

    slots = cells

    @property
    def image(self):
        return tuple(2*self.patch*n for n in self.grid)

    @staticmethod
    def short(name):
        return name if name.startswith(("vision_tower.", PROJECT)) else None

    def shapes(self):
        d, f = self.hidden, self.inner
        yield from affine(PATCH, d, 3, self.patch, self.patch)
        yield TABLE, (*self.table, d)
        for i in range(self.layers):
            layer = ENCODER + f"blocks.{i}."
            yield from affine(layer + "norm0", d)
            yield from affine(layer + "wqkv", 3*d, d)
            yield from affine(layer + "wo", d, d)
            yield from affine(layer + "norm1", d)
            yield from affine(layer + "mlp.fc0", f, d)
            yield from affine(layer + "mlp.fc1", d, f)
        yield from affine(ENCODER + "final_layernorm", d)
        yield from affine(PROJECT + "pre_norm", d)
        yield from affine(PROJECT + "linear_1", 4*d, 4*d)
        yield from affine(PROJECT + "linear_2", self.text, 4*d)


def require(ok, key):
    if not ok:
        raise Refused(f"Check {key} for the MoonViT picture encoder.")


def check_grid(grid):
    if len(grid) != 2 or any(type(n) is not int or not 0 < n < 256 for n in grid):
        raise Refused("Use fewer than 512 patches on each side for MoonViT.")
    if math.prod(grid) > textures.LIMIT:
        raise Refused("The MoonViT attention map is too large for the backend.")


def settings(folder, decoder, a, outer):
    v = outer.get("vision_config")
    require(isinstance(v, dict), "vision_config")
    if extra := v.keys() - DEFAULTS.keys() - {"torch_dtype", "dtype", "transformers_version"}:
        raise Refused(f"The MoonViT encoder does not support {min(extra)}.")
    v = DEFAULTS | v
    for key in DEFAULTS:
        if key in ("model_type", "merge_kernel_size"):
            require(v[key] == DEFAULTS[key], key)
        else:
            require(type(v[key]) is int and v[key] > 0, key)
    require(v["hidden_size"] % (4*v["num_attention_heads"]) == 0, "hidden_size and num_attention_heads")
    token = outer.get("media_placeholder_token_id", 163605)
    require(type(token) is int and 0 <= token < decoder.vocab, "media_placeholder_token_id")
    image = image_settings(folder)
    required = dict(image_mean=[.5]*3, image_std=[.5]*3, pad_input=True)
    fixed = dict(auto_map=PROCESSOR, image_processor_type="KimiVLImageProcessor", processor_class="KimiVLProcessor",
                 patch_size=14, in_token_limit=4096, num_pooled_tokens=1024, merge_kernel_size=[2, 2])
    if extra := image.keys() - required.keys() - fixed.keys():
        raise Refused(f"The MoonViT processor does not support {min(extra)}.")
    for key, value in (required | fixed).items():
        given = image.get(key, fixed.get(key))
        require(type(given) is type(value) and given == value, key)
    require(v["patch_size"] == image.get("patch_size", 14), "patch_size")
    require(not getattr(a, "picture_mode", None), "--picture-mode")
    if extra := a.picture_forms - {"picture_parts.few", "picture_parts.many", "picture_rotation.shared", "picture_norm.mean_first"}:
        raise Refused(f"Omit --form {min(extra)} for MoonViT.")
    grid = getattr(a, "picture_grid", None)
    if grid is None:
        grid = (math.isqrt(a.picture_cells[0]),)*2
    count = math.prod(grid)
    if not a.automatic_cells and tuple(a.picture_cells) != (count,):
        raise Refused("Give one square --picture-cells count or match it to --picture-grid rows times columns.")
    check_grid(grid)
    if getattr(a, "picture_default", None) not in (None, count):
        raise Refused(f"Use --picture-default {count} for this fixed grid.")
    return Vision(v["hidden_size"], v["intermediate_size"], v["num_hidden_layers"], v["num_attention_heads"],
                  v["patch_size"], (v["init_pos_emb_height"], v["init_pos_emb_width"]), decoder.hidden, grid,
                  a.picture_bits, token, a.picture_forms)


def prepare_picture(image, grid, patch=14):
    """Match the processor before sending a lossless RGB image to a file with this grid."""
    require(image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8, "RGB input bytes")
    h, w = image.shape[:2]
    patches = (w // patch) * (h // patch)
    if patches > 4096:
        scale = math.sqrt(4096 / patches)
        h, w = int(h*scale), int(w*scale)
    unit = 2*patch
    rows, cols = (-(-n // unit) for n in (h, w))
    check_grid((rows, cols))
    if (rows, cols) != grid:
        raise Refused(f"The processor needs {rows}x{cols} cells for this picture, which does not fit the file.")
    canvas = np.zeros((rows*unit, cols*unit, 3), "u1")
    canvas[:h, :w] = _resize(image, h, w)
    return canvas

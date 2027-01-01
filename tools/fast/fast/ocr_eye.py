"""Sizes and weights of the SAM and CLIP towers."""
from dataclasses import dataclass

import numpy as np

from . import read_hf
from .errors import Refused
from .ocr import EYES, fixed, require
from .pixtral import image_settings

SAM, CLIP, PROJECT, LINE, END = EYES
PATCH = SAM + "patch_embed.proj"
POSITIONS = CLIP + "embeddings.position_embedding.weight"
CLASS = CLIP + "embeddings.class_embedding"
# Total cells before the learned rows. A single fixed input shape per file.
GRIDS = {256: (0, 0), 656: (2, 2), 856: (3, 2), 1156: (3, 3)}


@dataclass(frozen=True)
class Vision:
    text: int
    cells: int
    bits: int
    forms: frozenset
    size: int
    hidden: int
    heads: int
    layers: int
    global_layers: tuple
    clip: int
    clip_heads: int
    clip_layers: int
    neck: int
    middle: int
    prepared: bool = False
    name = "SAM and CLIP"
    epsilon: float = 1e-6
    divisor: int = 1  # the shared graph parts ask for it; this tower stays in 32 bits
    window = 14

    @property
    def grid(self):
        return GRIDS[self.cells]

    @property
    def tile(self):
        return self.size * 5 // 8

    @property
    def image(self):
        h, w = self.grid
        if not h:
            return self.size, self.size
        return h*self.tile + (self.size if self.prepared else 0), w*self.tile

    @property
    def slots(self):
        n, m = self.size // 64, self.tile // 64
        h, w = self.grid
        return n*(n+1) + h*m*(w*m+1) + 1

    @staticmethod
    def short(name):
        return name if name.startswith(EYES) else None

    def shapes(self):
        d, v = self.hidden, self.clip
        n = self.size // 16
        yield PATCH + ".weight", (d, 3, 16, 16)
        yield PATCH + ".bias", (d,)
        yield SAM + "pos_embed", (1, n, n, d)
        for i in range(self.layers):
            p = SAM + f"blocks.{i}."
            side = n if i in self.global_layers else self.window
            for axis in "hw":
                yield p + "attn.rel_pos_" + axis, (2*side-1, d//self.heads)
            yield from block(p, d, "norm", "attn.qkv", "attn.proj", "mlp.lin")
        yield SAM + "neck.0.weight", (self.neck, d, 1, 1)
        yield from affine(SAM + "neck.1", self.neck)
        yield SAM + "neck.2.weight", (self.neck, self.neck, 3, 3)
        yield from affine(SAM + "neck.3", self.neck)
        yield SAM + "net_2.weight", (self.middle, self.neck, 3, 3)
        yield SAM + "net_3.weight", (v, self.middle, 3, 3)
        yield CLIP + "embeddings.patch_embedding.weight", (v, 3, 14, 14)
        yield CLASS, (v,)
        yield POSITIONS, ((n//4)**2 + 1, v)
        yield from affine(CLIP + "pre_layrnorm", v)
        for i in range(self.clip_layers):
            yield from block(CLIP + f"transformer.layers.{i}.", v, "layer_norm", "self_attn.qkv_proj", "self_attn.out_proj", "mlp.fc")
        yield from affine(PROJECT + "layers", self.text, 2*v)
        yield LINE, (self.text,)
        yield END, (self.text,)


def affine(name, rows, *columns):
    yield name + ".weight", (rows, *columns)
    yield name + ".bias", (rows,)


def block(p, d, norm, qkv, out, fc):
    for i in "12":
        yield from affine(p + norm + i, d)
    yield from affine(p + qkv, 3*d, d)
    yield from affine(p + out, d, d)
    yield from affine(p + fc + "1", 4*d, d)
    yield from affine(p + fc + "2", d, 4*d)


def settings(folder, decoder, sizes, bits, forms):
    outer = read_hf.read_json(folder, "config.json")
    if "picture_numbers.half" in forms:
        raise Refused("Omit --form picture_numbers.half for document models. Use --picture-bits 16 for 16-bit weights.")
    require(not any(x.startswith("picture_numbers.") for x in forms), "--form picture_numbers.*, which this encoder does not have")
    forms = frozenset(forms) - {"picture_feed_forward.joined", "picture_rotation.shared", "picture_patches.one_filter", "picture_mask.in_scores"}
    require(len(sizes) == 1 and sizes[0] in GRIDS, "--picture-cells (choose 256, 656, 856 or 1156)")
    try:
        v, p = outer["vision_config"], outer["projector_config"]
        sam, clip = (v["width"][key] for key in ("sam_vit_b", "clip-l-14-224"))
        middle, last = sam["downsample_channels"]
        c = Vision(decoder.hidden, sizes[0], bits, forms, v["image_size"], sam["width"], sam["heads"], sam["layers"],
                   tuple(sam["global_attn_indexes"]), clip["width"], clip["heads"], clip["layers"], middle//2, middle)
    except (ValueError, KeyError, TypeError):
        require(False, "vision_config and projector_config")
    require(all(type(i) is int and i > 0 for i in (c.hidden, c.heads, c.layers, c.clip, c.clip_heads, c.clip_layers, c.size, c.neck, middle)), "vision sizes")
    for section, keys in [(v, "image_size model_name model_type mlp_ratio width"),
                          (v["width"], "sam_vit_b clip-l-14-224"),
                          (sam, "heads width layers downsample_channels global_attn_indexes"),
                          (clip, "heads width layers patch_size image_size")]:
        for key in section.keys() - set(keys.split()):
            require(section[key] is None, "vision_config." + key)
    if c.text == 1280:
        fixed(v, image_size=1024)
        fixed(sam, heads=12, layers=12, width=768, global_attn_indexes=[2, 5, 8, 11], downsample_channels=[512, 1024])
        fixed(clip, heads=16, layers=24, width=1024)
    require(c.size % 64 == 0 and (not c.grid[0] or c.tile % 64 == 0), "image_size")
    require(c.hidden % c.heads == c.clip % c.clip_heads == 0 and c.clip == last, "head widths and downsample_channels")
    require(all(type(i) is int and 0 <= i < c.layers for i in c.global_layers), "global_attn_indexes")
    fixed(outer, tile_tag="2D", global_view_pos="head", candidate_resolutions=[[c.size, c.size]])
    fixed(v, model_type="vision", model_name="deeplip_b_l", mlp_ratio=3.7362)
    fixed(clip, patch_size=14, image_size=224)
    require(p == dict(model_type="mlp_projector", projector_type="linear", input_dim=2*c.clip, n_embed=c.text), "projector_config")
    for spec in image_settings(folder):
        fixed(spec, image_mean=[.5]*3, image_std=[.5]*3, normalize=True, image_token="<image>", patch_size=16,
              downsample_ratio=4, background_color=[127]*3, tile_size=c.tile, do_normalize=True, do_rescale=True,
              do_resize=True, do_convert_rgb=True)
    return c


def cubic(source, target):
    """Antialiased bicubic interpolation, with half-pixel centers and clipped support."""
    scale = source / target
    x = abs((np.arange(target)[:, None]+.5)*scale - (np.arange(source)+.5)) / max(1., scale)
    weights = np.where(x < 1, 1 + x*x*(1.5*x-2.5), np.where(x < 2, -.5*(x-1)*(x-2)**2, 0))
    return weights / weights.sum(1, keepdims=True)


def absolute(table, side):
    if len(table) == side:
        return table
    a = cubic(len(table), side)
    return np.einsum("ij,jkc,lk->ilc", a, table, a, optimize=True)


def relative(table, side):
    size = 2*side-1
    if len(table) == size:
        return table
    x = np.clip((np.arange(size)+.5)*len(table)/size-.5, 0, len(table)-1)
    i = x.astype(int)
    return table[i] + (x-i)[:, None]*(table[np.ceil(x).astype(int)]-table[i])


def fit(c):
    height, width = c.image
    scale = c.size / max(height, width)
    h, w = round(height*scale), round(width*scale)
    return h, w, round((c.size-h)/2), round((c.size-w)/2)


def _resize(image, h, w):
    byte = image.dtype == np.uint8

    def resize(x, length):
        if len(x) == length:
            return x
        taps = cubic(len(x), length)
        if byte:
            # The RGB resampler rounds signed coefficients to 22 fractional
            # bits and writes bytes between the horizontal and vertical passes.
            taps = np.rint(taps * (1 << 22)).astype("i4")
        y = np.empty((length, *x.shape[1:]), dtype="u1" if byte else "f8")
        for i, row in enumerate(taps):
            use = np.nonzero(row)[0]
            values = np.einsum("i,ijk->jk", row[use], x[use])
            y[i] = ((values + (1 << 21)) >> 22).clip(0, 255) if byte else values.clip(0, 1)
        return y

    return resize(resize(image.transpose(1, 0, 2), w).transpose(1, 0, 2), h)


def pad_page(image, size=1024):
    """Fit an RGB page on a grey square before the runtime scales it. Float inputs range from zero to one."""
    byte = image.dtype == np.uint8
    h, w = (max(1, round(n*size/max(image.shape[:2]))) for n in image.shape[:2])
    result = np.full((size, size, 3), 127 if byte else 127/255, dtype="u1" if byte else "f8")
    top, left = round((size-h)/2), round((size-w)/2)
    result[top:top+h, left:left+w] = _resize(image, h, w)
    return result


def prepare_page(image, cells=856, size=1024):
    """Return one RGB image for --picture-mode prepared. Save as a lossless PNG."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not all(image.shape):
        raise ValueError("Give a nonempty uint8 RGB image.")
    if cells not in GRIDS or cells == 256:
        raise ValueError("Choose 656, 856 or 1156 cells for a tiled page.")
    rows, cols = GRIDS[cells]
    tile = size * 5 // 8
    h, w = rows * tile, cols * tile
    result = np.full((h + size, w, 3), 127, dtype="u1")
    result[:h] = _resize(image, h, w)
    result[h:, :size] = pad_page(image, size)
    return result

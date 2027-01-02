"""Sizes and weights of the SAM and CLIP towers."""
import math
import warnings
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import read_hf
from .errors import Refused, Unusable
from .internvl_eye import grid_for, grids, shapes_for
from .ocr import EYES, QUERIES, QUERY_CLASS, fixed, require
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
    tiled = "--picture-cells 656, 856 or 1156"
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
        if not self.clip_layers:
            yield from affine(PROJECT + "layers", self.text, v)
            return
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


def settings(folder, decoder, sizes, bits, forms, grid=None):
    outer = read_hf.read_json(folder, "config.json")
    if "picture_numbers.half" in forms:
        raise Refused("Omit --form picture_numbers.half for document models. Use --picture-bits 16 for 16-bit weights.")
    require(not any(x.startswith("picture_numbers.") for x in forms), "--form picture_numbers.*, which this encoder does not have")
    forms = frozenset(forms) - {"picture_feed_forward.joined", "picture_rotation.shared", "picture_patches.one_filter", "picture_mask.in_scores"}
    if outer.get("model_type") == "got_ocr2":
        return got_vision(folder, outer, decoder, sizes, bits, forms)
    if outer.get("architectures") == [QUERY_CLASS]:
        return query_vision(folder, outer, decoder, *query_grid(sizes, grid), bits, forms)
    if getattr(decoder, "dash", False):
        require(tuple(sizes) == (256,), "--picture-cells 256 for Unlimited-OCR-2")
    require(len(sizes) == 1 and sizes[0] in GRIDS, "--picture-cells (choose 256, 656, 856 or 1156)")
    try:
        v, p = outer["vision_config"], outer["projector_config"]
        sam, clip = (v["width"][key] for key in ("sam_vit_b", "clip-l-14-224"))
        middle, last = sam["downsample_channels"]
        cls = DashVision if getattr(decoder, "dash", False) else Vision
        c = cls(decoder.hidden, sizes[0], bits, forms, v["image_size"], sam["width"], sam["heads"], sam["layers"],
                tuple(sam["global_attn_indexes"]), clip["width"], clip["heads"], clip["layers"], middle//2, middle)
    except (ValueError, KeyError, TypeError):
        require(False, "vision_config and projector_config")
    require(all(type(i) is int and i > 0 for i in (c.hidden, c.heads, c.layers, c.clip, c.clip_heads, c.clip_layers, c.size, c.neck, middle)), "vision sizes")
    for section, keys in [(v, "image_size model_name model_type mlp_ratio width dtype torch_dtype"),
                          (v["width"], "sam_vit_b clip-l-14-224"),
                          (sam, "heads width layers downsample_channels global_attn_indexes"),
                          (clip, "heads width layers patch_size image_size")]:
        for key in section.keys() - set(keys.split()):
            require(section[key] is None, "vision_config." + key)
    if c.text == 1280:
        fixed(v, image_size=1024)
        fixed(sam, heads=12, layers=12, width=768, global_attn_indexes=[2, 5, 8, 11], downsample_channels=[512, 1024])
        fixed(clip, heads=16, layers=24, width=1024)
    if isinstance(c, DashVision):
        require(c.size == 1024 and c.cells == 256 and c.slots == 273, "image_size 1024 and --picture-cells 256")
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


class DashVision(Vision):
    @staticmethod
    def page_positions(tensors):
        """CLIP takes its positions in row order. Check the saved index buffer."""
        name = CLIP + "embeddings.position_ids"
        if name in tensors:
            path, kind, shape, offset = tensors.pop(name)
            require(kind == "I64" and tuple(shape) == (1, 257), name)
            require(np.array_equal(np.fromfile(path, "<i8", 257, offset=offset), np.arange(257)), name)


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


def _resize(image, h, w, kernel=cubic):
    byte = image.dtype == np.uint8

    def resize(x, length):
        if len(x) == length:
            return x
        taps = kernel(len(x), length)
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


def prepare_page(image, cells=856, size=1024, stretch=False):
    """Return one RGB image as the original program lays out a page. Save it as a lossless PNG. 256 cells centre the page on a grey square.

    `cells` is the number given to --picture-cells. For DeepSeek-OCR-2 it can also be the (rows, columns) of --picture-grid.
    Tiles need --picture-mode prepared. They cover the page, which is stretched for them. Below them stands the page in its own
    shape on a grey square, and with one view nothing else. DeepSeek-OCR-2 has a grid for each shape of page (page_grid), and a
    page that belongs to another grid is refused, unless `stretch` is true.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not all(image.shape):
        raise ValueError("Give a nonempty uint8 RGB image.")
    named = isinstance(cells, int)
    grid = QUERY_GRIDS.get(cells) if named else tuple(cells)
    if named and cells in GRIDS:
        grid, tile = GRIDS[cells], size * 5 // 8
    elif grid in query_grids():
        check_grid(image, grid, size, stretch)
        tile = size * 3 // 4
    else:
        raise ValueError("Choose 656, 856 or 1156 cells for a tiled page. For DeepSeek-OCR-2 choose 832 or 1120 cells or the (rows, columns) "
                         f"of 2 to {MOST_TILES} tiles, or (1, 1) for one view.")
    try:
        from PIL import Image, ImageOps
    except ImportError:
        warnings.warn("Install Pillow for the exact pixels of the original program. Without it some differ a little.", stacklevel=2)
        page = None
        overview = pad_page(image, size)
    else:
        page = Image.fromarray(image)
        overview = np.array(ImageOps.pad(page, (size, size), color=(127, 127, 127)))
    if grid in ((0, 0), (1, 1)):
        return overview
    rows, cols = grid
    h, w = rows * tile, cols * tile
    result = np.full((h + size, max(w, size), 3), 127, dtype="u1")
    result[:h, :w] = page.resize((w, h)) if page is not None else _resize(image, h, w)
    result[h:, :size] = overview
    return result


def got_name(name):
    """Spell a shared SAM or projection weight as in the Transformers checkpoint."""
    if name.startswith(PROJECT):
        return name.replace(PROJECT+"layers", "multi_modal_projector.multimodal_projector")
    key = name.removeprefix(SAM)
    if key.startswith("net_"):
        return "multi_modal_projector." + key.replace("net_2", "conv_upsampler1").replace("net_3", "conv_upsampler2")
    for i, layer in enumerate(("conv1", "layer_norm1", "conv2", "layer_norm2")):
        key = key.replace(f"neck.{i}.", f"neck.{layer}.")
    key = key.replace("patch_embed.proj.", "patch_embed.projection.")
    return "vision_tower." + key.replace("blocks.", "layers.").replace(".norm", ".layer_norm")


class GotVision(Vision):
    """One view without CLIP, row separators or a final learned vector."""
    name = "GOT-OCR 2.0"
    grid = (0, 0)
    mean = (.48145466, .4578275, .40821073)
    std = (.26862954, .26130258, .27577711)

    @property
    def slots(self):
        return self.cells

    @cached_property
    def names(self):
        return {got_name(key): key for key, _ in self.shapes()}

    def short(self, name):
        key = name.removeprefix("model.")
        if key.startswith(("vision_tower.", "multi_modal_projector.")):
            return self.names.get(key, key)


def got_processor(folder, c):
    # The converter sets the resize target to the tower size. Patch limits
    # are inactive for the single-page processor.
    wanted = dict(processor_class="GotOcr2Processor", crop_to_patches=False, do_resize=True, do_convert_rgb=True,
                  do_normalize=True, do_rescale=True, do_pad=False, size=dict(height=c.size, width=c.size),
                  image_mean=list(c.mean), image_std=list(c.std), image_token="<imgpad>", num_image_tokens=c.cells)
    remarks = """image_processor image_processor_type min_patches max_patches use_thumbnail resample rescale_factor
                 do_center_crop transformers_version tokenizer_class return_tensors device disable_grouping""".split()
    for spec in image_settings(folder):
        fixed(spec, **wanted)
        require(spec.get("image_processor_type", "GotOcr2ImageProcessor") in
                ("GotOcr2ImageProcessor", "GotOcr2ImageProcessorFast", "GotOcr2ImageProcessorPil"), "image_processor_type")
        for key in spec.keys() - wanted.keys() - set(remarks):
            require(spec[key] is None, "image_processor." + key)


def got_vision(folder, outer, decoder, sizes, bits, forms):
    from .hf_config import SILENT

    v = outer.get("vision_config")
    require(v is None or isinstance(v, dict), "vision_config")
    # GotOcr2VisionConfig omits fields equal to these defaults on save.
    v = dict(hidden_size=768, output_channels=256, num_hidden_layers=12, num_attention_heads=12,
             image_size=1024, global_attn_indexes=[2, 5, 8, 11], mlp_dim=3072) | (v or {})
    if v.get("model_type") == "":
        del v["model_type"]  # as in the published checkpoint
    dimensions = "hidden_size output_channels num_hidden_layers num_attention_heads image_size mlp_dim".split()
    for key in dimensions:
        require(type(v[key]) is int and v[key] > 0, "vision_config." + key)
    size, d, heads = v["image_size"], v["hidden_size"], v["num_attention_heads"]
    require(size % 64 == 0 and d % heads == 0, "image_size and attention head width")
    if decoder.hidden == 1024:
        fixed(v, image_size=1024, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
              output_channels=256, global_attn_indexes=[2, 5, 8, 11])
    global_layers = v["global_attn_indexes"]
    require(isinstance(global_layers, list) and all(type(i) is int and 0 <= i < v["num_hidden_layers"] for i in global_layers),
            "global_attn_indexes")
    wanted = dict(model_type="got_ocr2_vision", num_channels=3, patch_size=16, hidden_act="gelu", layer_norm_eps=1e-6,
                  qkv_bias=True, use_abs_pos=True, use_rel_pos=True, window_size=14, mlp_dim=4*d)
    fixed(v, **wanted)
    for key in v.keys() - SILENT - wanted.keys() - set(dimensions) - {"global_attn_indexes"}:
        require(v[key] is None, "vision_config." + key)
    cells = (size//64)**2
    # image_seq_length is unused (576 in GotOcr2Config). The processor
    # expands the mark once per actual output cell, 256 for a 1024 page.
    length = outer.get("image_seq_length", 576)
    require(type(length) is int and length in (576, cells), "image_seq_length")
    if sizes and tuple(sizes) != (cells,):
        raise Refused(f"Use --picture-cells {cells} for one GOT-OCR page.")
    neck = v["output_channels"]
    c = GotVision(decoder.hidden, cells, bits, forms, size, d, heads, v["num_hidden_layers"],
                  tuple(global_layers), decoder.hidden, 0, 0, neck, 2*neck)
    got_processor(folder, c)
    return c


# DeepSeek-OCR-2: the cells of one view and as many learned queries go through a decoder of the Qwen2 kind, and the rows of the queries come out.
QUERY_GRIDS = {832: (2, 2), 1120: (3, 2)}  # what --picture-cells can name. --picture-grid names each of them
MOST_TILES = 6
QUERY_LAYERS = QUERIES + "model.model.layers."
QUERY_NORM = QUERIES + "model.model.norm.weight"
OVERVIEW, TILE = (QUERIES + name + ".weight" for name in ("query_1024", "query_768"))
# The original program builds this transformer from these numbers. config.json holds its width alone.
QUERY_SIZES = dict(query_layers=24, query_heads=14, key_heads=2, query_inner=4864)
QKV = ("q_proj", "k_proj", "v_proj")  # one matrix in the graph


@dataclass(frozen=True)
class QueryVision(Vision):
    """`clip` is the width of SAM's cells and of the second transformer here. There is no CLIP, and no mark ends a line of cells."""
    query_layers: int = 0
    query_heads: int = 0
    key_heads: int = 0
    query_inner: int = 0
    tiles: tuple = (0, 0)  # rows and columns
    name = "DeepSeek-OCR-2"
    tiled = "--picture-grid with 2 to 6 tiles or --picture-cells 832 or 1120"
    theta = 1e6

    @property
    def grid(self):
        return self.tiles

    @property
    def tile(self):
        return self.size * 3 // 4

    @property
    def image(self):
        """The overview can be wider than one column of tiles."""
        h, w = super().image
        return h, max(w, self.size) if self.prepared else w

    @property
    def head(self):
        return self.clip // self.query_heads

    @property
    def views(self):
        """The cells of every view in the order of the rows, the tiles before the overview."""
        h, w = self.grid
        return [(self.tile//64)**2]*(h*w) + [(self.size//64)**2]

    @property
    def slots(self):
        return sum(self.views) + 1

    @staticmethod
    def short(name):
        return name if name.startswith((*EYES, QUERIES)) else None

    def shapes(self):
        yield from super().shapes()
        d = self.clip
        for i in range(self.query_layers):
            p = QUERY_LAYERS + f"{i}."
            for norm in ("input_layernorm", "post_attention_layernorm"):
                yield p + norm + ".weight", (d,)
            for name, heads in zip(QKV, (self.query_heads, self.key_heads, self.key_heads)):
                yield from affine(p + "self_attn." + name, heads*self.head, d)
            yield p + "self_attn.o_proj.weight", (d, d)
            for name in ("gate", "up", "down"):
                yield p + f"mlp.{name}_proj.weight", (d, self.query_inner) if name == "down" else (self.query_inner, d)
        yield QUERY_NORM, (d,)
        yield TILE, ((self.tile//64)**2, d)
        yield OVERVIEW, ((self.size//64)**2, d)
        yield END, (self.text,)


def query_grids():
    """One view, and every grid that the original program can choose."""
    return [(1, 1), *grids(MOST_TILES, 2)]


def page_grid(width, height, size=1024):
    """The (rows, columns) of tiles into which the program of DeepSeek-OCR-2 cuts a picture, or (1, 1) where it reads the picture in one view."""
    tile = size * 3 // 4
    return (1, 1) if max(width, height) <= tile else grid_for(width, height, tile, MOST_TILES, 2)


def check_grid(image, grid, size, stretch):
    height, width = image.shape[:2]
    wanted = page_grid(width, height, size)
    if wanted == grid or stretch:
        return
    theirs, ours = ("{}x{}".format(*g) for g in (wanted, grid))
    said = f"The original program reads a page of {width} by {height} pixels with the grid {theirs}, and this file has {ours}."
    if grid != (1, 1):
        raise ValueError(f"{said} Write a file with --picture-grid {theirs}, or give stretch=True to stretch the page over {ours} tiles.")
    warnings.warn(said + " Here the whole page goes into one view.", stacklevel=3)


def query_grid(sizes, grid):
    """The number of cells and the grid that --picture-cells and --picture-grid name together."""
    if grid is None:
        require(len(sizes) == 1 and sizes[0] in (256, *QUERY_GRIDS), "--picture-cells (choose 256, 832 or 1120, or name a --picture-grid)")
        return sizes[0], QUERY_GRIDS.get(sizes[0], (0, 0))
    if grid not in query_grids():
        raise Unusable(f"Give --picture-grid 2 to {MOST_TILES} tiles for DeepSeek-OCR-2, or 1x1 for one view.")
    count = math.prod(grid)
    cells = 256 + 144*count if count > 1 else 256
    if tuple(sizes) not in ((), (cells,)):
        raise Unusable(f"Omit --picture-cells. --picture-grid {grid[0]}x{grid[1]} has {cells} cells.")
    return cells, grid if count > 1 else (0, 0)


def query_words(c):
    """What the user has to know about the shape of a page."""
    (rows, cols), (h, w) = c.grid, c.image
    border = "fits the page into a square with a grey border"
    if not rows:
        yield (f"pictures  one view. In its crop mode the original program takes one view only when no side has more than {c.tile} pixels. "
               "It cuts a larger one into tiles (--picture-grid) and reads the whole page after them.")
        yield (f"look at   Save ocr_eye.prepare_page(rgb, (1, 1), size={c.size}) as PNG before sending each page. It {border}, as the original "
               "program does. Without that the page is stretched to a square.")
        return
    yield (f"pictures  {rows}x{cols} tiles, then the whole page. For pages with a side longer than {c.tile} pixels, "
           f"the approximate range is {shapes_for(c.grid, c.tile, MOST_TILES, 2)}. "
           "Use ocr_eye.page_grid(width, height) to decide.")
    if c.prepared:
        yield (f"look at   Save ocr_eye.prepare_page(rgb, {c.grid}, size={c.size}) as PNG before sending each page. It stretches the page over the "
               f"tiles and, for the overview, {border}, as the original program does. It stops at a page that belongs to another grid.")
    else:
        yield (f"look at   This file stretches every page to {w} by {h} pixels and makes the overview from that. The original program makes it from "
               "the page itself, with a grey border and no stretching. Add --picture-mode prepared for that.")


def query_vision(folder, outer, decoder, cells, grid, bits, forms):
    """The original program takes the sizes of both towers from its code, so config.json has to name the same ones."""
    try:
        v, p = outer["vision_config"], outer["projector_config"]
        sam, second = (v["width"][key] for key in ("sam_vit_b", "qwen2-0-5b"))
        middle, last = sam["downsample_channels"]
        c = QueryVision(decoder.hidden, cells, bits, forms, v["image_size"], sam["width"], sam["heads"], sam["layers"],
                        tuple(sam["global_attn_indexes"]), second["dim"], 0, 0, middle//2, middle, tiles=grid, **QUERY_SIZES)
    except (ValueError, KeyError, TypeError):
        require(False, "vision_config and projector_config")
    require(all(type(i) is int and i > 0 for i in (c.size, c.hidden, c.heads, c.layers, c.clip, c.neck, middle, last)), "vision sizes")
    for section, keys in [(v, "image_size model_name model_type mlp_ratio width dtype torch_dtype"), (v["width"], "sam_vit_b qwen2-0-5b"),
                          (sam, "heads width layers downsample_channels global_attn_indexes"), (second, "dim")]:
        for key in section.keys() - set(keys.split()):
            require(section[key] is None, "vision_config." + key)
    if c.text == 1280:
        fixed(v, image_size=1024)
        # The last of these channels is not read. That convolution writes the width of the second transformer.
        fixed(sam, heads=12, layers=12, width=768, global_attn_indexes=[2, 5, 8, 11], downsample_channels=[512, 1024])
        fixed(second, dim=896)
    require(c.size % 256 == 0, "image_size")
    require(c.hidden % c.heads == c.clip % (2*c.query_heads) == c.query_heads % c.key_heads == 0, "the widths of the vision heads")
    require(all(type(i) is int and 0 <= i < c.layers for i in c.global_layers), "global_attn_indexes")
    fixed(outer, tile_tag="2D", global_view_pos="head", candidate_resolutions=[[c.size, c.size]])
    fixed(v, model_type="vision", model_name="deepencoderv2", mlp_ratio=3.7362)
    require(p == dict(model_type="mlp_projector", projector_type="linear", input_dim=c.clip, n_embed=c.text), "projector_config")
    query_processor(folder, c)
    return c


def query_processor(folder, c):
    wanted = dict(image_mean=[.5]*3, image_std=[.5]*3, normalize=True, image_token="<image>", patch_size=16, downsample_ratio=4,
                  candidate_resolutions=[[c.size, c.size]], tile_size=c.tile, background_color=[127]*3)
    # The original program writes its prompt itself and never asks for the layout that sft_format names.
    remarks = "add_special_token ignore_id mask_prompt pad_token processor_class sft_format rescale_factor resample do_center_crop".split()
    for spec in image_settings(folder):
        fixed(spec, **wanted)
        for key in spec.keys() - wanted.keys() - set(remarks):
            require(spec[key] is None, key + " in processor_config.json")

"""MiniCPM picture settings. One runtime cell holds all patches of one output token."""
import math
from dataclasses import dataclass, replace

from .errors import Refused
from .given import opened
from .pixtral import image_settings, positive
from .qwen_eye import WORD

KINDS = {"minicpmv4_7": "MiniCPM-V", "minicpm_ocr": "MiniCPM-OCR"}
EYE = "vision_tower."
WINDOW = EYE + "vit_merger."
LAST = "merger.mlp.0."
PATCH = EYE + "embeddings.patch_embedding"
TABLE = EYE + "embeddings.position_embedding.weight"
MARKS = ("<image>", "</image>", "<slice>", "</slice>", "Ċ")
KEYS = ("image_start_id", "image_end_id", "slice_start_id", "slice_end_id", "newline_id")


def require(ok, name):
    if not ok:
        raise Refused(f"Check {name} for the MiniCPM picture encoder.")


@dataclass(frozen=True)
class Vision:
    name: str
    hidden: int
    inner: int
    heads: int
    layers: int
    epsilon: float
    unit: int
    side: int
    text: int
    insert: int
    canvas: bool
    cells: int
    bits: int
    ids: tuple
    image_ids: bool
    grid: tuple = ()
    smaller: tuple = ()
    forms: frozenset = frozenset()
    divisor: int = 1  # the shared graph parts ask for it; this tower stays in 32 bits
    groups: int = 2
    words = (WORD,)
    deepstack = ()
    mean = std = (.5,) * 3

    @property
    def factor(self):
        return 4 if self.insert >= 0 else 2

    @property
    def patch(self):
        # The runtime divides each cell into two along each axis.
        return self.unit * self.factor // 2

    @property
    def pixels(self):
        return 3 * (2*self.patch)**2

    @property
    def head(self):
        return self.hidden // self.heads

    @property
    def width(self):
        return self.text + 4*self.canvas

    @property
    def views(self):
        if not self.grid:
            return []
        rows, cols = self.grid
        side = math.isqrt(self.cells // (rows*cols))
        h = int(2*self.patch*side / math.sqrt(cols/rows))
        w = int(h*cols/rows)
        small = tuple(max(1, round(n/(2*self.patch))) for n in (h, w))
        return [small] + [(side, side)] * (rows*cols)

    @property
    def tokens(self):
        if not self.grid:
            return self.cells + 2
        return sum(h*w+2 for h, w in self.views) + self.grid[0]-1

    @property
    def slots(self):
        return self.cells * self.groups

    def graphs(self):
        if not self.smaller:
            return [("serving_default", self)]
        return [(f"vision_{n}", replace(self, cells=n, smaller=())) for n in (*self.smaller, self.cells)]

    def short(self, name):
        key = name.removeprefix("model.")
        if self.insert < 0 and key.startswith(WINDOW):
            return None
        if key.startswith((EYE, "merger.")):
            return key

    def shapes(self):
        d, f = self.hidden, self.inner

        def both(name, *shape):
            yield name + ".weight", shape
            yield name + ".bias", shape[:1]

        def attention(name):
            yield from both(name + "layer_norm1", d)
            for part in ("q", "k", "v", "out"):
                yield from both(name + "self_attn." + part + "_proj", d, d)

        yield from both(PATCH, d, 3, self.unit, self.unit)
        yield TABLE, (self.side**2, d)
        for i in range(self.layers):
            name = EYE + f"encoder.layers.{i}."
            yield from attention(name)
            yield from both(name + "layer_norm2", d)
            yield from both(name + "mlp.fc1", f, d)
            yield from both(name + "mlp.fc2", d, f)
        if self.insert >= 0:
            yield from attention(WINDOW)
            yield from both(WINDOW + "pre_norm", 4*d)
            yield from both(WINDOW + "linear_1", 4*f, 4*d)
            yield from both(WINDOW + "linear_2", d, 4*f)
        yield from both(EYE + "post_layernorm", d)
        yield from both(LAST + "pre_norm", 4*d)
        yield from both(LAST + "linear_1", 4*d, 4*d)
        yield from both(LAST + "linear_2", self.text, 4*d)

    def token_ids(self, tokenizer):
        ids = tokenizer.ids
        require(ids.get(WORD) == self.ids[0], "image_token_id")
        marks = []
        for key, word, expected in zip(KEYS, MARKS, self.ids[1:]):
            actual = ids.get(word, ids.get("\n") if word == "Ċ" else None)
            if self.grid or len(marks) < 2:
                require(actual is not None and (expected is None or actual == expected), key)
                marks.append(actual)
        return (self.ids[0], *marks)


def mode_of(a, outer):
    default = "16x" if outer["model_type"] == "minicpmv4_7" else "4x"
    return getattr(a, "picture_mode", None) or outer.get("downsample_mode", default)


def budgets(a, outer):
    if getattr(a, "automatic_cells", False) and outer.get("model_type") in KINDS:
        return (64 if mode_of(a, outer) == "16x" else 256,)
    return a.picture_cells


def settings(folder, decoder, a, outer):
    kind, v = outer["model_type"], outer.get("vision_config")
    require(isinstance(v, dict) and v.get("model_type", kind+"_vision") == kind+"_vision", "vision_config")
    for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers", "patch_size", "image_size"):
        require(type(v.get(key)) is int and v[key] > 0, key)
    d, heads, p = v["hidden_size"], v["num_attention_heads"], v["patch_size"]
    require(d % heads == 0 and v.get("head_dim", d//heads) == d//heads, "num_attention_heads")
    require(v["image_size"] >= p and v.get("num_channels", 3) == 3, "image_size and num_channels")
    require(v.get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh", "hidden_act")
    require(v.get("window_kernel_size", [2, 2]) == [2, 2], "window_kernel_size")
    require(outer.get("merger_times", 1) == 1 and outer.get("merge_kernel_size", [2, 2]) == [2, 2], "merger settings")
    numbered = None
    for image in image_settings(folder):
        require(image.get("patch_size", p) == p, "patch_size")
        for key in ("do_convert_rgb", "do_normalize", "do_rescale", "do_resize"):
            require(image.get(key, True) is True, key)
        if "use_image_id" in image:
            value = image["use_image_id"]
            require(type(value) is bool and (numbered is None or value == numbered), "use_image_id")
            numbered = value
        for key in ("image_mean", "image_std"):
            require(image.get(key, [.5]*3) == [.5]*3, key)
    canvas = outer.get("mrope_mode", "canvas" if kind == "minicpmv4_7" else None) == "canvas"
    mode = mode_of(a, outer)
    require(mode in ("4x", "16x"), "downsample_mode")
    at = outer.get("insert_layer_id", 6) if mode == "16x" else -1
    require(type(at) is int and (mode == "4x" or 0 <= at < v["num_hidden_layers"]), "insert_layer_id")
    if "picture_numbers.half" in a.picture_forms:
        raise Refused("Omit --form picture_numbers.half for MiniCPM. Use --picture-bits 16 for 16-bit weights.")
    require(not any(x.startswith("picture_numbers.") for x in a.picture_forms), "--form picture_numbers.*, which this encoder does not have")
    cells = budgets(a, outer)
    grid = getattr(a, "picture_grid", None) or ()
    count = math.prod(grid)
    if grid:
        require(2 <= count <= 9 and all(math.isqrt(n)**2 == n for n in cells),
                "--picture-grid (2 to 9 slices and a square --picture-cells per slice)")
    sizes = tuple(n*count for n in cells)
    require(max(cells) <= (1024 if mode == "16x" else 2048), "--picture-cells (up to 1024 for 16x and 2048 for 4x)")
    require(sizes[-1]*3*(p*(4 if mode == "16x" else 2))**2 < 2**27, "--picture-cells and patch_size")
    ids = tuple(outer.get(k) for k in ("image_token_id", *KEYS))
    require(type(ids[0]) is int and 0 <= ids[0] < decoder.vocab, "image_token_id")
    skipped = {"picture_feed_forward.joined", "picture_rotation.shared", "picture_patches.one_filter"}
    if grid:
        skipped.add("picture_mask.in_scores")
    c = Vision(KINDS[kind], d, v["intermediate_size"], heads, v["num_hidden_layers"], positive(v.get("layer_norm_eps", 1e-6), "layer_norm_eps"),
               p, v["image_size"] // p, decoder.hidden, at, canvas, sizes[-1], a.picture_bits, ids, numbered is not False,
               grid, sizes[:-1], a.picture_forms - skipped)
    groups = max(-(-one.tokens // one.cells) for _, one in c.graphs())
    return replace(c, groups=groups)


def memory(c):
    from .picture_graph import map_rows
    from .textures import heads_per_group

    matrices = rows = constants = live = scores = 0
    for key, shape in c.shapes():
        if key == TABLE and c.grid:
            continue
        if len(shape) == 1 or key == TABLE:
            constants += math.prod(shape)
        else:
            matrices += math.prod(shape)
            rows += shape[0]
    for _, one in c.graphs():
        batches = [(1, one.cells)]
        if c.grid:
            h, w = one.views[0]
            count = math.prod(c.grid)
            batches = [(count, one.cells//count)]
            if one.views[0] == one.views[1]:
                batches = [(count+1, h*w)]
            else:
                batches.append((1, h*w))
            # The two separable filters and the cropped position tables.
            side = 2*c.patch
            constants += side**2*(h*c.grid[0]+w*c.grid[1])*one.views[1][0]
            constants += sum(n*c.factor**2*c.hidden for _, n in batches)
        working = 5*one.cells*c.pixels
        for batch, cells in batches:
            n, heads = cells*c.factor**2, batch*c.heads
            heads = heads_per_group(heads, n, c.head + 4*("picture_mask.in_scores" in c.forms))
            score = heads*n*map_rows(heads, n, c.forms)
            scores = max(scores, score)
            working = max(working, 2*score + 7*n*batch*c.hidden, 2*n*batch*(c.inner+c.hidden))
        live += 4*(one.slots*(one.pixels+2+one.width) + working)
        constants += (one.slots-one.tokens)*one.width
    sizes = 1 + len(c.smaller)
    stored = 4*constants + matrices*c.bits//8 + (12*rows*sizes if c.bits == 8 else 0)
    expanded = 4*matrices*sizes
    return dict(matrix_values=matrices, stored_bytes=stored, attention_bytes=4*scores,
                live_bytes=live, expanded_bytes=expanded, estimated_bytes=stored+live+expanded)


def configure(media, folder, decoder, a, outer):
    c = media.config = settings(folder, decoder, a, outer)
    media.places = c.canvas
    media.context = opened(decoder.cache)
    media.sizes = (*c.smaller, c.cells)
    media.usual = usual*math.prod(c.grid) if (usual := getattr(a, "picture_default", None)) else c.cells
    media.info = dict(cells=c.cells, sizes=media.sizes, bits=c.bits, max_tokens=c.tokens, grid=c.grid,
                      downsample_mode=f"{c.factor**2}x", canvas=c.canvas, forms=sorted(c.forms), **memory(c))
    return c

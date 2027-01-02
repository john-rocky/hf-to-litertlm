"""MiniCPM pictures with window merging or a fixed set of learned queries per view."""
import math
from dataclasses import dataclass, replace

from .errors import Refused
from .given import opened
from .library_names import REMARKS
from .pixtral import image_settings, positive
from .qwen_eye import KINDS as QWEN, PAGE, WORD, least_cells, page_reader
from .wholes import earlier_minicpm, minicpm_text

V46 = "minicpmv4_6"
KINDS = {"minicpmv": "MiniCPM-V", "minicpmo": "MiniCPM-o", V46: "MiniCPM-V 4.6", "minicpmv4_7": "MiniCPM-V", "minicpm_ocr": "MiniCPM-OCR"}
EYE = "vision_tower."
WINDOW = EYE + "vit_merger."
LAST = "merger.mlp.0."
PATCH = EYE + "embeddings.patch_embedding"
TABLE = EYE + "embeddings.position_embedding.weight"
MARKS = ("<image>", "</image>", "<slice>", "</slice>", "Ċ")
KEYS = ("image_start_id", "image_end_id", "slice_start_id", "slice_end_id", "newline_id")
TERMINATORS = {"llama": ("<|im_end|>", "</s>"), "qwen2": ("<|im_end|>", "<|endoftext|>")}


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
    queries: int = 0
    check_marks: bool = False
    audio: bool = False
    structured_history: bool = False
    v26: bool = False
    words = (WORD,)
    deepstack = ()
    mean = std = (.5,) * 3

    @property
    def factor(self):
        # For a resampler this only packs patches for the runtime.
        return 4 if self.insert >= 0 or self.queries else 2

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
        # A resampler rounds to one patch, a window merger to one whole cell.
        unit = self.unit if self.queries else 2*self.patch
        h = int(2*self.patch*side / math.sqrt(cols/rows))
        w = int(h*cols/rows)
        small = tuple(max(1, round(n/unit)) for n in (h, w))
        side *= self.factor if self.queries else 1
        return [small] + [(side, side)] * (rows*cols if rows*cols > 1 else 0)

    @property
    def tokens(self):
        if not self.grid:
            return self.cells + 2
        return sum((self.queries or h*w)+2 for h, w in self.views) + self.grid[0]-1

    @property
    def slots(self):
        return self.cells * self.groups

    def graphs(self):
        if not self.smaller:
            return [("serving_default", self)]
        return [(f"vision_{n}", replace(self, cells=n, smaller=())) for n in (*self.smaller, self.cells)]

    def short(self, name):
        if self.queries:
            if name.startswith("vpm."):
                return EYE + name[4:]
            if name.startswith("resampler."):
                return name
            return None
        key = name.removeprefix("model.")
        if self.audio:
            if key.startswith("vpm."):
                key = EYE + key[4:]
            elif key.startswith("resampler."):
                key = "merger." + key[len("resampler."):]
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
        if self.queries:
            t = self.text
            yield "resampler.query", (self.queries, t)
            if t != d:
                yield "resampler.kv_proj.weight", (t, d)
            for part in ("ln_q", "ln_kv", "ln_post"):
                yield from both("resampler." + part, t)
            yield "resampler.attn.in_proj_weight", (3*t, t)
            yield "resampler.attn.in_proj_bias", (3*t,)
            yield from both("resampler.attn.out_proj", t, t)
            yield "resampler.proj", (t, t)
            return
        yield from both(LAST + "pre_norm", 4*d)
        yield from both(LAST + "linear_1", 4*d, 4*d)
        yield from both(LAST + "linear_2", self.text, 4*d)

    def token_ids(self, tokenizer):
        ids = tokenizer.ids
        if self.check_marks and self.image_ids:
            require(all(word in ids for word in ("<image_id>", "</image_id>")), "image number marks")
        if self.queries:
            require("<unk>" in ids, "<unk>")
        elif self.audio and self.ids[0] is None:
            require(WORD in ids, "image_token_id")
        else:
            require(ids.get(WORD) == self.ids[0], "image_token_id")
        marks = []
        for key, word, expected in zip(KEYS, MARKS, self.ids[1:]):
            actual = ids.get(word, ids.get("\n", ids.get("<0x0A>")) if word == "Ċ" else None)
            if math.prod(self.grid) > 1 or len(marks) < 2:
                require(actual is not None and (expected is None or actual == expected), key)
                marks.append(actual)
        return (ids["<unk>"] if self.queries else ids[WORD], *marks)


def supported(outer):
    return outer.get("model_type") in KINDS


def mode_of(a, outer):
    default = "16x" if outer["model_type"] != "minicpm_ocr" else "4x"
    return getattr(a, "picture_mode", None) or outer.get("downsample_mode", default)


def budgets(a, outer, folder=None, image=None):
    if getattr(a, "automatic_cells", False) and folder is not None and page_reader(outer, folder):
        return (PAGE[1],)
    if getattr(a, "automatic_cells", False) and folder is not None and outer.get("model_type") in QWEN:
        return (max(*a.picture_cells, least_cells(folder, outer)),)
    if not getattr(a, "automatic_cells", False) or not supported(outer):
        return a.picture_cells
    if (outer["model_type"] == V46 or earlier_minicpm(outer)) and folder is not None:
        if image is None:
            image = processor(folder, outer)
        p, scale = image.get("patch_size", 14), image.get("scale_resolution", 448)
        require(all(type(x) is int and x > 0 for x in (p, scale)), "patch_size and scale_resolution")
        unit = p * (4 if mode_of(a, outer) == "16x" else 2)
        require(scale % unit == 0, "scale_resolution (use a multiple of the cell size)")
        return ((scale//unit)**2,)
    return (64 if mode_of(a, outer) == "16x" else 256,)


def known(source, names):
    if extra := source.keys() - REMARKS - set(names.split()):
        raise Refused(f"Check the unsupported MiniCPM setting {min(extra)} against the original checkpoint.")


def check_processor(image, outer):
    kind = outer["model_type"]
    prefix = {V46: "MiniCPMV4_6", "minicpmv": "MiniCPMV", "minicpmo": "MiniCPMO"}[kind]
    processor_class = prefix + "Processor"
    image_class = (prefix if kind == V46 else "MiniCPMV") + "ImageProcessor"
    module = "processing_" + kind
    image_module = module if kind == "minicpmo" and minicpm_text(outer) == "qwen3" else "image_processing_minicpmv"
    known(image, """image_processor image_processor_type processor_class auto_map feature_extractor_type
          video_processor audio_processor audio_pool_step transformers_version version chat_template
          patch_size scale_resolution max_slice_nums use_image_id slice_mode downsample_mode image_feature_size
          im_start im_end slice_start slice_end unk im_id_start im_id_end image_mean image_std norm_mean norm_std
          do_convert_rgb do_normalize do_resize do_rescale rescale_factor resample do_center_crop""")
    require(image.get("processor_class", processor_class) == processor_class, "processor_class")
    require(image.get("image_processor_type", image_class) == image_class, "image_processor_type")
    code = image.get("auto_map", {})
    require(isinstance(code, dict), "auto_map")
    for key, path in (("AutoProcessor", module+"."+processor_class), ("AutoImageProcessor", image_module+"."+image_class)):
        value = code.get(key, path)
        require(isinstance(value, str) and value.split("--")[-1] == path, key)
    for key, word in zip(("im_start", "im_end", "slice_start", "slice_end", "unk", "im_id_start", "im_id_end"),
                         (*MARKS[:4], "<unk>", "<image_id>", "</image_id>")):
        require(image.get(key, word) == word, key)
    for key in ("norm_mean", "norm_std"):
        require(image.get(key, [.5]*3) == [.5]*3, key)
    require(type(image.get("slice_mode", True)) is bool, "slice_mode")


def processor(folder, outer):
    earlier = outer["model_type"] == V46 or earlier_minicpm(outer)
    keys = ("patch_size", "use_image_id")
    if earlier:
        keys += ("slice_mode", "scale_resolution", "max_slice_nums", "image_feature_size", "downsample_mode")
    result = {}
    for image in image_settings(folder):
        if earlier:
            check_processor(image, outer)
        for key in keys:
            if key in image:
                require(result.get(key, image[key]) == image[key], key)
                result[key] = image[key]
        for key in ("do_convert_rgb", "do_normalize", "do_rescale", "do_resize"):
            require(image.get(key, True) is True, key)
        require(type(image.get("use_image_id", True)) is bool, "use_image_id")
        for key in ("image_mean", "image_std"):
            require(image.get(key, [.5]*3) == [.5]*3, key)
    return result


def earlier(image, outer, v, decoder, a, grid):
    kind = outer["model_type"]
    known(v, """model_type hidden_size intermediate_size num_attention_heads num_hidden_layers image_size patch_size
          head_dim num_channels hidden_act layer_norm_eps attention_dropout _attn_implementation_autoset
          initializer_range torch_dtype dtype transformers_version""" +
          (" window_kernel_size insert_layer_id" if kind == V46 else ""))
    p = v["patch_size"]
    require(image.get("patch_size", 14) == p == outer.get("patch_size", p), "patch_size")
    slices_on = image.get("slice_mode", True)
    if kind != V46:
        require(outer.get("slice_mode", True) is slices_on, "slice_mode in config.json and preprocessor_config.json")
    require(slices_on or math.prod(grid) == 1, "slice_mode and --picture-grid")
    limit = image.get("max_slice_nums", 9)
    require(type(limit) is int and 1 <= math.prod(grid) <= limit, "max_slice_nums and --picture-grid")
    scale = image.get("scale_resolution", 448)
    require(type(scale) is int and scale > 0, "scale_resolution")
    drop = outer.get("drop_vision_last_layer", kind != V46)
    require(type(drop) is bool, "drop_vision_last_layer")
    if kind == V46:
        # The 4.6 public constructor builds every layer, irrespective of the drop flag.
        mode = outer.get("downsample_mode", "16x")
        require(mode in ("4x", "16x") and image.get("downsample_mode", "16x") == mode, "downsample_mode")
        return v["num_hidden_layers"], 0
    require(not getattr(a, "picture_mode", None) and "downsample_mode" not in image, "--picture-mode (omit it for the resampler)")
    require(outer.get("init_vision", True) is True, "init_vision")
    require(outer.get("use_image_id", True) is image.get("use_image_id", False), "use_image_id")
    require(outer.get("query_num", 64) == image.get("image_feature_size", 64) == 64, "query_num and image_feature_size")
    require(decoder.hidden % 128 == 0, "hidden_size (use a multiple of 128 for the resampler)")
    slices = outer.get("slice_config", {})
    if slices is None and kind == "minicpmo" and minicpm_text(outer) == "qwen3":
        slices = {"max_slice_nums": 1}
    require(isinstance(slices, dict), "slice_config")
    known(slices, "patch_size model_type max_slice_nums scale_resolution")
    require(slices.get("model_type", "minicpmv") == "minicpmv" and slices.get("patch_size", p) == p, "slice_config")
    require(slices.get("scale_resolution", scale) == scale, "scale_resolution")
    # MiniCPM-o 4.5 stores 1 in slice_config but reads the limit from the processor.
    if kind == "minicpmv":
        require(slices.get("max_slice_nums", 9 if "slice_config" in outer else 1) == limit, "max_slice_nums")
    layers = v["num_hidden_layers"] - drop
    require(layers > 0, "drop_vision_last_layer and num_hidden_layers")
    return layers, 64


def settings(folder, decoder, a, outer):
    kind, v = outer["model_type"], outer.get("vision_config")
    early = earlier_minicpm(outer)
    audio = kind == "minicpmo" and not early
    # The flat vision wrappers supply a complete tower when omitted. Individual missing
    # dimensions in an explicit object instead take the SigLIP class defaults.
    if kind in (V46, "minicpmv") or early and minicpm_text(outer) == "qwen3":
        if v is None and early:
            v = dict(hidden_size=1152, image_size=980, intermediate_size=4304, num_attention_heads=16,
                     num_hidden_layers=27, patch_size=14)
        require(v is None or isinstance(v, dict), "vision_config")
        v = dict(hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12,
                 image_size=224, patch_size=16) | (v or {})
    types = ("siglip", "siglip_vision_model") if early or audio else (kind+"_vision",)
    if audio:
        types += ("minicpmo_vision", "minicpmv4_7_vision")
    require(isinstance(v, dict) and v.get("model_type", types[0]) in types, "vision_config")
    for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers", "patch_size", "image_size"):
        require(type(v.get(key)) is int and v[key] > 0, key)
    d, heads, p = v["hidden_size"], v["num_attention_heads"], v["patch_size"]
    require(d % heads == 0 and v.get("head_dim", d//heads) == d//heads, "num_attention_heads")
    require(v["image_size"] >= p and v.get("num_channels", 3) == 3, "image_size and num_channels")
    require(v.get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh", "hidden_act")
    require(v.get("window_kernel_size", [2, 2]) == [2, 2], "window_kernel_size")
    require(type(outer.get("merger_times", 1)) is int and outer.get("merger_times", 1) == 1, "merger_times")
    require(outer.get("merge_kernel_size", [2, 2]) == [2, 2], "merge_kernel_size")
    require(outer.get("patch_size", p) == p, "patch_size")
    image = processor(folder, outer)
    require(image.get("patch_size", p) == p, "patch_size")
    numbered = image.get("use_image_id", outer.get("use_image_id", True) if audio else not early)
    canvas = outer.get("mrope_mode", "canvas" if kind == "minicpmv4_7" else None) == "canvas"
    mode = mode_of(a, outer)
    require(mode in ("4x", "16x"), "downsample_mode")
    at = outer.get("insert_layer_id", 6) if mode == "16x" and not early else -1
    require(type(at) is int and (early or mode == "4x" or 0 <= at < v["num_hidden_layers"]), "insert_layer_id")
    if "picture_numbers.half" in a.picture_forms:
        raise Refused("Omit --form picture_numbers.half for MiniCPM. Use --picture-bits 16 for 16-bit weights.")
    require(not any(x.startswith("picture_numbers.") for x in a.picture_forms), "--form picture_numbers.*, which this encoder does not have")
    grid = getattr(a, "picture_grid", None) or ()
    layers, queries = v["num_hidden_layers"], 0
    if kind == V46 or early:
        layers, queries = earlier(image, outer, v, decoder, a, grid)
        if queries:
            grid = grid or (1, 1)
    cells = budgets(a, outer, folder, image)
    count = math.prod(grid)
    if grid:
        start = 1 if queries or kind == V46 else 2
        if count == 1 and start == 2:
            raise Refused("Omit --picture-grid for one view. For a fixed grid, choose 2 to 9 slices.")
        require(start <= count <= 9 and all(math.isqrt(n)**2 == n for n in cells),
                f"--picture-grid ({start} to 9 slices and a square --picture-cells per slice)")
    sizes = tuple(n*count for n in cells)
    require(max(cells) <= (1024 if mode == "16x" else 2048), "--picture-cells (up to 1024 for 16x and 2048 for 4x)")
    require(sizes[-1]*3*(p*(4 if mode == "16x" else 2))**2 < 2**27, "--picture-cells and patch_size")
    ids = tuple(outer.get(k) for k in ("image_token_id", *KEYS))
    if not queries and not (audio and ids[0] is None):
        require(type(ids[0]) is int and 0 <= ids[0] < decoder.vocab, "image_token_id")
    skipped = {"picture_feed_forward.joined", "picture_rotation.shared", "picture_patches.one_filter"}
    if grid:
        skipped.add("picture_mask.in_scores")
    c = Vision(KINDS[kind], d, v["intermediate_size"], heads, layers, positive(v.get("layer_norm_eps", 1e-6), "layer_norm_eps"),
               p, v["image_size"] // p, decoder.hidden, at, canvas, sizes[-1], a.picture_bits, ids, numbered,
               grid, sizes[:-1], a.picture_forms - skipped, queries=queries, check_marks=kind == V46 or early,
               audio=audio, structured_history=kind == V46,
               v26=kind == "minicpmv" and str(outer.get("version")) == "2.6")
    groups = max(-(-one.tokens // one.cells) for _, one in c.graphs())
    return replace(c, groups=groups)


def memory(c):
    from .picture_graph import map_rows
    from .textures import heads_per_group

    matrices = rows = constants = live = scores = 0
    for key, shape in c.shapes():
        if key == TABLE and c.grid:
            continue
        if key == "resampler.attn.in_proj_weight":
            # Only K and V are stored as matrices. Q is evaluated before writing.
            shape = (2*c.text, c.text)
        if len(shape) == 1 or key in (TABLE, "resampler.query"):
            constants += math.prod(shape)
        else:
            matrices += math.prod(shape)
            rows += shape[0]
    for _, one in c.graphs():
        batches = [(1, one.cells*c.factor**2)]
        if c.grid:
            h, w = one.views[0]
            count = math.prod(c.grid)
            factor = 1 if c.queries else c.factor
            batches = [(count, one.cells//count*c.factor**2)]
            if count > 1:
                if one.views[0] == one.views[1]:
                    batches = [(count+1, h*w*factor**2)]
                else:
                    batches.append((1, h*w*factor**2))
                # The two separable filters and the cropped position tables.
                side = c.unit if c.queries else 2*c.patch
                constants += side**2*(h*c.grid[0]+w*c.grid[1])*one.views[1][0]
            constants += sum(n*(c.hidden + (c.text if c.queries else 0)) for _, n in batches)
        working = 5*one.cells*c.pixels
        for batch, n in batches:
            if c.queries:
                cross = heads_per_group(batch*(c.text//128), max(n, c.queries), 128)*c.queries*n
                scores = max(scores, cross)
                working = max(working, 2*cross + batch*c.text*(5*n+4*c.queries))
            heads = batch*c.heads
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
    if c.queries:
        media.between = "\n"
    media.context = opened(decoder.cache)
    media.sizes = (*c.smaller, c.cells)
    media.usual = usual*math.prod(c.grid) if (usual := getattr(a, "picture_default", None)) else c.cells
    media.info = dict(cells=c.cells, sizes=media.sizes, bits=c.bits, max_tokens=c.tokens, grid=c.grid,
                      downsample_mode="resampler" if c.queries else f"{c.factor**2}x", canvas=c.canvas, forms=sorted(c.forms), **memory(c))
    return c

"""Read Qwen picture towers."""
from dataclasses import dataclass, replace
import json
import math

from . import picture_graph, read_hf
from .errors import Refused
from .hf_rotation import rope_settings
from .library_names import REMARKS
from .pixtral import positive
from .wholes import QWEN2_VL

VL = "qwen3_vl", "qwen3_vl_vision", "qwen3_vl_moe", "qwen3_vl_moe_vision"
KINDS = *VL, "qwen3_5", "qwen3_5_vision", "qwen3_5_moe", "qwen3_5_moe_vision", *QWEN2_VL, *(k + "_vision" for k in QWEN2_VL)
TOWER = "visual."
PATCH, TABLE, MERGER = TOWER + "patch_embed.proj.weight", TOWER + "pos_embed.weight", TOWER + "merger."
WORD = "<|image_pad|>"
PAGE = "<|txt_contd|>", 1369  # a token that only MinerU2.5 has, and the cells of the square page of 1,036 by 1,036 pixels that its layout question wants
MOST = 2048  # cells. Behind it 16 bits lose whole numbers, and the places of a picture's tokens leave the graph as such numbers


@dataclass(frozen=True)
class Vision:
    hidden: int
    inner: int
    layers: int
    heads: int
    patch: int
    side: int      # the learned table of positions has side * side rows
    theta: float
    text: int
    mean: tuple
    std: tuple
    image_id: int
    cells: int
    bits: int
    epsilon: float = 1e-6
    words: tuple = (WORD,)
    name: str = "Qwen 3.5"
    smaller: tuple = ()  # the encoder once more for fewer cells
    forms: frozenset[str] = frozenset()
    token_settings: tuple = ()
    deepstack: tuple = ()  # tower layers in merger index order

    divisor: int = 1
    sections: tuple = ()  # Qwen2 turns consecutive sections and has no learned patch positions.
    window: int = 0       # Qwen2.5-VL window side in cells
    full: tuple = ()
    tail = 4              # numbers behind each vector that say where its token stands (places.py)
    gated = False         # a gate in every feed-forward part without windows

    @property
    def windows(self):
        """Room for the most windows over all rectangles fitting this signature, including thin strips."""
        count = lambda side: -(-side // self.window)
        return max(count(h) * count(self.cells // h) for h in range(1, math.isqrt(self.cells) + 1))

    @property
    def merger_names(self):
        return ("ln_q", "mlp.0", "mlp.2") if self.sections else ("norm", "linear_fc1", "linear_fc2")

    @property
    def width(self):
        return (1 + len(self.deepstack))*self.text + self.tail

    @property
    def slots(self):
        return self.cells

    @property
    def head(self):
        return self.hidden // self.heads

    @property
    def pixels(self):
        return 3 * (2 * self.patch) ** 2

    def graphs(self):
        """The encoder in each size, by the name of its graph. Of several, the runtime takes the smallest that holds the picture."""
        if not self.smaller:
            return [("serving_default", self)]
        return [(f"vision_{n}", replace(self, cells=n, smaller=())) for n in (*self.smaller, self.cells)]

    @staticmethod
    def short(name):
        name = name.removeprefix("model.")
        return name if name.startswith(TOWER) else None

    def shapes(self):
        d, f, t, p = self.hidden, self.inner, self.text, self.patch

        def both(name, *shape):
            yield name + ".weight", shape
            yield name + ".bias", shape[:1]

        def gains(name, width):
            yield name + ".weight", (width,)
            if not self.window:
                yield name + ".bias", (width,)

        if self.sections:
            yield PATCH, (d, 3, 2, p, p)
        else:
            yield from both(PATCH.removesuffix(".weight"), d, 3, 2, p, p)
            yield TABLE, (self.side**2, d)
        for i in range(self.layers):
            layer = TOWER + f"blocks.{i}."
            yield from gains(layer + "norm1", d)
            yield from both(layer + "attn.qkv", 3*d, d)
            yield from both(layer + "attn.proj", d, d)
            yield from gains(layer + "norm2", d)
            if self.window:
                yield from both(layer + "mlp.gate_proj", f, d)
                yield from both(layer + "mlp.up_proj", f, d)
                yield from both(layer + "mlp.down_proj", d, f)
                continue
            prefix = layer + ("mlp.fc" if self.sections else "mlp.linear_fc")
            yield from both(prefix + "1", f, d)
            yield from both(prefix + "2", d, f)
        norm, first, last = self.merger_names
        for name in (MERGER, *(merger(i) for i in range(len(self.deepstack)))):
            yield from gains(name + norm, d if name == MERGER else 4*d)
            yield from both(name + first, 4*d, 4*d)
            yield from both(name + last, t, 4*d)

    def storage(self, filters, pixels):
        """How many rows of matrices, numbers in matrices and single numbers one signature holds."""
        d, f, text, extra = self.hidden, self.inner, self.text, len(self.deepstack)
        steps = filters + 5*d + text + self.layers * (5*d + f) + extra * (4*d + text)
        count = filters*pixels + d*self.side**2 + self.layers * (4*d*d + 2*d*f) + (1 + extra) * (16*d*d + 4*d*text)
        gains = (9*d + f)*self.layers + filters + 6*d + text + extra * (12*d + text)
        if self.window:
            count += self.layers*d*f
            steps += self.layers*f
            gains += self.layers*(f - 2*d) - d
        return steps, count, gains

    def token_ids(self, tokenizer):
        if tokenizer.ids.get(WORD) != self.image_id:
            raise Refused(f"Check image_token_id and the token {WORD} in the tokenizer.")
        for key, word, number in self.token_settings:
            if key == "video_token_id" and word not in tokenizer.ids:
                continue
            if tokenizer.ids.get(word) != number:
                raise Refused(f"Check {key} against {word} in the tokenizer.")
        return (self.image_id,)


def merger(index):
    return TOWER + f"deepstack_merger_list.{index}."


def require(condition, key):
    if not condition:
        raise Refused(f"Check {key} for the Qwen picture encoder.")


def known(source, names):
    if extra := set(source) - REMARKS - set(names.split()):
        raise Refused(f"For the unsupported Qwen picture setting {min(extra)}, check the checkpoint or omit --pictures for text only.")


def fixed(source, **supported):
    for key, value in supported.items():
        if key in source:
            require(type(source[key]) is type(value) and source[key] == value, key)


def image_settings(folder, *, optional=False):
    image = None
    for path in ("processor_config.json", "preprocessor_config.json"):
        if image is None and (folder / path).is_file():
            found = read_hf.read_json(folder, path)
            if not isinstance(found, dict):
                raise Refused(f"Give an object in {path}.")
            image = found if path == "preprocessor_config.json" else found.get("image_processor")
    if optional and image is None:
        return {}
    if not isinstance(image, dict):
        raise Refused("Give image settings in processor_config.json or preprocessor_config.json beside config.json.")
    return image


def processor(folder, patch, kind=None, sizes=()):
    return pixel_scale(image_settings(folder), patch, kind, sizes)


def pixel_scale(image, patch, kind=None, sizes=(), frames=2):
    """Mean and deviation of the pixels. The author's program scales a picture to a number of pixels, and the runtime to a number of cells."""
    known(image, """image_mean image_std image_processor_type processor_class patch_size temporal_patch_size merge_size size resample
          rescale_factor do_convert_rgb do_normalize do_rescale do_resize min_pixels max_pixels data_format input_data_format device
          disable_grouping return_tensors default_to_square do_center_crop do_pad crop_size pad_size image_seq_length transformers_version""")
    fixed(image, patch_size=patch, temporal_patch_size=frames, merge_size=2, do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True, resample=3)
    if kind in QWEN2_VL:
        # Both processors use the same still-image transform.
        if "processor_class" in image:
            require(image["processor_class"] in ("Qwen2VLProcessor", "Qwen2_5_VLProcessor"), "processor_class")
        if image.get("size") is not None:
            require(isinstance(image["size"], dict), "size")
            known(image["size"], "shortest_edge longest_edge")
    for key in ("do_center_crop", "do_pad"):
        require(image.get(key) is None or image[key] is False, key)
    for spec, low, high in ((image, "min_pixels", "max_pixels"), (image.get("size"), "shortest_edge", "longest_edge")):
        if isinstance(spec, dict):
            lower, upper = spec.get(low), spec.get(high)
            if lower is not None:
                require(type(lower) in (int, float) and 0 <= lower < math.inf, low)
            if upper is not None:
                require(type(upper) in (int, float) and 0 < upper < math.inf, high)
                require(lower is None or lower <= upper, f"{low} and {high}")
            for cells in sizes:
                pixels = cells * (2 * patch)**2
                if lower is not None and pixels < lower or upper is not None and pixels > upper:
                    raise Refused(f"Choose --picture-cells within the processor's min_pixels and max_pixels bounds ({cells} cells give {pixels} pixels).")
    processor_type = image.get("image_processor_type", "Qwen2VLImageProcessor")
    require(processor_type in ("Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast", "Qwen2VLImageProcessorPil"), "image_processor_type")
    require(math.isclose(positive(image.get("rescale_factor", 1/255), "rescale_factor"), 1/255, rel_tol=1e-7), "rescale_factor")
    rows = [image.get(key) for key in ("image_mean", "image_std")]
    for key, row in zip(("image_mean", "image_std"), rows):
        require(isinstance(row, list) and len(row) == 3 and all(type(x) in (float, int) and -1e38 < x < 1e38 for x in row), key)
    for x in rows[1]:
        positive(x, "image_std")
    return tuple(rows[0]), tuple(rows[1])


def qwen2_settings(outer, v, decoder):
    kind = outer["model_type"]
    gated = kind == "qwen2_5_vl"
    require(v.get("model_type", kind) in (kind, kind + "_vision"), "vision_config.model_type")
    keys = "intermediate_size out_hidden_size tokens_per_second window_size fullatt_block_indexes rms_norm_eps" if gated else "embed_dim mlp_ratio layer_norm_eps"
    known(v, """model_type depth num_heads hidden_act in_channels in_chans patch_size spatial_patch_size spatial_merge_size
          temporal_patch_size initializer_range dtype torch_dtype pad_token_id transformers_version head_dim num_attention_heads
          num_hidden_layers rope_parameters rope_theta hidden_size attention_dropout _name_or_path architectures
          output_attentions output_hidden_states return_dict """ + keys)
    fixed(v, in_channels=3, in_chans=3, patch_size=14, spatial_patch_size=14, spatial_merge_size=2, temporal_patch_size=2,
          hidden_act="silu" if gated else "quick_gelu", layer_norm_eps=1e-6, rms_norm_eps=1e-6)
    widths = ("intermediate_size", "out_hidden_size") if gated else ("embed_dim",)
    for key in ("depth", "num_heads", "hidden_size", "patch_size", *widths):
        require(type(v.get(key)) is int and v[key] > 0, key)
    output = "out_hidden_size" if gated else "hidden_size"
    require(v[output] == decoder.hidden, output)
    d, heads = v["hidden_size" if gated else "embed_dim"], v["num_heads"]
    require(d % (4 * heads) == 0, "vision width and num_heads")
    fixed(v, head_dim=d // heads, num_attention_heads=heads, num_hidden_layers=v["depth"])
    require(v.get("attention_dropout", 0) == 0, "attention_dropout")
    text = outer.get("text_config", outer)
    rope = rope_settings(text, qwen2_vl=True) or rope_settings(outer, qwen2_vl=True)
    sections = rope.get("mrope_section", [16, 24, 24])
    require(isinstance(sections, list) and len(sections) == 3 and all(type(n) is int and n > 0 for n in sections)
            and 2 * sum(sections) == decoder.head_dim, "mrope_section")
    base = dict(hidden=d, side=0, sections=tuple(sections))
    if gated:
        fixed(v, window_size=112)
        full = v.get("fullatt_block_indexes", [7, 15, 23, 31])
        require(isinstance(full, list) and all(type(i) is int and 0 <= i < v["depth"] for i in full)
                and len(set(full)) == len(full), "fullatt_block_indexes")
        return dict(**base, inner=v["intermediate_size"], window=112 // 28, full=tuple(full), name="Qwen2.5-VL")
    ratio = positive(v.get("mlp_ratio", 4), "mlp_ratio")
    require(1 <= d * ratio < math.inf, "mlp_ratio")
    return dict(**base, inner=int(d * ratio), name="Qwen2-VL")


def least_cells(folder, outer):
    """The original enlarges a picture with fewer cells to this number, so a smaller size would be one that it never saw."""
    image = image_settings(folder, optional=True)
    size = image.get("size")
    bounds = image.get("min_pixels"), size.get("shortest_edge") if isinstance(size, dict) else None
    low = max((x for x in bounds if type(x) in (int, float) and math.isfinite(x)), default=0)
    patch, merge = image.get("patch_size", (outer.get("vision_config") or {}).get("patch_size", 14)), image.get("merge_size", 2)
    if low > 0 and all(type(n) is int and n > 0 for n in (patch, merge)):
        return math.ceil(low / (patch * merge)**2)
    return 0


def page_reader(outer, folder):
    from .byte_bpe import tokenizer_file

    if outer.get("model_type") not in QWEN2_VL:
        return False
    with tokenizer_file(folder) as path:
        return path.is_file() and json.dumps(PAGE[0]) in path.read_text(encoding="utf-8")


def settings(folder, decoder, cells, bits, smaller=()):
    outer = read_hf.read_json(folder, "config.json")
    v = outer.get("vision_config")
    require(isinstance(v, dict), "vision_config")
    if outer.get("model_type") in QWEN2_VL:
        # Compact saves omit fields equal to the vision class defaults.
        defaults = dict(depth=32, num_heads=16, patch_size=14, hidden_size=3584)
        if outer["model_type"] == "qwen2_5_vl":
            defaults.update(intermediate_size=3420, out_hidden_size=3584)
        else:
            defaults.update(embed_dim=1280)
        v = defaults | v
        dimensions = qwen2_settings(outer, v, decoder)
    else:
        dimensions = learned_settings(outer, v, decoder)
    theta = rotation(v)
    require(type(outer.get("image_token_id")) is int, "image_token_id")
    tokens = token_settings(outer, decoder)
    if cells > MOST:
        raise Refused(f"A Qwen picture can have at most {MOST:,} cells. Check --picture-cells.")
    sizes = (*smaller, cells) if outer["model_type"] in QWEN2_VL else ()
    mean, std = processor(folder, v["patch_size"], outer["model_type"], sizes)
    return Vision(**dimensions, layers=v["depth"], heads=v["num_heads"], patch=v["patch_size"], theta=theta,
                  text=decoder.hidden, mean=mean, std=std, image_id=outer["image_token_id"], cells=cells, bits=bits,
                  smaller=tuple(smaller), token_settings=tokens)


def learned_settings(outer, v, decoder):
    known(v, """model_type depth hidden_size num_heads intermediate_size hidden_act in_channels patch_size spatial_merge_size temporal_patch_size
          num_position_embeddings out_hidden_size deepstack_visual_indexes initializer_range rope_parameters rope_theta dtype torch_dtype
          head_dim num_attention_heads attention_dropout layer_norm_eps
          transformers_version _name_or_path architectures output_attentions output_hidden_states return_dict""")
    fixed(v, hidden_act="gelu_pytorch_tanh", in_channels=3, spatial_merge_size=2, temporal_patch_size=2, layer_norm_eps=1e-6)
    for key in ("depth", "hidden_size", "num_heads", "intermediate_size", "patch_size", "num_position_embeddings", "out_hidden_size"):
        require(type(v.get(key)) is int and v[key] > 0, key)
    require(v.get("hidden_act"), "hidden_act")
    vl = outer.get("model_type") in VL
    require((v.get("model_type", outer.get("model_type")) in VL) == vl, "vision_config.model_type")
    # The class of Qwen 3.5 has no use for the list.
    indexes = v.get("deepstack_visual_indexes", [8, 16, 24]) if vl else []
    require(isinstance(indexes, list) and len(indexes) == (3 if vl else 0)
            and all(type(i) is int and 0 <= i < v["depth"] for i in indexes)
            and len(set(indexes)) == len(indexes), "deepstack_visual_indexes")
    d, heads, side = v["hidden_size"], v["num_heads"], math.isqrt(v["num_position_embeddings"])
    require(d % (4 * heads) == 0, "hidden_size and num_heads")
    fixed(v, head_dim=d // heads, num_attention_heads=heads)
    dropout = v.get("attention_dropout", 0)
    require(type(dropout) in (int, float) and dropout == 0, "attention_dropout")
    require(side > 1 and side**2 == v["num_position_embeddings"], "num_position_embeddings")
    require(v["out_hidden_size"] == decoder.hidden, "out_hidden_size")
    return dict(hidden=d, inner=v["intermediate_size"], side=side, deepstack=tuple(indexes), name="Qwen3-VL" if vl else "Qwen 3.5")


def rotation(v):
    rope = v.get("rope_parameters") or {}
    require(isinstance(rope, dict), "rope_parameters")
    known(rope, "rope_type type rope_theta")
    for key in ("rope_type", "type"):
        require(rope.get(key, "default") in ("default", "axial"), key)
    theta = positive(rope.get("rope_theta", v.get("rope_theta", 10000.)), "rope_theta")
    require(v.get("rope_theta", theta) == theta, "rope_theta")
    return theta


def token_settings(outer, decoder):
    ids = {outer["image_token_id"]: "image_token_id"}
    tokens = []
    if outer.get("model_type") in QWEN2_VL:
        require(0 <= outer["image_token_id"] < decoder.vocab, "image_token_id")
        number = outer.get("text_config", {}).get("vision_token_id", outer.get("vision_token_id"))
        if number is not None:
            require(type(number) is int and 0 <= number < decoder.vocab and number not in ids
                    and outer.get("vision_token_id", number) == number, "vision_token_id")
            ids[number] = "vision_token_id"
            tokens.append(("vision_token_id", "<|vision_pad|>", number))
    for key, word in (("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>"), ("video_token_id", "<|video_pad|>")):
        if key in outer:
            number = outer[key]
            require(type(number) is int and 0 <= number < decoder.vocab, key)
            if number in ids:
                raise Refused(f"Give {key} and {ids[number]} different token numbers.")
            ids[number] = key
            tokens.append((key, word, number))
    return tuple(tokens)


def cell_rows(c):
    """Bound the one-hot lookup width in rows, even for long, thin pictures."""
    if picture_graph.TILED.intersection(c.forms):
        return min(256, (c.cells + 3)//4)
    return min(c.cells, picture_graph.LARGEST_MAP // c.cells)


def memory(c, rows=None):
    """Estimate live tensors for one signature without backend-specific packing."""
    n, d, f = 4*c.cells, c.hidden, c.inner
    heads = picture_graph.map_heads(c)
    if rows is None:
        rows = picture_graph.map_rows(heads, n, c.forms)
    steps, count, gains = c.storage(*picture_graph.patch_shape(c))
    # Two interpolation matrices and four tables of rotary values.
    gains += 2*c.side**3 + 4*c.cells*c.head
    extra = len(c.deepstack)
    gains += picture_graph.mask_constants(c)
    if "picture_rotation.shared" in c.forms:
        gains += c.head
    # Allow a scale and a zero point per row even when equal lists share storage.
    scales = steps*12 if c.bits == 8 else 0
    stored = count*c.bits//8 + scales + 4*gains
    scores = heads*n*rows
    ports = c.cells*(4*(2+c.pixels+c.width) + 1)
    tiled = picture_graph.TILED.intersection(c.forms)
    step = c.cells if tiled else n
    cells = cell_rows(c)
    # Hold the state, normalized input and collected rows while projecting a part.
    # The full projection and bias can overlap without tiles. Rotation needs six rows of heads.
    projection = max(6*n*d, n*d + 6*step*d)
    feed = (3 if tiled else 2)*n*d + (4 if c.gated else 2)*step*f
    lookup = 2*cells*c.cells + 4*n*c.head
    learned = (2 if tiled else 1)*n*d + 3*4*cells*c.side**2
    merger = n*d + 3*4*cells*d + (c.cells + cells)*c.text
    working = picture_graph.workspace(c, scores, 5, projection, feed, lookup, learned, merger)
    if c.window and len(c.full) < c.layers:
        window = 4*c.window**2
        padded = c.windows*window
        local = padded*heads*picture_graph.map_rows(c.windows*heads, window, c.forms)
        working = max(working, 5*n*d + 4*padded*d + 2*local, 3*n*d + 4*step*f) + 2*padded + c.cells
        scores = max(scores if c.full else 0, local)
    # Both coordinate columns and their extents survive to the final position markers.
    live = ports + 4*(working + 2*c.cells + 2 + extra*c.cells*c.text)
    key = c.head + (4 if "picture_mask.in_scores" in c.forms else 0)
    largest = max(scores, 3*step*d, step*f, n*c.heads*key, 4*cells*c.side**2, cells*c.cells,
                  c.cells*c.pixels, c.cells*c.width)
    if c.window and len(c.full) < c.layers:
        largest = max(largest, padded*d)
    return dict(matrix_values=count, scale_bytes=scales, stored_bytes=stored, attention_bytes=4*scores,
                largest_bytes=4*largest, live_bytes=live, expanded_bytes=4*count, estimated_bytes=stored+live+4*count)

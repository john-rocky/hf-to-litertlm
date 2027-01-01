"""Read the picture tower of Qwen 3.5 and Qwen3-VL."""
from dataclasses import dataclass, replace
import math

from . import picture_graph, read_hf
from .errors import Refused
from .pixtral import positive

VL = "qwen3_vl", "qwen3_vl_vision"
KINDS = *VL, "qwen3_5", "qwen3_5_vision", "qwen3_5_moe", "qwen3_5_moe_vision"  # vision_config.model_type
TOWER = "visual."
PATCH, TABLE, MERGER = TOWER + "patch_embed.proj.weight", TOWER + "pos_embed.weight", TOWER + "merger."
WORD = "<|image_pad|>"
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

    @property
    def width(self):
        return (1 + len(self.deepstack))*self.text + 4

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

        yield from both(PATCH.removesuffix(".weight"), d, 3, 2, p, p)
        yield TABLE, (self.side**2, d)
        for i in range(self.layers):
            layer = TOWER + f"blocks.{i}."
            yield from both(layer + "norm1", d)
            yield from both(layer + "attn.qkv", 3*d, d)
            yield from both(layer + "attn.proj", d, d)
            yield from both(layer + "norm2", d)
            yield from both(layer + "mlp.linear_fc1", f, d)
            yield from both(layer + "mlp.linear_fc2", d, f)
        for name in (MERGER, *(merger(i) for i in range(len(self.deepstack)))):
            yield from both(name + "norm", d if name == MERGER else 4*d)
            yield from both(name + "linear_fc1", 4*d, 4*d)
            yield from both(name + "linear_fc2", t, 4*d)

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
    if extra := set(source) - set(names.split()):
        raise Refused(f"The Qwen picture encoder does not support the setting {min(extra)}. Choose a supported Qwen picture checkpoint or omit --pictures for text only.")


def fixed(source, **supported):
    for key, value in supported.items():
        if key in source:
            require(type(source[key]) is type(value) and source[key] == value, key)


def processor(folder, patch):
    """Mean and deviation of the pixels. The author's program scales a picture to a number of pixels, and the runtime to a number of cells."""
    image = None
    for path in ("processor_config.json", "preprocessor_config.json"):
        if image is None and (folder / path).is_file():
            found = read_hf.read_json(folder, path)
            require(isinstance(found, dict), path)
            image = found if path == "preprocessor_config.json" else found.get("image_processor")
    if not isinstance(image, dict):
        raise Refused("The Qwen picture encoder needs processor_config.json or preprocessor_config.json beside config.json.")
    known(image, """image_mean image_std image_processor_type processor_class patch_size temporal_patch_size merge_size size resample
          rescale_factor do_convert_rgb do_normalize do_rescale do_resize min_pixels max_pixels data_format input_data_format device
          disable_grouping return_tensors default_to_square do_center_crop do_pad crop_size pad_size image_seq_length transformers_version""")
    fixed(image, patch_size=patch, temporal_patch_size=2, merge_size=2, do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True, resample=3)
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
    kind = image.get("image_processor_type", "Qwen2VLImageProcessor")
    require(kind in ("Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast", "Qwen2VLImageProcessorPil"), "image_processor_type")
    require(math.isclose(positive(image.get("rescale_factor", 1/255), "rescale_factor"), 1/255, rel_tol=1e-7), "rescale_factor")
    rows = [image.get(key) for key in ("image_mean", "image_std")]
    for key, row in zip(("image_mean", "image_std"), rows):
        require(isinstance(row, list) and len(row) == 3 and all(type(x) in (float, int) and -1e38 < x < 1e38 for x in row), key)
    for x in rows[1]:
        positive(x, "image_std")
    return tuple(rows[0]), tuple(rows[1])


def settings(folder, decoder, cells, bits, smaller=()):
    outer = read_hf.read_json(folder, "config.json")
    v = outer["vision_config"]
    known(v, """model_type depth hidden_size num_heads intermediate_size hidden_act in_channels patch_size spatial_merge_size temporal_patch_size
          num_position_embeddings out_hidden_size deepstack_visual_indexes initializer_range rope_parameters rope_theta dtype torch_dtype
          head_dim num_attention_heads attention_dropout layer_norm_eps
          transformers_version _name_or_path architectures output_attentions output_hidden_states return_dict""")
    fixed(v, hidden_act="gelu_pytorch_tanh", in_channels=3, spatial_merge_size=2, temporal_patch_size=2, layer_norm_eps=1e-6)
    for key in ("depth", "hidden_size", "num_heads", "intermediate_size", "patch_size", "num_position_embeddings", "out_hidden_size"):
        require(type(v.get(key)) is int and v[key] > 0, key)
    require(v.get("hidden_act"), "hidden_act")
    vl = outer.get("model_type") == "qwen3_vl"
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
    rope = v.get("rope_parameters") or {}
    require(isinstance(rope, dict), "rope_parameters")
    known(rope, "rope_type type rope_theta")
    for key in ("rope_type", "type"):
        require(rope.get(key, "default") in ("default", "axial"), key)
    theta = positive(rope.get("rope_theta", v.get("rope_theta", 10000.)), "rope_theta")
    require(v.get("rope_theta", theta) == theta, "rope_theta")
    require(type(outer.get("image_token_id")) is int, "image_token_id")
    ids = {outer["image_token_id"]: "image_token_id"}
    tokens = []
    for key, word in (("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>"), ("video_token_id", "<|video_pad|>")):
        if key in outer:
            number = outer[key]
            require(type(number) is int and 0 <= number < decoder.vocab, key)
            if number in ids:
                raise Refused(f"Give {key} and {ids[number]} different token numbers.")
            ids[number] = key
            tokens.append((key, word, number))
    if cells > MOST:
        raise Refused(f"A Qwen picture can have at most {MOST:,} cells. Check --picture-cells.")
    return Vision(d, v["intermediate_size"], v["depth"], heads, v["patch_size"], side, theta, decoder.hidden,
                  *processor(folder, v["patch_size"]), outer["image_token_id"], cells, bits, smaller=tuple(smaller),
                  deepstack=tuple(indexes), name="Qwen3-VL" if vl else "Qwen 3.5", token_settings=tuple(tokens))


def cell_rows(c):
    """Bound the one-hot lookup width in rows, even for long, thin pictures."""
    return min(256, (c.cells + 3)//4) if picture_graph.TILED.intersection(c.forms) else c.cells


def memory(c, rows=None):
    """Estimate live tensors for one signature without backend-specific packing."""
    n, d, f = 4*c.cells, c.hidden, c.inner
    heads = picture_graph.map_heads(c)
    if rows is None:
        rows = picture_graph.map_rows(heads, n, c.forms)
    filters, pixels = picture_graph.patch_shape(c)
    steps = filters + 5*d + c.text + c.layers * (5*d + f)
    count = filters*pixels + d*c.side**2 + c.layers * (4*d*d + 2*d*f) + 16*d*d + 4*d*c.text
    gains = (9*d + f)*c.layers + filters + 6*d + c.text
    # Two interpolation matrices and four tables of rotary values.
    gains += 2*c.side**3 + 4*c.cells*c.head
    extra = len(c.deepstack)
    steps += extra * (4*d + c.text)
    count += extra * (16*d*d + 4*d*c.text)
    gains += extra * (12*d + c.text)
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
    feed = (3 if tiled else 2)*n*d + 2*step*f
    lookup = 2*cells*c.cells + 4*n*c.head
    learned = (2 if tiled else 1)*n*d + 3*4*cells*c.side**2
    merger = n*d + 3*4*cells*d + (c.cells + cells)*c.text
    working = picture_graph.workspace(c, scores, 5, projection, feed, lookup, learned, merger)
    # Both coordinate columns and their extents survive to the final position markers.
    live = ports + 4*(working + 2*c.cells + 2 + extra*c.cells*c.text)
    key = c.head + (4 if "picture_mask.in_scores" in c.forms else 0)
    largest = max(scores, 3*step*d, step*f, n*c.heads*key, 4*cells*c.side**2, cells*c.cells,
                  c.cells*c.pixels, c.cells*c.width)
    return dict(matrix_values=count, scale_bytes=scales, stored_bytes=stored, attention_bytes=4*scores,
                largest_bytes=4*largest, live_bytes=live, expanded_bytes=4*count, estimated_bytes=stored+live+4*count)

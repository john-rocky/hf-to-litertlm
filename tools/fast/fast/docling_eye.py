"""Fixed grids of square tiles for Granite Docling v2, InternVL, LLaVA, Idefics3 and SmolVLM."""
import json
import math
from itertools import groupby
from dataclasses import dataclass

from . import read_hf
from .errors import Refused, Unusable
from .given import opened
from .library_names import REMARKS
from .prompt_lengths import LENGTHS, SMALL
from .wholes import IDEFICS

KIND = "granite_docling"
EYE = "vision_model."
PATCH = EYE + "embeddings.patch_embedding"
TABLE = EYE + "embeddings.position_embedding.weight"
CONNECT = EYE + "connector."
COARSE = CONNECT + "coarse."
PROJECTION = "connector.modality_projection.proj.weight"
SKIPS = 19, 20, 25, 29, 31  # the sides at which the 32-bit fractions of PyTorch skip rows of the position table
FAKE, GLOBAL = "<fake_token_around_image>", "<global-img>"


def require(ok, key):
    if not ok:
        raise Refused(f"Check {key} against the picture checkpoint or omit --pictures.")


def fields(source, name, variable, /, **fixed):
    require(isinstance(source, dict), name)
    if extra := source.keys() - REMARKS - set(variable.split()) - fixed.keys():
        require(False, name + "." + min(extra))
    for key, value in fixed.items():
        actual = source.get(key)
        types = (int, float) if type(value) in (int, float) else (type(value),)
        require(type(actual) in types and actual == value, name + "." + key)


def processor(folder, size, cells, factor):
    spec = read_hf.read_json(folder, "processor_config.json")
    fields(spec, "processor_config", "image_processor", image_seq_len=cells, processor_class="GraniteDoclingProcessor")
    image = spec.get("image_processor")
    require(isinstance(image, dict), "image_processor")
    # The dense rule chooses a grid per page in Transformers. Here the file
    # fixes the grid, so accept only the two published rules and normal budget.
    fields({"max_tiles_per_side": 16, **image}, "image_processor", "size image_mean image_std",
           image_processor_type="GraniteDoclingImageProcessor", crop_to_patches=True, fine_route=False,
           do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True,
           min_patches=1, max_patches=32, max_tiles_per_side=16, dense_max_patches=54,
           dense_max_aspect=2.5, dense_max_scale=.75, dense_min_aspect=1.2 if factor == 4 else 0.,
           resample=3, rescale_factor=1/255)
    fields(image.get("size"), "image_processor.size", "", height=size, width=size)
    return normalization(image)


def normalization(image):
    for key in ("image_mean", "image_std"):
        values = image.get(key)
        require(isinstance(values, list) and len(values) == 3 and
                all(type(x) in (float, int) and -1e38 < x < 1e38 and (key != "image_std" or x > 0) for x in values), key)
    return tuple(image["image_mean"]), tuple(image["image_std"])


def both(name, *shape):
    yield name + ".weight", shape
    yield name + ".bias", shape[:1]


@dataclass(frozen=True)
class Vision:
    hidden: int
    inner: int
    heads: int
    layers: int
    epsilon: float
    size: int
    patch: int
    factor: int
    deepstack: tuple
    text: int
    multiplier: float
    image_id: int
    grid: tuple
    bits: int
    forms: frozenset
    mean: tuple
    std: tuple
    has_fine: bool
    page: tuple = ()
    name: str = "Granite Docling v2"
    automatic_grids: tuple = ()
    divisor = 1
    has_class = False
    llava = False
    joined = False
    prepared = False

    @property
    def idefics(self):
        return not (self.deepstack or self.has_class)

    @property
    def head(self):
        return self.hidden // self.heads

    @property
    def side(self):
        return self.size // self.patch

    @property
    def cells(self):
        return (self.side // self.factor)**2

    @property
    def image(self):
        return tuple(self.size*n for n in self.grid)

    @property
    def views(self):
        count = math.prod(self.grid)
        return count + (count > 1)

    @property
    def width(self):
        return 4*self.text + 4 if self.deepstack else self.text

    @property
    def slots(self):
        return len(self.page)

    def short(self, name):
        key = name.removeprefix("model.")
        if self.has_fine and key.startswith(CONNECT + "fine."):
            return None
        if key.startswith(EYE) or (self.idefics and key.startswith("connector.")):
            return key

    def encoder_shapes(self, count):
        d, f = self.hidden, self.inner
        for i in range(count):
            layer = EYE + f"encoder.layers.{i}."
            for norm in ("layer_norm1", "layer_norm2"):
                yield from both(layer + norm, d)
            if self.has_class and not self.llava:
                yield layer + "ls1", (d,)
                yield layer + "ls2", (d,)
            if self.joined:
                yield from both(layer + "self_attn.qkv", 3*d, d)
            for part in (("out",) if self.joined else ("q", "k", "v", "out")):
                yield from both(layer + "self_attn." + part + "_proj", d, d)
            yield from both(layer + "mlp.fc1", f, d)
            yield from both(layer + "mlp.fc2", d, f)

    def shapes(self):
        d, t = self.hidden, self.text
        merged = d*self.factor**2

        yield from both(PATCH, d, 3, self.patch, self.patch)
        if self.has_class:
            yield EYE + "embeddings.class_embedding", (1, 1, d)
            yield TABLE, (1, self.side**2+1, d)
        else:
            yield TABLE, (self.side**2, d)
        yield from self.encoder_shapes(self.layers)
        if self.has_class:
            yield from both("mlp1.0", merged)
            yield from both("mlp1.1", t, merged)
            yield from both("mlp1.3", t, t)
            return
        yield from both(EYE + "post_layernorm", d)
        if self.idefics:
            yield PROJECTION, (t, merged)
            return
        yield from both(CONNECT + "ln_in", d)
        yield COARSE + "projection.weight", (t, merged)
        yield from both(CONNECT + "ln_mid", t)
        yield CONNECT + "mlp_fc2.weight", (t, t)
        yield from both(CONNECT + "ln_out", t)
        for i in range(3):
            prefix = COARSE + f"deepstack_mergers.{i}."
            yield from both(prefix + "layer_norm", merged)
            yield from both(prefix + "linear_1", t, merged)
            yield from both(prefix + "linear_2", t, t)

    def replacement(self):
        """The processor writes a newline even after the last row."""
        rows, cols = self.grid
        cells = "<image>" * self.cells
        if self.views == 1 and self.idefics:
            yield from (FAKE, GLOBAL, cells, FAKE)
            return
        for r in range(1, rows+1):
            for col in range(1, cols+1):
                yield FAKE
                yield f"<row_{r}_col_{col}>"
                yield cells
            yield "\n"
        if self.views > 1:
            yield from ("\n", FAKE, GLOBAL, cells, FAKE)

    def token_ids(self, tokenizer, pieces):
        ids = tokenizer.ids
        require(ids.get("<image>") == self.image_id, "image_token_id and <image>")
        parts = list(self.replacement())
        for word in set(parts):
            if word == "\n":
                require("Ċ" in ids or word in ids, "the newline token")
            elif word in (FAKE, GLOBAL) and not (self.idefics and word == GLOBAL):
                require(word in ids, f"token {word!r} in the tokenizer")
            # Some tokenizers have no token for the place of a tile. The original program then writes its letters, and so does the file.
        page, *separate = tokenize(tokenizer, ["".join(parts), *pieces])
        runs = [len(list(group)) for token, group in groupby(page) if token == self.image_id]
        if runs != [self.cells]*self.views:
            raise Refused(f"The tokenizer must give {self.views} runs of {self.cells} consecutive <image> tokens per page.")
        return tuple(page), separate


def tokenize(tokenizer, texts, name="Granite Docling"):
    """Use exactly the tokenizer section written to the file, without loading the decoder weights."""
    from . import check_template, metadata
    from .check_original import in_own_process

    config = check_template.small_config(tokenizer.rows, 512)
    meta = metadata.LlmMetadata(max_num_tokens=config.cache)
    meta.llm_model_type.generic_model.SetInParent()
    meta.stop_tokens.add().token_ids.ids.append(0)
    sections = [("LlmMetadataProto", {}, meta.SerializeToString()), ("HF_Tokenizer_Zlib", {}, tokenizer.section())]
    with check_template.small_model(None, config, None, sections=sections) as path:
        found, error = in_own_process(check_template.__name__, path, "tokens", data=json.dumps(texts))
    if error or len(found) != len(texts):
        raise Refused(f"Check that LiteRT-LM can read the {name} tokenizer.")
    if not all(type(i) is int and 0 <= i < tokenizer.rows for row in found for i in row):
        raise Refused(f"Check the {name} picture token IDs or omit --pictures.")
    return found


def vision_settings(outer):
    from .hf_config import GENERATION, SILENT

    raw = outer.get("vision_config")
    require(isinstance(raw, dict), "vision_config")
    kind = outer["model_type"]
    require(raw.get("model_type") in (kind, kind+"_vision"), "vision_config.model_type")
    # Both vision classes use the same defaults when saved without unchanged fields.
    defaults = dict(hidden_size=1152, intermediate_size=3072, num_attention_heads=16, num_hidden_layers=12,
                    hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6, num_channels=3, pruned_heads={},
                    add_cross_attention=False, cross_attention_hidden_size=None, is_encoder_decoder=False)
    sizes = "hidden_size intermediate_size num_attention_heads num_hidden_layers image_size patch_size scale_factor"
    allowed = GENERATION | SILENT | {"size", "max_image_size", "use_base_siglip", "is_decoder", "old_vision_model_name",
                                     "tie_word_embeddings", "tie_encoder_decoder"}
    v = defaults | {"scale_factor": outer.get("scale_factor")} | raw
    fields(v, "vision_config", sizes + " layer_norm_eps " + " ".join(allowed),
           hidden_act="gelu_pytorch_tanh", num_channels=3, pruned_heads={}, is_encoder_decoder=False,
           add_cross_attention=False, cross_attention_hidden_size=None)
    for key in sizes.split():
        require(type(v.get(key)) is int and v[key] > 0, key)
    for key in ("use_base_siglip", "is_decoder", "tie_word_embeddings", "tie_encoder_decoder"):
        require(type(v.get(key, False)) is bool, "vision_config."+key)
    require(v["scale_factor"] == outer.get("scale_factor") and v["scale_factor"] in (2, 3, 4), "scale_factor")
    for key in ("size", "max_image_size"):
        if key in v:
            edge = v[key].get("longest_edge") if isinstance(v[key], dict) else None
            require(type(edge) is int and edge > 0 and len(v[key]) == 1, "vision_config."+key)
    return v


def settings(folder, decoder, a, outer):
    if outer.get("model_type") in IDEFICS:
        return idefics_settings(folder, decoder, a, outer)
    v = outer.get("vision_config")
    sizes = "hidden_size intermediate_size num_attention_heads num_hidden_layers image_size patch_size scale_factor"
    fields(v, "vision_config", sizes + " deepstack_visual_indexes use_fine_route layer_norm_eps dtype",
           model_type="granite_docling_vision", hidden_act="gelu_pytorch_tanh", num_channels=3,
           out_hidden_size=decoder.hidden, attention_dropout=0., initializer_range=.02)
    for key in sizes.split():
        require(type(v.get(key)) is int and v[key] > 0, key)
    require(v.get("dtype") in ("bfloat16", "float16", "float32"), "dtype")
    layers = v["num_hidden_layers"]
    taps = v.get("deepstack_visual_indexes")
    require(isinstance(taps, list) and len(taps) == 3 and all(type(i) is int for i in taps)
            and len(set(taps)) == 3 and 0 <= min(taps) and max(taps) < layers and decoder.layers >= 3, "deepstack_visual_indexes")
    size, patch, factor = v["image_size"], v["patch_size"], v["scale_factor"]
    fine = v.get("use_fine_route")
    require(factor in (2, 4) and type(fine) is bool, "scale_factor and use_fine_route")
    require(size % (patch*factor) == 0 and size <= 512 and size//patch <= 32, "image_size and patch_size")
    cells = (size//patch//factor)**2
    mean, std = processor(folder, size, cells, factor)
    grid = getattr(a, "picture_grid", None) or (3, 2)
    # The 2B output with a thumbnail and 32 detail tiles exceeds 256 MiB.
    limit = 30 if factor == 2 else 32
    if max(grid) > 16 or math.prod(grid) > limit:
        raise Unusable(f"Give --picture-grid at most {limit} tiles and at most 16 per side for Granite Docling.")
    return configured(decoder, a, outer, v, grid, mean, std, "Granite Docling v2", tuple(sorted(taps)),
                      float(outer["text_config"]["embedding_multiplier"]), fine)


def configured(decoder, a, outer, v, grid, mean, std, name, taps=(), multiplier=1., fine=False, automatic_grids=()):
    d, heads, layers = v["hidden_size"], v["num_attention_heads"], v["num_hidden_layers"]
    require(d % heads == 0 and decoder.hidden % 4 == 0, "num_attention_heads and out_hidden_size")
    eps = v.get("layer_norm_eps")
    require(type(eps) in (int, float) and 0 < eps < math.inf, "layer_norm_eps")
    size, patch, factor = v["image_size"], v["patch_size"], v["scale_factor"]
    image_id = outer.get("image_token_id")
    require(type(image_id) is int and 0 <= image_id < decoder.vocab, "image_token_id")
    cells = (size//patch//factor)**2
    forms = tile_forms(a, cells, name)
    return Vision(d, v["intermediate_size"], heads, layers, eps, size, patch, factor, taps, decoder.hidden,
                  multiplier, image_id, grid, a.picture_bits, forms, mean, std, fine, name=name, automatic_grids=automatic_grids)


def a4_grid(image, size):
    """Resize the long edge, round the short edge to even, then fill whole tiles."""
    spec = image.get("size")
    require(isinstance(spec, dict) and set(spec) == {"longest_edge"}, "size.longest_edge")
    h = spec["longest_edge"]
    require(type(h) is int and h > 0, "size.longest_edge")
    split = image.get("do_image_splitting")
    require(type(split) is bool, "do_image_splitting")
    if not split:
        return 1, 1
    w = int(h * (1240 / 1754))
    w = max(1, w + w % 2)
    if h > 4096:
        w, h = max(1, int(4096*(w/h))), 4096
    rows = math.ceil(h/size)
    return rows, max(1, math.ceil(int(rows*size*(w/h))/size))


QUESTION = 32  # tokens that the chat template and a short question need beside one picture


def shortest(room, lengths=None):
    """The shortest prompt graph of a new file with so much room."""
    return min(lengths or (LENGTHS if room > min(LENGTHS) else SMALL))


def usable(context, lengths=None):
    """The places that a prompt can fill. Its last call takes those of a whole graph."""
    n = shortest(context, lengths)
    return context//n*n


def no_room(rows, lengths=None):
    need = rows + QUESTION
    n = shortest(need, lengths)
    # A fixed context must be a multiple of four.
    least = max(64, -(-(-(-need//n)*n)//4)*4)
    return Unusable(f"One picture takes {rows} tokens, so use at least --context {least} or choose a smaller grid.")


def fitting_grids(grid, cells, context):
    """Try larger subgrids first, preferring the aspect ratio closest to A4 on ties. Several tiles leave room for the question and the answer."""
    rows, cols = grid
    room = min(512, context//4)
    # The published position marks go up to row six and column six.
    choices = [(r, s) for r in range(1, min(6, rows)+1) for s in range(1, min(6, cols)+1)
               if (r*s + (r*s > 1))*cells < context - room*(r*s > 1)]
    if not choices:
        # The tokenizer determines how much room the marks need on the smallest page.
        return ((1, 1),)
    return tuple(sorted(choices, key=lambda g: (-math.prod(g), abs(g[1]/g[0]-1240/1754))))


def idefics_settings(folder, decoder, a, outer):
    name = IDEFICS[outer["model_type"]]
    v = vision_settings(outer)
    size, patch, factor = v["image_size"], v["patch_size"], v["scale_factor"]
    side = size//patch
    require(size <= 512 and 0 < side <= 32 and side % factor == 0 and side not in SKIPS, "image_size and patch_size")
    cells = (side//factor)**2
    require(outer.get("image_seq_len", cells) == cells, "image_seq_len")
    processor = dict(processor_class=name+"Processor", image_seq_len=169)
    if (folder / "processor_config.json").is_file():
        saved = read_hf.read_json(folder, "processor_config.json")
        require(isinstance(saved, dict), "processor_config.json")
        processor.update(saved)
    fields(processor, "processor_config", "video_processor video_sampling video_token",
           processor_class=name+"Processor", image_seq_len=cells)
    image = read_hf.read_json(folder, "preprocessor_config.json")
    fields(image, "preprocessor_config", "size max_image_size image_mean image_std do_image_splitting video_sampling video_processor",
           image_processor_type=name+"ImageProcessor", processor_class=name+"Processor", do_pad=True,
           do_resize=True, do_convert_rgb=True, do_normalize=True, do_rescale=True, resample=1, rescale_factor=1/255)
    fields(image.get("max_image_size", {"longest_edge": 364}), "max_image_size", "", longest_edge=size)
    mean, std = normalization(image)
    default = a4_grid(image, size)
    grid = getattr(a, "picture_grid", None)
    choices = () if grid else fitting_grids(default, cells, opened(decoder.cache))
    grid = grid or choices[0]
    if max(grid) > 6:
        raise Unusable(f"Give --picture-grid at most 6 tiles per side for {name}.")
    return configured(decoder, a, outer, v, grid, mean, std, name, automatic_grids=choices)


def tile_forms(a, cells, name):
    if (not a.automatic_cells and a.picture_cells != (cells,)) or getattr(a, "picture_default", None) not in (None, cells):
        raise Unusable(f"Omit --picture-cells and --picture-default for {name} with {cells} cells per tile.")
    if "picture_numbers.half" in a.picture_forms:
        raise Unusable(f"Omit --form picture_numbers.half for {name}.")
    return a.picture_forms - {"picture_feed_forward.joined", "picture_rotation.shared", "picture_patches.one_filter", "picture_mask.in_scores"}

"""LLaVA vision settings, selected encoder depth and fixed page geometry."""
import math
from dataclasses import dataclass, replace

from . import docling_eye, read_hf
from .docling_eye import EYE, PATCH, TABLE, both, fields, normalization, require, tile_forms
from .errors import Refused, Unusable
from .given import opened
from .wholes import LLAVA, llava_image_id

ONE = "llava_onevision"
NEXT = "llava_next"
PROJECT = "multi_modal_projector."
LINE = "image_newline"
NAMES = {ONE: "LLaVA-OneVision", NEXT: "LLaVA-NeXT", "llava": "LLaVA"}


@dataclass(frozen=True)
class Vision(docling_eye.Vision):
    kind: str = "llava"
    depth: int = 0  # Check the whole checkpoint even when the graph stops early.
    llava = True
    idefics = False

    @property
    def has_class(self):
        return self.kind != ONE

    @property
    def views(self):
        # A single picture gets an overview even when the grid has just one tile.
        return 1 if self.kind == "llava" else 1 + math.prod(self.grid)

    @property
    def detail(self):
        h, w = (n*self.side for n in self.grid)
        ratio = math.sqrt(h*w/(9*self.cells))
        if self.kind == ONE and ratio > 1.1:
            return int(h//ratio), int(w//ratio)
        return h, w

    @property
    def slots(self):
        if self.kind == "llava":
            return self.cells
        h, w = self.detail
        return self.cells + h*(w+1)

    def short(self, name):
        key = name.removeprefix("model.")
        if key.startswith("vision_tower."):
            return EYE + key.removeprefix("vision_tower.").removeprefix(EYE)
        if key.startswith((PROJECT, LINE)):
            return key

    def tower_shapes(self, used):
        d = self.hidden
        yield PATCH+".weight", (d, 3, self.patch, self.patch)
        if self.has_class:
            yield EYE+"embeddings.class_embedding", (d,)
            yield from both(EYE+"pre_layrnorm", d)
        else:
            yield PATCH+".bias", (d,)
        yield TABLE, (self.side**2 + self.has_class, d)
        yield from self.encoder_shapes(self.layers if used else self.depth)
        if not used:
            yield from both(EYE+"post_layernorm", d)

    def shapes(self, *, used=False):
        yield from self.tower_shapes(used)
        yield from both(PROJECT+"linear_1", self.text, self.hidden)
        yield from both(PROJECT+"linear_2", self.text, self.text)
        if self.kind != "llava":
            yield LINE, (self.text,)


def resolutions(outer, size):
    kind = outer["model_type"]
    points = outer.get("image_grid_pinpoints")
    if points is None:
        if kind == ONE:
            points = [[384*r, 384*s] for r in range(1, 7) for s in range(1, 7)]
        elif kind == NEXT:
            points = [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]
        else:
            return []
    require(isinstance(points, list) and points and all(
        isinstance(p, list) and len(p) == 2 and all(type(n) is int and 0 < n <= 6*size and n % size == 0 for n in p)
        for p in points), "image_grid_pinpoints")
    return points


def choose_grid(c, points, requested, context, lengths=None):
    """Maximize useful A4 pixels, breaking ties by least wasted area in file order."""
    def score(p):
        h, w = p
        scale = min(h/1754, w/1240)
        used = min(int(1754*scale)*int(1240*scale), 1754*1240)
        return used, used-h*w

    choices = [(1, 1)] if c.kind == "llava" else [(h//c.size, w//c.size) for h, w in sorted(points, key=score, reverse=True)]
    if requested:
        if c.kind == "llava" and requested != (1, 1):
            raise Unusable("Use --picture-grid 1x1 for single-view LLaVA.")
        # An exact pinpoint has full coverage and zero waste, so it always wins.
        if requested not in choices:
            names = ", ".join(f"{h}x{w}" for h, w in sorted(set(choices)))
            raise Unusable(f"Choose --picture-grid for {c.name} from {names}.")
        choices = [requested]
    for grid in choices:
        trial = replace(c, grid=grid)
        # Both the projected tiles and the final rows must fit in 256 MiB.
        if max(trial.views*trial.cells, trial.slots)*trial.width*4 > 256 << 20:
            if requested:
                raise Unusable("Reduce --picture-grid to keep each LLaVA tensor within 256 MiB.")
            continue
        # A grid of several tiles leaves room for the question and the answer.
        room = docling_eye.QUESTION if requested or grid == (1, 1) else max(docling_eye.QUESTION, min(256, context//4))
        if trial.slots + room <= context and trial.slots + docling_eye.QUESTION <= docling_eye.usable(context, lengths):
            return trial
    if not requested and (1, 1) not in choices:
        raise Unusable(f"No {c.name} grid fits. Increase --context or choose a grid from image_grid_pinpoints with --picture-grid.")
    raise docling_eye.no_room(trial.slots, lengths)


def processor(folder, kind, size, patch, strategy, points):
    name = LLAVA[kind]
    spec = read_hf.read_json(folder, "processor_config.json")
    image = read_hf.read_json(folder, "preprocessor_config.json")
    require(isinstance(image, dict) and isinstance(spec, dict), "the processor settings")
    extra = {}
    if kind == ONE:
        spec = {"vision_aspect_ratio": "anyres_max_9", **spec}
        extra.update(num_image_tokens=(size//patch)**2, vision_aspect_ratio="anyres_max_9")
    else:
        extra.update(num_additional_image_tokens=1, patch_size=patch)
    fields({"image_token": "<image>", **spec}, "processor_config", "video_token video_processor",
           processor_class=name+"Processor", vision_feature_select_strategy=strategy, image_token="<image>", **extra)
    square = dict(height=size, width=size)
    layout = {}
    if kind != "llava":
        layout.update(do_pad=True, image_grid_pinpoints=points)
    if kind == NEXT:
        image = {"aspect_ratio_setting": "anyres", **image}
        layout.update(aspect_ratio_setting="anyres")
    if kind != ONE:
        layout.update(do_center_crop=True, crop_size=square)
    fields(image, "preprocessor_config", "image_mean image_std",
           processor_class=name+"Processor", image_processor_type=("CLIP" if kind == "llava" else name)+"ImageProcessor",
           do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True, resample=3, rescale_factor=1/255,
           size=square if kind == ONE else dict(shortest_edge=size), **layout)
    return normalization(image)


def vision_settings(outer):
    siglip = outer["model_type"] == ONE
    raw = outer.get("vision_config")
    # Only an absent subconfig gets the wrapper's vision dimensions.
    if raw is None:
        raw = dict(hidden_size=1152 if siglip else 1024, intermediate_size=4304 if siglip else 4096,
                   image_size=384 if siglip else 336, patch_size=14, num_hidden_layers=26 if siglip else 24,
                   num_attention_heads=16)
        if siglip:
            raw["vision_use_head"] = False
    require(isinstance(raw, dict), "vision_config")
    # CLIPVisionConfig and SiglipVisionConfig supply the activation and epsilon.
    model = "siglip_vision_model" if siglip else "clip_vision_model"
    activation = "gelu_pytorch_tanh" if siglip else "quick_gelu"
    v = dict(model_type=model, layer_norm_eps=1e-6 if siglip else 1e-5, hidden_act=activation,
             num_channels=3, image_size=224, patch_size=16 if siglip else 32, hidden_size=768,
             num_attention_heads=12, num_hidden_layers=12, intermediate_size=3072) | raw
    sizes = "hidden_size intermediate_size num_attention_heads num_hidden_layers image_size patch_size"
    remarks = " layer_norm_eps dtype torch_dtype transformers_version attention_dropout initializer_range initializer_factor projection_dim vocab_size"
    if siglip:
        require(v.pop("vision_use_head", True) is False, "vision_use_head")
    fields(v, "vision_config", sizes + remarks, model_type=model, num_channels=3, hidden_act=activation)
    for key in sizes.split():
        require(type(v[key]) is int and v[key] > 0, key)
    d, inner, heads, depth, size, patch = (v[k] for k in sizes.split())
    require(d % heads == 0, "num_attention_heads")
    require(size <= 512 and 0 < size//patch <= 32, "image_size and patch_size")
    eps = v["layer_norm_eps"]
    require(type(eps) in (float, int) and 0 < eps < math.inf, "layer_norm_eps")
    return d, inner, heads, depth, size, patch, eps


def settings(folder, decoder, a, outer):
    kind = outer["model_type"]
    siglip = kind == ONE
    name = NAMES[kind]
    d, inner, heads, depth, size, patch, eps = vision_settings(outer)
    # hidden_states[0] is the input to the first block, before any residual.
    index = outer.get("vision_feature_layer", -1 if siglip else -2)
    if type(index) is not int:
        raise Refused("Choose one integer for vision_feature_layer or omit --pictures.")
    layers = index if index >= 0 else depth+1+index
    require(0 <= layers <= depth, "vision_feature_layer")
    strategy = "full" if siglip else "default"
    cells = (size//patch)**2
    for key, value in dict(vision_feature_select_strategy=strategy, multimodal_projector_bias=True, projector_hidden_act="gelu",
                           vision_aspect_ratio="anyres_max_9", image_seq_length=cells, use_image_newline_parameter=True).items():
        actual = outer.get(key, value)
        require(type(actual) is type(value) and actual == value, key)
    image_id = llava_image_id(outer)
    require(0 <= image_id < decoder.vocab, "image_token_index")
    points = resolutions(outer, size)
    mean, std = processor(folder, kind, size, patch, strategy, points)
    c = Vision(d, inner, heads, layers, eps, size, patch, 1, (), decoder.hidden, 1., image_id, (1, 1),
               a.picture_bits, tile_forms(a, cells, name), mean, std, False, name=name, kind=kind, depth=depth)
    return choose_grid(c, points, getattr(a, "picture_grid", None), opened(decoder.cache), getattr(a, "prompt_lengths", None))

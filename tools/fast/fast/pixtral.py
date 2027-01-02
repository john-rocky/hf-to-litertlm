"""Read the Pixtral tower and the projector of a Mistral model."""
from dataclasses import dataclass, replace
import math

import numpy as np

from . import read_hf
from .errors import Refused
from .library_names import REMARKS

TOWER = "vision_tower."
PROJECTOR = "multi_modal_projector."
CONV = TOWER + "patch_conv.weight"
MERGE = PROJECTOR + "patch_merger.merging_layer.weight"
OTHER_NAMES = {"vision_encoder.": TOWER, "vision_projection.": PROJECTOR}  # LightOnOCR


@dataclass(frozen=True)
class Vision:
    hidden: int
    inner: int
    layers: int
    heads: int
    patch: int
    theta: float
    epsilon: float
    text: int
    projector_eps: float
    mean: tuple
    std: tuple
    words: tuple
    image_id: int
    cells: int
    bits: int
    name: str = "Pixtral"
    smaller: tuple = ()
    forms: frozenset[str] = frozenset()

    divisor: int = 1
    route: int = 1
    up_divisor: int = 1
    lighton: bool = False

    def graphs(self):
        if not self.smaller:
            return [("serving_default", self)]
        return [(f"vision_{n}", replace(self, cells=n, smaller=())) for n in (*self.smaller, self.cells)]

    @property
    def slots(self):
        # Even a single column that fills the budget needs a mark on every line.
        return 2 * self.cells

    @property
    def head(self):
        return self.hidden // self.heads

    @property
    def pixels(self):
        return 3 * (2 * self.patch) ** 2

    @staticmethod
    def short(name):
        name = name.removeprefix("model.")
        for theirs, ours in OTHER_NAMES.items():
            if name.startswith(theirs):
                name = ours + name.removeprefix(theirs)
        return name if name.startswith((TOWER, PROJECTOR)) else None

    def shapes(self):
        d, f, t = self.hidden, self.inner, self.text
        yield CONV, (d, 3, self.patch, self.patch)
        yield TOWER + "ln_pre.weight", (d,)
        for i in range(self.layers):
            layer = TOWER + f"transformer.layers.{i}."
            for norm in ("attention_norm", "ffn_norm"):
                yield layer + norm + ".weight", (d,)
            for name in "qkvo":
                yield layer + "attention." + name + "_proj.weight", (d, d)
            for name in ("gate", "up", "down"):
                yield layer + "feed_forward." + name + "_proj.weight", (d, f) if name == "down" else (f, d)
        yield PROJECTOR + "norm.weight", (d,)
        yield MERGE, (d, 4*d)
        yield PROJECTOR + "linear_1.weight", (t, d)
        yield PROJECTOR + "linear_2.weight", (t, t)

    def token_ids(self, tokenizer):
        ids = tuple(tokenizer.ids.get(word) for word in self.words)
        if None in ids or ids[0] != self.image_id or len(set(ids)) != 3:
            raise Refused("Check image_token_index and the three picture tokens in the processor and tokenizer.")
        return ids


def require(condition, key):
    if not condition:
        raise Refused(f"Check {key} for the Pixtral picture encoder.")


def fixed(source, **supported):
    for key, value in supported.items():
        if key in source:
            require(type(source[key]) is type(value) and source[key] == value, key)


def known(source, names):
    if extra := set(source) - REMARKS - set(names.split()):
        raise Refused(f"The Pixtral encoder does not support the setting {min(extra)}.")


def positive(x, key):
    limits = np.finfo("f4")
    if type(x) not in (float, int) or not float(limits.tiny) <= x <= float(limits.max):
        raise Refused(f"The picture encoder needs a positive, finite 32-bit value for {key}.")
    return x


def image_settings(folder):
    """Read separate and nested image settings, including any explicit pixel scale."""
    for filename in ("processor_config.json", "preprocessor_config.json"):
        if not (folder / filename).is_file():
            continue
        spec = read_hf.read_json(folder, filename)
        if not isinstance(spec, dict):
            raise Refused(f"Expected an object in {filename}.")
        for image in (spec, spec.get("image_processor")):
            if image is None:
                continue
            if not isinstance(image, dict):
                raise Refused(f"Expected an image_processor object in {filename}.")
            value = image.get("rescale_factor", 1/255)
            if type(value) not in (int, float) or not 0 < value < 1 or not math.isclose(value, 1/255, rel_tol=1e-7):
                raise Refused(f"The picture encoder needs rescale_factor equal to 1/255 in {filename}.")
            if image.get("resample", 3) != 3:
                raise Refused(f"The picture encoder needs bicubic resampling (resample 3) in {filename}.")
            if image.get("do_center_crop") is not None and image["do_center_crop"] is not False:
                raise Refused(f"The picture encoder cannot crop the center. Check do_center_crop in {filename}.")
            yield image


def processor(folder, patch):
    path = "processor_config.json"
    if not (folder / path).is_file():
        raise Refused("The Pixtral encoder needs processor_config.json beside config.json.")
    settings = read_hf.read_json(folder, path)
    require(isinstance(settings, dict), path)
    known(settings, """processor_class image_processor image_token image_break_token image_end_token
          spatial_merge_size patch_size chat_template tokenizer_class transformers_version""")
    fixed(settings, processor_class="PixtralProcessor", spatial_merge_size=2, patch_size=patch)
    image = settings.get("image_processor")
    if image is None and (folder / "preprocessor_config.json").is_file():
        image = read_hf.read_json(folder, "preprocessor_config.json")
    require(isinstance(image, dict), "image_processor")
    known(image, """image_mean image_std image_processor_type processor_class patch_size size resample
          rescale_factor do_center_crop do_convert_rgb do_pad do_normalize do_rescale do_resize
          crop_size pad_size data_format input_data_format device disable_grouping image_seq_length
          return_tensors default_to_square transformers_version""")
    fixed(image, processor_class="PixtralProcessor", patch_size=patch, do_convert_rgb=True,
          do_normalize=True, do_rescale=True, do_resize=True)
    require(image.get("image_processor_type", "PixtralImageProcessor") in
            ("PixtralImageProcessor", "PixtralImageProcessorFast", "PixtralImageProcessorPil"), "image_processor_type")
    for key in ("do_center_crop", "do_pad"):
        require(image.get(key) is None or image[key] is False, key)
    require(image.get("data_format", "channels_first") in ("channels_first", None), "data_format")
    if "size" in image:
        size = image["size"]
        require(isinstance(size, dict) and set(size) == {"longest_edge"} and
                type(size["longest_edge"]) is int and size["longest_edge"] > 0, "image_processor.size")
    require(image.get("resample", 3) == 3, "resample")
    require(math.isclose(positive(image.get("rescale_factor", 1/255), "rescale_factor"), 1/255, rel_tol=1e-7), "rescale_factor")
    mean, std = image.get("image_mean"), image.get("image_std")
    for name, row in (("image_mean", mean), ("image_std", std)):
        require(isinstance(row, list) and len(row) == 3 and
                all(type(x) in (float, int) and -1e38 < x < 1e38 for x in row), name)
    for x in std:
        positive(x, "image_std")
    words = tuple(settings.get(k) for k in ("image_token", "image_break_token", "image_end_token"))
    require(all(isinstance(word, str) and word.strip() for word in words) and len(set(words)) == 3, "picture tokens")
    return tuple(mean), tuple(std), words


def settings(folder, decoder, cells, bits, smaller=()):
    outer = read_hf.read_json(folder, "config.json")
    v = outer.get("vision_config")
    if outer.get("model_type") != "mistral3" or not isinstance(v, dict) or v.get("model_type") != "pixtral":
        raise Refused("Check vision_config. Use --pictures with Pixtral, LightOn OCR, Qwen 3.5, Qwen3-VL, MiniCPM-V, MiniCPM-OCR, DeepSeek-OCR, Unlimited-OCR or Unlimited-SVG.")
    fixed(outer, spatial_merge_size=2, projector_hidden_act="gelu", multimodal_projector_bias=False, vision_feature_layer=-1)
    known({k for k in outer if k.startswith(("vision_", "projector_", "multimodal_", "image_"))},
          "vision_config vision_feature_layer projector_hidden_act multimodal_projector_bias image_token_index image_token_id")
    known(v, """model_type head_dim hidden_size num_hidden_layers num_attention_heads intermediate_size
          hidden_act num_channels patch_size image_size rope_parameters rope_theta rms_norm_eps
          attention_bias mlp_bias attention_dropout initializer_range dtype torch_dtype transformers_version
          _name_or_path architectures output_attentions output_hidden_states return_dict""")
    fixed(v, hidden_act="silu", num_channels=3, attention_bias=False, mlp_bias=False)
    for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size", "patch_size"):
        require(type(v.get(key)) is int and v[key] > 0, key)
    d, heads, patch = v["hidden_size"], v["num_attention_heads"], v["patch_size"]
    if "image_size" in v:
        require(type(v["image_size"]) is int and v["image_size"] >= patch, "image_size")
    require(d % (4 * heads) == 0, "hidden_size and num_attention_heads")
    fixed(v, head_dim=d // heads)
    rope = v.get("rope_parameters", {})
    require(isinstance(rope, dict), "rope_parameters")
    known(rope, "rope_type type rope_theta")
    for key in ("rope_type", "type"):
        require(rope.get(key, "default") in ("default", "axial"), key)
    theta = positive(rope.get("rope_theta", v.get("rope_theta")), "rope_theta")
    require(v.get("rope_theta", theta) == theta, "rope_theta")
    eps = positive(v.get("rms_norm_eps", 1e-5), "rms_norm_eps")
    word = [outer[key] for key in ("image_token_index", "image_token_id") if key in outer]
    require(len(word) == 1 and type(word[0]) is int, "image_token_index")
    require(0 < cells and 2 * cells * 3 * (2*patch)**2 < 2**29, "--picture-cells")  # the pixels go in as one tensor of 32-bit numbers
    return Vision(d, v["intermediate_size"], v["num_hidden_layers"], heads, patch, theta, eps,
                  decoder.hidden, decoder.norm_eps, *processor(folder, patch), word[0], cells, bits, smaller=tuple(smaller),
                  lighton="LightOnOCRForConditionalGeneration" in outer.get("architectures", ()))


class Weights:
    """Check all headers together and read one tensor at a time, including a convolution with four or five axes."""

    def __init__(self, config, tensors):
        self.entries = {}
        sizes = dict(config.shapes())
        for name, entry in tensors.items():
            short = config.short(name)
            if short in self.entries:
                raise Refused(f"The checkpoint holds the picture weight {short} twice.")
            if short:
                shape = sizes.pop(short, None)
                if shape is None:
                    raise Refused(f"Unexpected {config.name} weight {name}.")
                if entry[1] not in ("F32", "F16", "BF16") or tuple(entry[2]) != shape:
                    raise Refused(f"{config.name} needs a floating point {name} of shape {list(shape)}.")
                self.entries[short] = entry
        if sizes:
            raise Refused(f"The {config.name} checkpoint lacks {min(sizes)}.")

    def __getitem__(self, name):
        path, kind, shape, offset = self.entries[name]
        rows = math.prod(shape[:-1])
        w = read_hf.Weight(path, name, kind, (rows, shape[-1]), offset)
        x = w.rows(0, rows).reshape(shape)
        if not np.isfinite(x).all():
            raise Refused(f"The picture weight {name} has a nonfinite value.")
        return x

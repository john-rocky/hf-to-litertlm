"""Read the picture encoder of dots.ocr. It takes cells in the order of Qwen2-VL, but every patch sees the whole picture, and a picture's tokens
stand in the text like words, at one position after the other."""
from dataclasses import dataclass

from . import qwen_eye, read_hf
from .errors import Refused
from .pixtral import positive

KIND, NAME = "dots_ocr", "DotsOCRForCausalLM"
TOWER = "vision_tower."
PATCH = TOWER + "patch_embed.patchifier.proj."
FIRST, LAST, MERGER = TOWER + "patch_embed.patchifier.norm", TOWER + "post_trunk_norm", TOWER + "merger."
WORDS = "<|imgpad|>", "<|img|>", "<|endofimg|>"
PAGE = 59 * 84        # cells of an upright A4 page at 200 dots per inch: its 1,654 by 2,339 pixels, rounded to 1,652 by 2,352
LONG = 16384          # tokens of a context with room for such a page and a long reply
MERGER_EPSILON = 1e-6
THETA = 10000.0
# What the author's configuration class takes for a key that is not written.
OUTER = dict(image_token_id=151665, video_token_id=151656)
DEFAULTS = dict(embed_dim=1536, hidden_size=1536, intermediate_size=4224, num_hidden_layers=42, num_attention_heads=12, num_channels=3,
                patch_size=14, spatial_merge_size=2, temporal_patch_size=1, rms_norm_eps=1e-5, use_bias=False, is_causal=False, post_norm=True,
                attn_implementation="flash_attention_2", initializer_range=.02, init_merger_std=.02, gradient_checkpointing=False)
ATTENTION = "eager", "eager_v2", "flash_attention_2", "sdpa", "ascend_fa"  # five ways to compute the same numbers
REMARKS = """model_type dtype torch_dtype transformers_version _name_or_path architectures _attn_implementation_autoset
             output_attentions output_hidden_states return_dict"""


@dataclass(frozen=True)
class Vision(qwen_eye.Vision):
    words: tuple = WORDS[:1]
    name: str = "dots.ocr"
    tail = 0
    gated = True
    listed_questions = True

    @staticmethod
    def short(name):
        return name if name.startswith(TOWER) else None

    def shapes(self):
        d, f, p = self.hidden, self.inner, self.patch
        yield PATCH + "weight", (d, 3, p, p)
        yield PATCH + "bias", (d,)
        yield FIRST + ".weight", (d,)
        for i in range(self.layers):
            layer = TOWER + f"blocks.{i}."
            yield layer + "norm1.weight", (d,)
            yield layer + "attn.qkv.weight", (3*d, d)
            yield layer + "attn.proj.weight", (d, d)
            yield layer + "norm2.weight", (d,)
            yield layer + "mlp.fc1.weight", (f, d)
            yield layer + "mlp.fc2.weight", (d, f)
            yield layer + "mlp.fc3.weight", (f, d)
        yield LAST + ".weight", (d,)
        for part, *shape in (("ln_q", d), ("mlp.0", 4*d, 4*d), ("mlp.2", self.text, 4*d)):
            yield MERGER + part + ".weight", tuple(shape)
            yield MERGER + part + ".bias", (shape[0],)

    def storage(self, filters, pixels):
        shapes = [shape for name, shape in self.shapes() if name != PATCH + "weight"]
        matrices = [(filters, pixels), *(s for s in shapes if len(s) == 2)]
        gains = filters - self.hidden + sum(s[0] for s in shapes if len(s) == 1)  # one bias for every row of the filter
        return sum(rows for rows, _ in matrices), sum(rows * columns for rows, columns in matrices), gains

    def token_ids(self, tokenizer):
        if tokenizer.ids.get(WORDS[0]) != self.image_id:
            raise Refused(f"Check image_token_id and the token {WORDS[0]} in the tokenizer.")
        for word in WORDS[1:]:
            if word not in tokenizer.ids:
                raise Refused(f"The tokenizer needs the token {word} beside a picture.")
        for key, word, number in self.token_settings:
            if tokenizer.ids.get(word, number) != number:
                raise Refused(f"Check {key} against {word} in the tokenizer.")
        return (self.image_id,)


def require(condition, key):
    if not condition:
        raise Refused(f"Check {key} for the dots.ocr picture encoder.")


def usual_cells(context):
    """A page takes at most half of the context. The other half is for the prompt and the reply."""
    return min(PAGE, context // 2)


def small_print(c, usual, context):
    """What to do for a page of full size when a request that names no size gets fewer cells."""
    larger = next((size for size in (*c.smaller, c.cells) if PAGE <= size < context), None)
    if larger:
        return (f"This file takes {usual:,} unless a program asks for more: set max_vision_tokens_per_image={larger} for the engine "
                f"and visual_token_budget={larger} for the conversation")
    return f"For small print, add --context {max(LONG, context)} --picture-cells {PAGE}"


def page_words(c, usual, context):
    if c.cells >= context:
        yield f"look at   A picture can fill the context of {context:,} tokens. Use fewer cells or a longer context."
    else:
        yield f"context   a picture takes up to {c.cells:,} of {context:,} tokens and leaves {context - c.cells:,} for the prompt and the reply"
    yield (f"pictures  The number of cells is a budget: the runtime scales each page to at most {usual:,} cells of 28 by 28 pixels, so a larger page shrinks. "
           f"With {PAGE:,} cells, an A4 page at 200 dots per inch loses nothing if it has exactly 1,652 by 2,352 pixels.")
    if usual < PAGE:
        yield (f"look at   An A4 page at 200 dots per inch, as the model's authors advise, has {PAGE:,} cells. {small_print(c, usual, context)}. "
               "That takes more time and memory")
    yield ("prompt    Write it as in the inline Transformers example on the model's page, not as in the vLLM set-up of its evaluation: "
           "first the page, then the text of the prompt with its line breaks.")


def talks():
    """Prompts with line breaks around the page. The author's template writes a space in front of such a message and no mark of its role."""
    page = dict(type="image", path="/a file")
    found = {
        "a page and a prompt that begins with a line break": (page, "\nRead this page."),
        "a page, a line break and a prompt that ends with one": (page, "\n", "Read this page.\n"),
        "a prompt with a line break at its end and a page": ("Read this page.\n", page),
        "a page between line breaks": ("\n", page, "\n\n1. Bbox format: [x1, y1, x2, y2]\n    - Table: Format its text as HTML.\n"),
    }

    def said(role, *parts):
        return dict(role=role, content=[dict(type="text", text=part) if isinstance(part, str) else part for part in parts])

    first = [said("user", page, "Read this page."), said("assistant", "A list.")]
    return {what: [said("user", *parts)] for what, parts in found.items()} | {
        "a question with a line break behind a page": [*first, said("user", "\nAnd now?")],
        "a question in two parts behind a page": [*first, said("user", "And now?", "\nRead on.")],
        "a third question behind a page": [*first, said("user", "And now?"), said("assistant", "A table."), said("user", "And then?")],
    }


def shared(check, *given, **named):
    """A check written for the Qwen encoders. Its refusal names this kind."""
    try:
        return check(*given, **named)
    except Refused as error:
        raise Refused(str(error).replace("Qwen picture", "dots.ocr picture")) from None


def processor(folder, patch, sizes):
    """The settings of the Qwen2-VL processor, which here takes one frame and not two."""
    image = dict(shared(qwen_eye.image_settings, folder))
    code = image.pop("auto_map", None)
    require(code in (None, {"AutoProcessor": "configuration_dots.DotsVLProcessor"}), "auto_map in preprocessor_config.json")
    require(image.get("processor_class", "DotsVLProcessor") == "DotsVLProcessor", "processor_class")
    require(image.get("temporal_patch_size") == 1, "temporal_patch_size in preprocessor_config.json")
    require(image.get("size") is None, "size in preprocessor_config.json")
    for key in ("min_pixels", "max_pixels"):
        require(image.get(key) is not None, key)
    return shared(qwen_eye.pixel_scale, image, patch, sizes=sizes, frames=1)


def settings(folder, decoder, cells, bits, smaller=()):
    outer = OUTER | read_hf.read_json(folder, "config.json")
    given = outer.get("vision_config")
    if given is None:
        given = {}
    require(isinstance(given, dict), "vision_config")
    if extra := given.keys() - DEFAULTS.keys() - set(REMARKS.split()):
        raise Refused(f"Leave out --pictures because the dots.ocr picture encoder does not support {min(extra)}.")
    v = DEFAULTS | given
    require(v.get("model_type", "dots_vit") == "dots_vit", "vision_config.model_type")
    require(v["attn_implementation"] in ATTENTION, "attn_implementation")
    for key in ("num_channels", "spatial_merge_size", "temporal_patch_size", "use_bias", "is_causal", "post_norm"):
        require(type(v[key]) is type(DEFAULTS[key]) and v[key] == DEFAULTS[key], key)
    for key in ("embed_dim", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size"):
        require(type(v[key]) is int and v[key] > 0, key)
    d, heads = v["embed_dim"], v["num_attention_heads"]
    require(d % (4 * heads) == 0, "embed_dim and num_attention_heads")
    require(v["hidden_size"] == decoder.hidden, "hidden_size in vision_config")
    number = outer["image_token_id"]
    require(type(number) is int and 0 <= number < decoder.vocab, "image_token_id")
    mean, std = processor(folder, v["patch_size"], (*smaller, cells))
    # The position of a token turns every pair of its head, where Qwen2-VL shares the pairs among three positions.
    return Vision(hidden=d, inner=v["intermediate_size"], layers=v["num_hidden_layers"], heads=heads, patch=v["patch_size"], side=0, theta=THETA,
                  text=decoder.hidden, mean=mean, std=std, image_id=number, cells=cells, bits=bits, epsilon=positive(v["rms_norm_eps"], "rms_norm_eps"),
                  smaller=tuple(smaller), token_settings=shared(qwen_eye.token_settings, outer, decoder), sections=(decoder.head_dim // 2, 0, 0))

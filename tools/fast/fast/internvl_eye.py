"""InternVL checkpoint names, fixed tile grid and processor settings."""
import math
from dataclasses import dataclass

from . import docling_eye, read_hf
from .docling_eye import EYE, TABLE
from .errors import Refused, Unusable
from .given import opened
from .library_names import REMARKS

PROJECT = "mlp1."
IMAGE = "<IMG_CONTEXT>"


def require(ok, key):
    if not ok:
        raise Refused(f"Check {key} against the InternVL checkpoint or omit --pictures.")


def fields(source, name, variable, **fixed):
    """Check optional switches too, including those omitted by Transformers."""
    require(isinstance(source, dict), name)
    if extra := source.keys() - REMARKS - set(variable.split()) - fixed.keys():
        require(False, name + "." + min(extra))
    for key, value in fixed.items():
        actual = source.get(key, value)
        require(actual == value and isinstance(actual, bool) == isinstance(value, bool), name + "." + key)


def grids(limit, least=1):
    return sorted(((r, s) for r in range(1, limit+1) for s in range(1, limit//r+1) if r*s >= least), key=math.prod)


def grid_for(width, height, size=448, limit=12, least=1):
    """Nearest width/height, preferring more detail only for a large enough picture."""
    best = math.inf
    for rows, cols in grids(limit, least):
        gap = abs(width/height - cols/rows)
        if gap < best or gap == best and width*height > size*size*rows*cols/2:
            best, chosen = gap, (rows, cols)
    return chosen


def shapes_for(grid, size, limit, least=1):
    rows, cols = grid
    ratios = sorted({s/r for r, s in grids(limit, least)})
    i = ratios.index(cols/rows)
    low = (ratios[i-1]+ratios[i])/2 if i else 0
    high = (ratios[i+1]+ratios[i])/2 if i+1 < len(ratios) else math.inf
    same = [r*s for r, s in grids(limit, least) if r*cols == s*rows]
    j = same.index(rows*cols)
    area = f", area > {same[j]*size**2//2} px" if j else ""
    if j+1 < len(same):
        area += f", area <= {same[j+1]*size**2//2} px"
    return f"{low:.6g} < width/height < {high:.6g}{area} (up to {limit} tiles, ties depend on area)"


def prepare_picture(image, grid, size=448, thumbnail=True):
    """A Pillow image for the prepared mode: the tiles and, below them, the overview, both resized from the original as the makers do."""
    from PIL import Image

    rows, cols = grid
    image, cubic = image.convert("RGB"), Image.Resampling.BICUBIC
    canvas = image.resize((cols*size, rows*size), cubic)
    if not thumbnail or rows*cols == 1:
        return canvas
    both = Image.new("RGB", (cols*size, (rows+1)*size))
    both.paste(canvas, (0, 0))
    both.paste(image.resize((size, size), cubic), (0, rows*size))
    return both


@dataclass(frozen=True)
class Vision(docling_eye.Vision):
    joined: bool = False
    thumbnail: bool = True
    limit: int = 12
    prepared: bool = False
    name: str = "InternVL"
    has_class = True

    @property
    def width(self):
        return self.text

    @property
    def views(self):
        count = math.prod(self.grid)
        return count + (self.thumbnail and count > 1)

    @property
    def image(self):
        h, w = super().image
        return h + self.size * (self.prepared and self.views > math.prod(self.grid)), w

    def short(self, name):
        key = name.removeprefix("model.")
        if key in ("vision_model.embeddings.position_embedding", "vision_tower.embeddings.position_embeddings"):
            if key.startswith(EYE) == self.joined:
                return TABLE
            return None
        if self.joined:
            if key.startswith((EYE, PROJECT)):
                return key.replace(".norm1.", ".layer_norm1.").replace(".norm2.", ".layer_norm2.").replace(
                    ".attn.proj.", ".self_attn.out_proj.").replace(".attn.qkv.", ".self_attn.qkv.")
        elif key.startswith("vision_tower."):
            key = EYE + key.removeprefix("vision_tower.")
            for source, target in (
                ("embeddings.cls_token", "embeddings.class_embedding"),
                ("patch_embeddings.projection", "patch_embedding"), ("encoder.layer.", "encoder.layers."),
                ("attention.projection_layer.", "self_attn.out_proj."), (".attention.", ".self_attn."),
                (".layernorm_before.", ".layer_norm1."), (".layernorm_after.", ".layer_norm2."),
                (".lambda_1", ".ls1"), (".lambda_2", ".ls2"),
            ):
                key = key.replace(source, target)
            return key
        elif key.startswith("multi_modal_projector."):
            part, _, suffix = key.removeprefix("multi_modal_projector.").partition(".")
            return PROJECT + {"layer_norm": "0", "linear_1": "1", "linear_2": "3"}.get(part, part) + "." + suffix

    def token_ids(self, tokenizer, pieces):
        ids = tokenizer.ids
        require(all(word in ids for word in ("<img>", IMAGE, "</img>")), "the picture tokens")
        require(self.image_id in (None, ids[IMAGE]), "image_token_id")
        text = "<img>" + IMAGE*(self.cells*self.views) + "</img>"
        page, *parts = docling_eye.tokenize(tokenizer, [text, *pieces], self.name)
        require(page == [ids["<img>"]] + [ids[IMAGE]]*(self.cells*self.views) + [ids["</img>"]], "the picture token sequence")
        return tuple(page), parts


def processor(folder, outer, size, cells):
    limit = outer.get("max_dynamic_patch", 12)
    mean, std = [.485, .456, .406], [.229, .224, .225]
    spec = {}
    if (folder / "processor_config.json").is_file():
        spec = read_hf.read_json(folder, "processor_config.json")
        fields(spec, "processor_config", "image_processor video_processor chat_template", processor_class="InternVLProcessor", image_seq_length=cells)
    image = spec["image_processor"] if "image_processor" in spec else read_hf.read_json(folder, "preprocessor_config.json")
    require(isinstance(image, dict), "preprocessor_config")
    clip = image.get("feature_extractor_type") == "CLIPFeatureExtractor"
    if clip:
        # The chat code stretches the whole image before the CLIP transform.
        require(outer["model_type"] == "internvl_chat", "feature_extractor_type")
    else:
        if image.get("image_processor_type") == "GotOcr2ImageProcessorFast":
            image = dict(image, image_processor_type="GotOcr2ImageProcessor")
        limit = image.get("max_patches", limit)
        require(outer.get("max_dynamic_patch", limit) == limit, "max_dynamic_patch")
    fields(image, "preprocessor_config", "device return_tensors max_patches crop_to_patches",
           feature_extractor_type="CLIPFeatureExtractor" if clip else None,
           image_processor_type=None if clip else "GotOcr2ImageProcessor", processor_class="InternVLProcessor",
           crop_size=size if clip else None, do_center_crop=True if clip else None,
           size=size if clip else dict(height=size, width=size), resample=3, image_mean=mean, image_std=std,
           data_format="channels_first", input_data_format=None, default_to_square=True, min_patches=1,
           do_resize=True, do_convert_rgb=True, do_normalize=True, do_rescale=True, rescale_factor=1/255)
    require(type(limit) is int and 1 <= limit <= 12 and image.get("max_patches", limit) == limit, "max_patches")
    return tuple(mean), tuple(std), limit


def square(value, key):
    if isinstance(value, list):
        require(len(value) == 2 and value[0] == value[1], key)
        value = value[0]
    require(type(value) is int and value > 0, key)
    return value


# Left by a training with experts. The picture code of these models reads none of them, and the check of the weights would show any expert.
UNREAD = """capacity_factor eval_capacity_factor laux_allreduce moe_coeff_ratio moe_intermediate_size moe_output_scale noisy_gate_policy
            num_experts num_routed_experts num_shared_experts shared_expert_intermediate_size use_residual use_rts use_weighted_residual ep_size tie_word_embeddings"""


def settings(folder, decoder, a, outer):
    from .hf_config import GENERATION, SILENT, local_classes

    joined = outer["model_type"] == "internvl_chat"
    v = outer.get("vision_config")
    require(isinstance(v, dict), "vision_config")
    if isinstance(v.get("auto_map"), dict):
        v = dict(v, auto_map=local_classes(v["auto_map"]))
    sizes = "hidden_size intermediate_size num_attention_heads num_hidden_layers"
    fields(v, "vision_config", sizes + " image_size patch_size layer_norm_eps dtype torch_dtype transformers_version "
           "attention_dropout dropout drop_path_rate hidden_dropout_prob projection_dropout use_flash_attn use_fa3 "
           "initializer_factor initializer_range layer_scale_init_value use_bfloat16 output_attentions output_hidden_states return_dict "
           + UNREAD + " " + " ".join(GENERATION | SILENT - {"model_type"}), is_decoder=False, is_encoder_decoder=False, add_cross_attention=False, cross_attention_hidden_size=None,
           pruned_heads={}, tie_encoder_decoder=False, use_moe=False,
           architectures=["InternVisionModel" if joined or v.get("architectures") == ["InternVisionModel"] else "InternVLVisionModel"], model_type="intern_vit_6b" if joined else "internvl_vision",
           auto_map={"AutoConfig": "configuration_intern_vit.InternVisionConfig", "AutoModel": "modeling_intern_vit.InternVisionModel"},
           qkv_bias=True, attention_bias=True, hidden_act="gelu", num_channels=3, norm_type="layer_norm",
           use_qk_norm=False, qk_normalization=False, use_absolute_position_embeddings=True, use_mask_token=False, use_mean_pooling=True)
    for key in sizes.split():
        require(type(v.get(key)) is int and v[key] > 0, key)
    d, inner, heads, layers = (v[k] for k in sizes.split())
    require(d % heads == 0, "num_attention_heads")
    eps = v.get("layer_norm_eps")
    require(type(eps) in (float, int) and 0 < eps < math.inf, "layer_norm_eps")
    size, patch = (square(v.get(key), key) for key in ("image_size", "patch_size"))
    require(size % (2*patch) == 0 and size <= 512 and size//patch <= 32, "image_size and patch_size")
    cells = (size//patch//2)**2
    require(outer.get("downsample_ratio") == .5, "downsample_ratio")
    if joined:
        require(outer.get("ps_version") == "v2", "ps_version (use v2)")
        require(outer.get("force_image_size") in (None, size), "force_image_size")
    for key, value in dict(select_layer=-1, vision_feature_layer=-1, vision_feature_select_strategy="default",
                           projector_hidden_act="gelu", image_seq_length=cells, use_backbone_lora=0, pad2square=False,
                           min_dynamic_patch=1, dynamic_image_size=True).items():
        require(outer.get(key, value) == value, key)
    image_id = outer.get("image_token_id")
    require(joined or type(image_id) is int and 0 <= image_id < decoder.vocab, "image_token_id")
    thumbnail = outer.get("use_thumbnail", True)
    require(type(thumbnail) is bool, "use_thumbnail")
    mean, std, limit = processor(folder, outer, size, cells)
    grid = getattr(a, "picture_grid", None)
    if grid is None:
        room = (docling_eye.usable(opened(decoder.cache), getattr(a, "prompt_lengths", None)) - 2 - docling_eye.QUESTION)//cells
        budget = min(6, limit, max(1, room-int(thumbnail)))
        grid = grid_for(1240, 1754, size, budget)
    if math.prod(grid) > limit:
        raise Unusable(f"Give --picture-grid at most {limit} tiles for InternVL.")
    forms = docling_eye.tile_forms(a, cells, "InternVL")
    return Vision(d, inner, heads, layers, eps, size, patch, 2, (), decoder.hidden, 1., image_id, grid,
                  a.picture_bits, forms, mean, std, False, joined=joined, thumbnail=thumbnail, limit=limit,
                  prepared=getattr(a, "picture_mode", None) == "prepared" and thumbnail and math.prod(grid) > 1)

"""The ordinary Llama attention and softmax experts behind the document encoders."""
from .ocr_window import Unlimited
from .errors import Refused
from .hf_experts import integer
from .lengths import final_context
from .record import ExpertConfig, Mixture
from .wholes import Whole, TEXT_ONLY

KINDS = ("deepseek_vl_v2", "unlimited_ocr")
TEXT = "deepseek_ocr_text"
EYES = ("model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator")
# Decode needs a text token after the last image, even for an empty question.
PLAIN = r"""{{- bos_token -}}
{%- for m in messages -%}
    {%- set part = namespace(text='', picture=false) -%}
    {%- if m.content is string -%}{%- set part.text = m.content -%}
    {%- else -%}
        {%- for p in m.content if p.type == 'image' -%}
            {{- '<image>' -}}{%- set part.picture = true -%}
        {%- endfor -%}
        {%- for p in m.content if p.type == 'text' -%}{%- set part.text = part.text ~ p.text -%}{%- endfor -%}
    {%- endif -%}
    {%- if m.role == 'user' -%}
        {%- if part.picture -%}{{ '\n' }}{%- endif -%}
        {{- part.text | trim -}}
    {%- else -%}{{ part.text }}{%- endif -%}
    {%- if m.role == 'assistant' -%}{{ eos_token }}{%- endif -%}
{%- endfor -%}"""
MARKS = "<|ref|> <|/ref|> <|det|> <|/det|> <|grounding|> <td> </td> <tr> </tr>".split()


def require(ok, key):
    if not ok:
        raise Refused(f"Check {key} for the document model.")


def fixed(settings, **wanted):
    for key, value in wanted.items():
        if key in settings:
            got = settings[key]
            require(got == value and isinstance(got, bool) == isinstance(value, bool), key)


def language(outer):
    from .hf_config import SILENT

    c = outer.get("language_config")
    require(isinstance(c, dict), "language_config")
    arch = outer.get("architectures")
    unlimited = outer["model_type"] == "unlimited_ocr"
    if unlimited:
        name = "UnlimitedOCR"
    elif arch in (["UnlimitedSVGForCausalLM"], ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"]):
        name = "UnlimitedSVG"
    else:
        name = "DeepseekOCR"
    cls = name + "ForCausalLM"
    require(arch == [cls] or name == "UnlimitedSVG", "architectures")
    module = "modeling_" + name.lower() + "." + name
    code = dict(AutoConfig=module + "Config", AutoModel=module + "ForCausalLM")
    if name == "UnlimitedSVG":
        code["AutoModelForCausalLM"] = code["AutoModel"]
    fixed(outer, auto_map=code, tie_word_embeddings=False, bos_token_id=0, eos_token_id=1, pretraining_tp=1)
    fixed(c, auto_map=dict(AutoConfig="configuration_deepseekv2.DeepseekV2Config",
                           AutoModel="modeling_deepseek.DeepseekV2Model", AutoModelForCausalLM="modeling_deepseek.DeepseekV2ForCausalLM"))
    require(c.get("architectures", []) in ([], ["DeepseekV2ForCausalLM"], ["DeepseekOCRForCausalLM"]), "language_config.architectures")
    outside = "language_config vision_config projector_config auto_map tile_tag global_view_pos candidate_resolutions".split()
    if unlimited:
        fixed(outer, sliding_window=128, sliding_window_size=128)
        require(outer.get("sliding_window_size", outer.get("sliding_window")) == 128, "sliding_window_size")
        outside += ["sliding_window", "sliding_window_size"]
    for key in outer.keys() - set(outside) - (SILENT - {"bos_token_id", "eos_token_id"}):
        fixed(c, **{key: outer[key]})
    extra = {k: outer[k] for k in outer.keys() - set(outside) - SILENT}
    text = extra | c
    require("model_type" not in text, "language_config.model_type")
    text = {k: v for k, v in text.items() if k != "auto_map"}
    if unlimited:
        fixed(text, sliding_window_size=128)
        text["sliding_window_size"] = 128
    else:
        require("sliding_window_size" not in text, "sliding_window_size")
    note = TEXT_ONLY
    if unlimited:
        note += " Each answer sees the prompt and its last 128 tokens."
    return text | dict(model_type=TEXT), Whole(cls, "", {}, EYES, note, TEXT)


def configuration(c, context):
    from .hf_config import SILENT, SIZES, choose_context

    sizes = {name: integer(c, field) for name, field in SIZES.items() if name != "norm_eps"}
    heads, h = sizes["heads"], sizes["hidden"]
    require(heads == sizes["kv_heads"] and h % (2 * heads) == 0, "num_key_value_heads and hidden_size")
    require(c.get("use_mla") is False and c.get("topk_method") == "greedy", "use_mla and topk_method")
    fixed(c, v_head_dim=h // heads if "sliding_window_size" in c else 0)
    if h == 1280:
        fixed(c, num_attention_heads=10, num_hidden_layers=12, n_routed_experts=64,
              moe_intermediate_size=896, intermediate_size=6848)
    required = dict(use_mla=False, topk_method="greedy", norm_topk_prob=False, routed_scaling_factor=1.,
                    scoring_func="softmax", n_group=1, topk_group=1, moe_layer_freq=1, ep_size=1,
                    hidden_act="silu", attention_bias=False, mlp_bias=False, tie_word_embeddings=False,
                    rope_theta=10000., rms_norm_eps=1e-6, rope_scaling=None, q_lora_rank=None, kv_lora_rank=None,
                    qk_nope_head_dim=0, qk_rope_head_dim=0, lm_head=True, rm_head=False, head_dim=h // heads,
                    first_k_dense_replace=1, n_shared_experts=2, num_experts_per_tok=6, pretraining_tp=1, bos_token_id=0, eos_token_id=1)
    fixed(c, **required)
    cls = ExpertConfig
    if "sliding_window_size" in c:
        require(c["sliding_window_size"] == 128, "sliding_window_size")
        cls = Unlimited
    fields = "sliding_window_size max_position_embeddings moe_intermediate_size n_routed_experts num_experts_per_tok v_head_dim".split()
    for key in c.keys() - SILENT - set(SIZES.values()) - required.keys() - set(fields):
        require(c[key] is None, key)
    require(integer(c, "first_k_dense_replace") == 1 and sizes["layers"] > 1, "first_k_dense_replace")
    width, shared = integer(c, "moe_intermediate_size"), integer(c, "n_shared_experts")
    sparse = tuple(range(1, sizes["layers"]))
    longest = integer(c, "max_position_embeddings")
    cache = choose_context(context, [(longest, "The model allows {} positions")])
    try:
        mix = Mixture(integer(c, "n_routed_experts"), integer(c, "num_experts_per_tok"), width, "all")
        config = cls(**sizes, cache=cache, head_dim=h // heads, theta=10000., norm_eps=1e-6,
                              expert_layers=sparse, shared_layers=sparse, shared_width=shared * width, mixture=mix)
    except ValueError as error:
        raise Refused(f"Check language_config ({error}).") from None
    return final_context(config, context, longest)

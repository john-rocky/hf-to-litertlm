"""Decoder settings and prompts for the SAM document encoders."""
from .ocr_window import Unlimited
from .errors import Refused
from .hf_experts import integer
from .lengths import final_context
from .record import ExpertConfig, Mixture
from .wholes import Whole, TEXT_ONLY

DASH = "unlimited-ocr"
KINDS = ("deepseek_vl_v2", "unlimited_ocr", DASH)
ROUTER = {f"idx_{s}": f"self_attn.dash_router.{s}_proj.weight" for s in "qk"}
ROUTER.update({f"idx_{s}n": f"self_attn.dash_router.{s}_norm.weight" for s in "qk"})
ROUTER["head_cls"] = "self_attn.dash_router.head_cls"
TEXT = "deepseek_ocr_text"
EYES = ("model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator")
# DeepSeek-OCR-2 has a second transformer with learned queries in the place of CLIP and of the newline.
QUERY_CLASS = "DeepseekOCR2ForCausalLM"
QUERIES = "model.qwen2_model."
NO_REPEATS = ("The makers of DeepSeek-OCR-2 block repeated runs of 20 tokens in the example and 35 in the evaluation. "
              "The file cannot store this rule. Set no_repeat_ngram_size in your application if it supports it.")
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
# One global view directly follows the page mark. Preserve instruction spacing.
ONE_PAGE = "Start a new conversation with one picture followed by one question."
PAGE = r"""{{- bos_token -}}
{%- set error = '""" + ONE_PAGE + r"""' -%}
{%- if messages | length != 1 or messages[0].role != 'user' -%}
    {{- raise_exception(error) -}}
{%- endif -%}
{%- set parts = messages[0].content -%}
{%- if parts is string or parts | length < 1 or parts | length > 2 or parts[0].type != 'image'
       or (parts | length == 2 and parts[1].type != 'text') -%}
    {{- raise_exception(error) -}}
{%- endif -%}
{{- '<PAGE>' -}}{{- '<image>' -}}
{%- if parts | length == 2 and parts[1].text -%}
    {{- parts[1].text | replace('<PAGE>', '< PAGE>') -}}
{%- else -%}{{ 'Multi page parsing.' }}{%- endif -%}"""


def page_template():
    """The runtime supplies BOS separately and reserves its own picture tag."""
    from . import picture_chat

    body = PAGE.replace("{{- bos_token -}}", "").replace("'<image>'", "picture.tag")
    return picture_chat.OPEN + body + picture_chat.CLOSE


def page_chat(special):
    """Use the document defaults, then check only conversations this fixed page accepts.
    The usual probes start with text alone and try to continue an earlier answer."""
    from . import chat_template, picture_chat

    chat = chat_template.Chat(PLAIN, special)
    chat.author, chat.template = PAGE, page_template()
    for task in ("", " Read. ", "<PAGE><image><|image_pad|>"):
        content = [dict(type="image", path="/a file")]
        if task:
            content.append(dict(type="text", text=task))
        text = picture_chat.guarded(task.replace("<PAGE>", "< PAGE>")) or "Multi page parsing."
        chat.media.append(("one page", [dict(role="user", content=content)], {}, "<PAGE>" + picture_chat.PAD + text))
    if chat.difference():
        raise Refused("Check the built-in one-page template for Unlimited-OCR-2.")
    return chat


MARKS = "<|ref|> <|/ref|> <|det|> <|/det|> <|grounding|> <td> </td> <tr> </tr>".split()


def require(ok, key):
    if not ok:
        raise Refused(f"Check {key} for the document model.")


def fixed(settings, **wanted):
    for key, value in wanted.items():
        if key in settings:
            got = settings[key]
            require(got == value and isinstance(got, bool) == isinstance(value, bool), key)


def eyes(outer):
    """What the names of the picture weights begin with."""
    if outer.get("architectures") == [QUERY_CLASS]:
        return EYES[0], QUERIES, EYES[2], EYES[4]
    return EYES


def language(outer):
    from .hf_config import SILENT

    c = outer.get("language_config")
    require(isinstance(c, dict), "language_config")
    arch = outer.get("architectures")
    dash = outer["model_type"] == DASH
    if dash:
        for key in outer.keys() | c.keys():
            if key.startswith(("dash_", "sparse_")) and key != "sparse_attention_config":
                require(False, key)
    else:
        require("sparse_attention_config" not in outer and "sparse_attention_config" not in c, "sparse_attention_config")
    unlimited = dash or outer["model_type"] == "unlimited_ocr"
    if unlimited:
        name = "UnlimitedOCR"
    elif arch in (["UnlimitedSVGForCausalLM"], ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"]):
        name = "UnlimitedSVG"
    elif arch == [QUERY_CLASS]:
        name = "DeepseekOCR2"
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
        fixed(outer, sliding_window=None if dash else 128, sliding_window_size=128)
        if dash:
            fixed(outer, _ring_window=128, pad_token_id=2, attention_dropout=0., initializer_range=.02,
                  use_cache=False, torch_dtype="bfloat16", dtype="bfloat16")
            fixed(c, torch_dtype="bfloat16", dtype="bfloat16")
            require(isinstance(outer.get("sparse_attention_config"), dict), "sparse_attention_config")
            require("sparse_attention_config" not in c, "language_config.sparse_attention_config")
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
    if dash:
        note = "Unlimited-OCR-2 takes one page per conversation with --pictures."
    elif unlimited:
        note += " Each answer sees the prompt and its last 128 tokens."
    return text | dict(model_type=TEXT), Whole(cls, "", {}, eyes(outer), note, TEXT)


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
    dash = "sparse_attention_config" in c
    if dash:
        from .ocr_dash import Dash, validate
        validate(c["sparse_attention_config"], sizes)
        required.update(aux_loss_alpha=.001, seq_aux=True, _ring_window=128,
                        sparse_attention_config=c["sparse_attention_config"], rope_theta=500000.,
                        rope_scaling=dict(attention_factor=1., beta_fast=32, beta_slow=1, factor=4.,
                                          original_max_position_embeddings=32768, rope_type="yarn", type="yarn"))
        if c.get("rope_parameters") is not None:
            from .hf_rotation import rope_settings
            expected = required["rope_scaling"].copy()
            del expected["type"]
            require(rope_settings(c) == dict(expected, rope_theta=required["rope_theta"]), "rope_parameters")
            c = {k: v for k, v in c.items() if k != "rope_parameters"}
        require("sliding_window_size" in c, "sliding_window_size")
    fixed(c, **required)
    cls = ExpertConfig
    if "sliding_window_size" in c:
        require(c["sliding_window_size"] == 128, "sliding_window_size")
        cls = Dash if dash else Unlimited
    fields = "sliding_window_size max_position_embeddings moe_intermediate_size n_routed_experts num_experts_per_tok v_head_dim".split()
    for key in c.keys() - SILENT - set(SIZES.values()) - required.keys() - set(fields):
        require(c[key] is None, key)
    require(integer(c, "first_k_dense_replace") == 1 and sizes["layers"] > 1, "first_k_dense_replace")
    width, shared = integer(c, "moe_intermediate_size"), integer(c, "n_shared_experts")
    sparse = tuple(range(1, sizes["layers"]))
    longest = integer(c, "max_position_embeddings")
    if dash:
        require(context is None or type(context) is int and 288 <= context <= 512,
                "--context (choose a fixed length from 384 through 512)")
        require(longest >= 288, "max_position_embeddings")
        longest = min(longest, 512)
        if context is None:
            context = longest // 4 * 4
    cache = choose_context(context, [(longest, "The model allows {} positions")])
    try:
        mix = Mixture(integer(c, "n_routed_experts"), integer(c, "num_experts_per_tok"), width, "all")
        extra = dict(page_id=c["sparse_attention_config"]["page_token_id"]) if dash else {}
        config = cls(**sizes, **extra, cache=cache, head_dim=h // heads, theta=10000., norm_eps=1e-6,
                              expert_layers=sparse, shared_layers=sparse, shared_width=shared * width, mixture=mix)
    except ValueError as error:
        raise Refused(f"Check language_config ({error}).") from None
    return final_context(config, context, longest)


# Conversation.get_prompt (MPT) joins turns without a newline. The eight
# spaces on the second line of the system message are part of the string.
GOT_PROMPT = r"""{{- '<|im_start|>system\n        You should follow the instructions carefully and explain your answers in detail.<|im_end|>' -}}
{%- for m in messages if m.role != 'system' -%}
    {{- '<|im_start|>' ~ m.role ~ '\n' -}}
    {%- if m.content is string -%}{{ m.content }}
    {%- else -%}
        {%- for p in m.content if p.type == 'image' -%}
            {{- '<img>' -}}{{- '<imgpad>' -}}{{- '</img>\n' -}}
        {%- endfor -%}
        {%- for p in m.content if p.type == 'text' -%}{{ p.text }}{%- endfor -%}
    {%- endif -%}
    {{- '<|im_end|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\n' }}{%- endif -%}"""


def got_stop(config, tokenizer):
    """The conversation separator ends generation even when eos names endoftext."""
    marks = {"<|im_start|>": 151644, "<|im_end|>": 151645, "<img>": 151857, "</img>": 151858, "<imgpad>": 151859}
    for word, number in marks.items():
        require(word in tokenizer.added and (tokenizer.rows != 151860 or tokenizer.added[word] == number),
                f"{word} in tokenizer.json")
    for token in tokenizer.read["added_tokens"]:
        if token["content"] in marks:
            require(not any(token.get(k) for k in ("lstrip", "rstrip", "single_word")),
                    f"spacing of {token['content']} in tokenizer.json")
    image = tokenizer.added["<imgpad>"]
    require(config.get("image_token_index", config.get("image_token_id", 151859)) == image, "image_token_index")
    return tokenizer.added["<|im_end|>"]


def got_settings(outer):
    """Fill the Qwen2 defaults given by GotOcr2Config before checking the decoder."""
    from .hf_config import SILENT, WHOLES, known_keys, unknown

    if outer["model_type"] == "GOT":
        raise Refused("Use stepfun-ai/GOT-OCR-2.0-hf because this tool cannot read the GOT qwen.tiktoken word list.")
    text = outer.get("text_config")
    require(text is None or isinstance(text, dict), "text_config")
    defaults = dict(model_type="qwen2", vocab_size=151860, hidden_size=1024, intermediate_size=2816,
                    num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=16, hidden_act="silu",
                    max_position_embeddings=32768, rms_norm_eps=1e-6, tie_word_embeddings=True,
                    rope_theta=1000000., use_sliding_window=False, sliding_window=4096, max_window_layers=21)
    text = defaults | (text or {})
    fixed(text, model_type="qwen2", use_sliding_window=False, auto_map=None)
    fixed(outer, vocab_size=text["vocab_size"])
    if text.get("architectures") is not None:
        fixed(text, architectures=["Qwen2ForCausalLM"])
    keys = set(WHOLES["got_ocr2"].keys.split()) | SILENT | {"text_config", "tie_word_embeddings", "vocab_size"}
    for section, allowed in ((outer, keys), (text, known_keys(text))):
        if extra := unknown(section, allowed):
            require(False, min(extra))
    image = outer.get("image_token_index", outer.get("image_token_id", 151859))
    require(type(image) is int and 0 <= image < integer(text, "vocab_size"), "image_token_index")
    fixed(outer, image_token_id=image)
    return outer | dict(text_config=text)


def check_got_prompts(chat, mark):
    """Include both task lines in the released runtime's prompt checks."""
    from .chat_template import render

    start = ("<|im_start|>system\n        You should follow the instructions carefully and explain your answers in detail."
             "<|im_end|><|im_start|>user\n<img>")
    for task in ("OCR: ", "OCR with format: "):
        messages = [dict(role="user", content=[dict(type="image"), dict(type="text", text=task)])]
        wanted = start + mark + "</img>\n" + task + "<|im_end|><|im_start|>assistant\n"
        if render(chat.template, messages, add_generation_prompt=True) != wanted:
            raise Refused("Use the built-in GOT-OCR template to preserve the image marks and task spacing.")
        chat.media.append((task, messages, {}, wanted))

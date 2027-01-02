"""Translate earlier LayerNorm decoders to the same windows, positions and residuals as the classics."""
from .errors import Refused, Unusable
from .given import Open, largest_room, opened
from .hf_experts import boolean, integer
from .lengths import final_context
from .record import Config

NEO = dict(num_layers=24, hidden_size=2048, num_heads=16, max_position_embeddings=2048,
           intermediate_size=None, vocab_size=50257, attention_types=None, window_size=256)
BIG = dict(n_layer=12, n_embd=768, n_head=12, n_positions=1024, n_inner=None, vocab_size=50257,
           scale_attn_weights=True, multi_query=True, attention_softmax_in_fp32=True, scale_attention_softmax_in_fp32=True)
STAR = dict(num_hidden_layers=30, hidden_size=3072, num_attention_heads=24, max_position_embeddings=4096,
            intermediate_size=12288, vocab_size=49152, num_key_value_heads=2, sliding_window=None, use_bias=True)
FALCON = dict(num_hidden_layers=32, hidden_size=4544, num_attention_heads=71, max_position_embeddings=2048,
              ffn_hidden_size=None, vocab_size=65024, num_kv_heads=None, multi_query=True, parallel_attn=True,
              new_decoder_architecture=False, num_ln_in_parallel_attn=None, bias=False, alibi=False)
BLOOM = dict(n_layer=2, hidden_size=64, n_head=8, vocab_size=250880, seq_length=2048, n_inner=None, pretraining_tp=1, slow_but_exact=False)
DEFAULTS = dict(gpt_neo=NEO, gpt_bigcode=BIG, starcoder2=STAR, falcon=FALCON, bloom=BLOOM)
ALIASES = {
    "gpt_neo": dict(num_attention_heads="num_heads", num_hidden_layers="num_layers", sliding_window="window_size"),
    "gpt_bigcode": dict(num_attention_heads="n_head", num_hidden_layers="n_layer", hidden_size="n_embd",
                        max_position_embeddings="n_positions"),
    "falcon": dict(n_embed="hidden_size"),
    "bloom": dict(num_attention_heads="n_head", num_hidden_layers="n_layer", n_embed="hidden_size",
                  max_position_embeddings="seq_length"),
}


def types(Type, loader, pairs):
    common = dict(loader=loader, begin={"transformer.": ""})
    gpt = dict(embed="wte.weight", position="wpe.weight",
               **pairs(norm="ln_f", in_norm="ln_1", post_norm="ln_2", up="mlp.c_fc", down="mlp.c_proj"))
    neo = {part: f"attn.attention.{part}_proj.weight" for part in "qkv"}
    norms = pairs(in_norm="input_layernorm", post_norm="post_attention_layernorm")
    dense = dict(embed="word_embeddings.weight", **norms,
                 **pairs(norm="ln_f", o="self_attention.dense", up="mlp.dense_h_to_4h", down="mlp.dense_4h_to_h"))
    joined = pairs(qkv="self_attention.query_key_value")
    return {
        "gpt_neo": Type("GPTNeoForCausalLM", **common, tied=True, tensors=gpt | neo | pairs(o="attn.attention.out_proj")),
        "gpt_bigcode": Type("GPTBigCodeForCausalLM", **common, tied=True, tensors=gpt | pairs(o="attn.c_proj"),
                            joined=pairs(qkv="attn.c_attn")),
        "starcoder2": Type("Starcoder2ForCausalLM", loader=loader, tied=True,
                           tensors=norms | pairs(norm="model.norm", up="mlp.c_fc", down="mlp.c_proj")),
        "falcon": Type("FalconForCausalLM", **common, tensors=dense, joined=joined),
        "bloom": Type("BloomForCausalLM", **common, tied=True, joined=joined,
                      tensors=dense | pairs(table_norm="word_embeddings_layernorm")),
    }


def local_layers(c, layers):
    groups = c["attention_types"]
    if groups is None:
        groups = [(["global", "local"], 12)]
    names = []
    if not isinstance(groups, (tuple, list)):
        raise Refused("Give a list of patterns and repeat counts for attention_types.")
    for group in groups:
        if not (isinstance(group, (list, tuple)) and len(group) == 2 and isinstance(group[0], (list, tuple))
                and group[0] and all(x in ("global", "local") for x in group[0])
                and type(group[1]) is int and 0 < group[1] * len(group[0]) <= layers - len(names)):
            raise Refused("Give global or local attention and a positive repeat count for each pattern in attention_types.")
        names.extend(group[0] * group[1])
    if len(names) != layers or c.get("attention_layers", names) != names:
        raise Refused("Match attention_types to num_layers and attention_layers.")
    types = ["sliding_attention" if x == "local" else "full_attention" for x in names]
    if c.get("layer_types") is not None and c["layer_types"] != types:
        raise Refused("Match layer_types to attention_types.")
    return tuple(i for i, x in enumerate(names) if x == "local")


def falcon(c, heads):
    new, parallel = boolean(c, "new_decoder_architecture"), boolean(c, "parallel_attn")
    multi = boolean(c, "multi_query")
    kv = heads if c["num_kv_heads"] is None else integer(c, "num_kv_heads")
    if not new:
        if not multi and kv != heads:
            raise Refused("Use one key per head for Falcon without multi_query or new_decoder_architecture.")
        kv = 1 if multi else heads
        if not parallel:
            return kv, {}
    count = c["num_ln_in_parallel_attn"]
    if count is None:
        count = 2 if new else 1
    if type(count) is not int or count not in (1, 2) or not new and count != 1 or not parallel:
        raise Refused("Use parallel attention with one or two norms for new Falcon and one input norm for old Falcon.")
    return kv, dict(side_by_side=count == 1, parallel_mlp=count == 2)


def stay_inside(cache, rows):
    if largest_room(cache) > rows:
        raise Unusable(f"The runtime could exceed the learned position table with --context open, so use --context {opened(cache)}.")


def dimensions(settings, eps):
    """Agree on one spelling of each size before applying the library defaults."""
    from .classic import GPT_UNUSED, checked
    from .hf_config import GENERATION, SILENT, own_code

    kind = settings["model_type"]
    settings = settings.copy()
    for key, actual in ALIASES.get(kind, {}).items():
        if key in settings:
            value = integer(settings, key)
            if actual in settings and integer(settings, actual) != value:
                raise Refused(f"Match {actual} to {key} in config.json.")
            settings[actual] = settings.pop(key)
    allowed = SILENT | GENERATION | {"tie_word_embeddings", "is_decoder", eps}
    fixed = dict(add_cross_attention=False, is_encoder_decoder=False, lm_head_bias=False)
    if kind in ("gpt_bigcode", "falcon"):
        allowed.add("num_key_value_heads")
    if kind in ("gpt_neo", "gpt_bigcode"):
        allowed.update(GPT_UNUSED.split())
        fixed.update(activation_function="gelu_new" if kind == "gpt_neo" else "gelu_pytorch_tanh")
    elif kind != "bloom":
        allowed.update(("rope_theta", "rope_parameters", "rope_scaling"))
    sizes = "num_hidden_layers hidden_size num_attention_heads max_position_embeddings intermediate_size"
    if kind == "gpt_neo":
        sizes = "num_layers hidden_size num_heads max_position_embeddings intermediate_size"
        allowed.update("attention_layers layer_types embed_dropout resid_dropout gradient_checkpointing classifier_dropout".split())
    elif kind == "gpt_bigcode":
        sizes = "n_layer n_embd n_head n_positions n_inner"
        fixed.update(runner_max_sequence_length=None, inference_runner=0, max_batch_size=None, max_sequence_length=None,
                     pad_key_length=True, pre_allocate_kv_cache=False, validate_runner_input=True)
    elif kind == "starcoder2":
        allowed.update(("residual_dropout", "embedding_dropout"))
        fixed.update(hidden_act="gelu_pytorch_tanh", norm_type="layer_norm", mlp_type="default")
    elif kind == "bloom":
        sizes = "n_layer hidden_size n_head seq_length n_inner"
        allowed.update("hidden_dropout bias_dropout_fusion masked_softmax_fusion offset_alibi skip_bias_add skip_bias_add_qkv attention_softmax_in_fp32".split())
        fixed.update(apply_residual_connection_post_layernorm=False, n_inner=None)
    else:
        sizes = "num_hidden_layers hidden_size num_attention_heads max_position_embeddings ffn_hidden_size"
        if settings.get("auto_map") is not None and not isinstance(settings["auto_map"], dict):
            raise Refused("Give an object for auto_map.")
        allowed.update(own_code(settings) | {"hidden_dropout"})
        fixed.update(activation="gelu", apply_residual_connection_post_layernorm=False)
    c = checked(settings, DEFAULTS[kind], allowed, fixed)
    if kind == "bloom":
        tp = integer(c, "pretraining_tp")
        if boolean(c, "slow_but_exact") and tp > 1:
            raise Refused("BLOOM omits biases when pretraining_tp exceeds 1 and slow_but_exact is true.")
    *keys, inner = sizes.split()
    layers, h, heads, maximum = (integer(c, key) for key in keys)
    if h % heads:
        raise Refused("Give a hidden size divisible by the number of attention heads.")
    width = 4 * h if c[inner] is None and kind != "starcoder2" else integer(c, inner)
    return c, layers, h, heads, maximum, width


def config(settings, context):
    from .classic import positive, rotary
    from .hf_config import DECODERS, check_class, choose_context

    kind = settings["model_type"]
    check_class(settings, DECODERS[kind].name)
    boolean(settings, "tie_word_embeddings", DECODERS[kind].tied)
    eps = "norm_epsilon" if kind == "starcoder2" else "layer_norm_epsilon"
    c, layers, h, heads, maximum, width = dimensions(settings, eps)
    d = h // heads
    learned = kind in ("gpt_neo", "gpt_bigcode")
    alibi = kind == "bloom" or kind == "falcon" and boolean(c, "alibi")
    if alibi and isinstance(context, Open):
        raise Refused("Use a fixed --context for the ALiBi table.")
    reason = "The learned position table has only {} rows" if learned else "The model was made for {} positions"
    cache = choose_context(context, [(maximum, reason)])
    kv, bias, window, near = heads, True, 0, ()
    if learned:
        stay_inside(cache, maximum)
        fields = dict(theta=10000., learned_positions=maximum, unrotated=tuple(range(layers)))
    elif alibi:
        if kind == "falcon":
            # Falcon builds the rotary frequencies but skips the rotation with ALiBi.
            if c.get("rope_theta") is None:
                c.pop("rope_theta", None)
            rotary(c, None, True, full=True)
        fields = dict(theta=10000., unrotated=tuple(range(layers)), alibi=kind, table_norm=kind == "bloom", activation_note="fp32")
    else:
        fields = rotary(c, d, True, full=True)
    if kind == "gpt_neo":
        fields.update(q_scale=1., activation_note="fp32")
        window, near = integer(c, "window_size"), local_layers(c, layers)
    elif kind == "gpt_bigcode":
        kv = 1 if boolean(c, "multi_query") else heads
        fields["q_scale"] = 0. if boolean(c, "scale_attn_weights") else 1.
        # Eager attention always uses float32 softmax. Neither flag changes the divisor.
        boolean(c, "scale_attention_softmax_in_fp32")
        if boolean(c, "attention_softmax_in_fp32"):
            fields["activation_note"] = "fp32"
    elif kind == "starcoder2":
        kv, bias = integer(c, "num_key_value_heads"), boolean(c, "use_bias")
        if c["sliding_window"] is not None:
            window, near = integer(c, "sliding_window"), tuple(range(layers))
    elif kind == "falcon":
        kv, residual = falcon(c, heads)
        fields.update(residual)
        bias = boolean(c, "bias")
    if "num_key_value_heads" in settings and integer(c, "num_key_value_heads") != kv:
        raise Refused("Match num_key_value_heads to the attention layout.")
    if near and window < largest_room(cache):
        fields.update(window=window, window_layers=near)
    try:
        result = Config(layers, h, heads, kv, d, width, integer(c, "vocab_size"), cache, norm_eps=positive(c.get(eps, 1e-5), eps),
                        centered_norms=True, layer_norm_bias=True, qkv_bias=bias and kind != "gpt_neo", o_bias=bias, mlp_bias=bias,
                        ungated=True, activation="gelu" if kind == "falcon" else "gelu_tanh", **fields)
    except ValueError as why:
        raise Refused(f"Check the {kind} sizes in config.json ({why}).") from None
    return final_context(result, context, maximum)

"""Reads config.json of an original model: which decoder it describes, and under which names the checkpoint keeps its weights.

config.json decides what the model computes, so nothing in it is passed over: a type that is not listed here, a value that the graph can not
express, and a key that this module does not know all end the work with one sentence. Only a text and a switch that is off are taken for
remarks when their key is not known, and the user is told; what changes a model comes with a number, a list or a switch that is on.
"""
import json
from dataclasses import dataclass, field, replace

from .errors import Refused, Unusable
from .hf_rotation import read_rotation
from .lengths import other_sizes
from .record import Config

CONTEXT = 4096  # room for the prompt and the answer, when nobody asks for more

# Names, training, and what metadata.py reads. None of it changes a number of the decoder.
SILENT = set(
    "_attn_implementation_autoset _name_or_path architectures attention_dropout attention_probs_dropout_prob bos_token_id chunk_size_feed_forward dropout "
    "dtype embd_pdrop end_token_id eos_token_id hidden_dropout_prob id2label initializer_range is_llama_config label2id model_name model_type model_version "
    "output_attentions output_hidden_states pad_token_id pretraining_tp problem_type resid_pdrop return_dict torch_dtype transformers.js_config "
    "transformers_version unk_token_id unsloth_fixed unsloth_version use_cache".split()
)
SIZES = {
    "layers": "num_hidden_layers",
    "hidden": "hidden_size",
    "heads": "num_attention_heads",
    "kv_heads": "num_key_value_heads",
    "ffn": "intermediate_size",
    "vocab": "vocab_size",
    "norm_eps": "rms_norm_eps",
}
# Switches that the graph knows in one position only.
ONLY = {
    "hidden_act": ("silu",),
    "attention_bias": (False, None),
    "is_encoder_decoder": (False, None),
    "mlp_bias": (False, None),
    "rope_interleaved": (False, None),
    "use_mrope": (False, None),
}
HANDLED = set(SIZES.values()) | set(ONLY) | set(
    "head_dim layer_types max_position_embeddings max_window_layers rope_parameters rope_scaling rope_theta sliding_window tie_word_embeddings use_sliding_window".split()
)
WHOLE_TEXT = "full_attention", "attention"  # what layer_types calls a layer that sees the whole text

# Where Llama keeps its weights. The other types name only what differs.
ENDS = {"embed": "model.embed_tokens.weight", "norm": "model.norm.weight", "head": "lm_head.weight"}
LAYER = {
    "in_norm": "input_layernorm.weight",
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "post_norm": "post_attention_layernorm.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
    "q_bias": "self_attn.q_proj.bias",
    "k_bias": "self_attn.k_proj.bias",
    "v_bias": "self_attn.v_proj.bias",
    "qn": "self_attn.q_norm.weight",
    "kn": "self_attn.k_norm.weight",
}
BEHIND = {"attn_post_norm": "post_attention_layernorm.weight", "ffn_post_norm": "post_feedforward_layernorm.weight"}


@dataclass(frozen=True)
class Type:
    """How a type of model differs from Llama."""

    name: str                                     # its class in the transformers library
    keys: str = ""                                # further keys of config.json that change nothing, or that this module reads
    must: dict = field(default_factory=dict)      # keys that have to be there with this value, because the graph knows no other
    config: dict = field(default_factory=dict)    # fields of record.Config that the type decides
    tensors: dict = field(default_factory=dict)   # weights that have another name than in Llama
    joined: dict = field(default_factory=dict)    # matrices that are one in the checkpoint, by the names of pack.JOINED
    sizes: dict = field(default_factory=dict)     # sizes that have another name than in Llama
    only: dict = field(default_factory=dict)      # values that it takes in place of those in ONLY
    ways: tuple = ("default", "llama3", "yarn")   # the ways of scaling the rotary positions that the type can have
    # What the transformers library takes where config.json is silent:
    window: int | None = None                     # how far a layer looks back
    tied: bool = False                            # the last matrix is the token table
    same: dict = field(default_factory=dict)      # {size: the size that it is equal to}
    base: float | None = None                     # rope_theta


GRANITE = "attention_multiplier embedding_multiplier residual_multiplier logits_scaling"
TYPES = {
    "llama": Type("LlamaForCausalLM", same={"num_key_value_heads": "num_attention_heads"}, base=10000.0),
    "mistral": Type("MistralForCausalLM", window=4096),
    "ministral": Type("MinistralForCausalLM", window=4096),
    "ministral3": Type("Ministral3ForCausalLM"),
    "qwen2": Type("Qwen2ForCausalLM", config={"qkv_bias": True}, only={"attention_bias": (True, False, None)}),  # it has them, and never reads the key
    "qwen3": Type("Qwen3ForCausalLM", config={"qk_norm": "before"}),
    "granite": Type("GraniteForCausalLM", GRANITE),
    "granitemoehybrid": Type(  # Granite 4.0; only its plain models, without state space layers and without experts
        "GraniteMoeHybridForCausalLM",
        GRANITE + " init_method intermediate_size mamba_chunk_size mamba_conv_bias mamba_d_conv mamba_d_head mamba_d_state mamba_expand mamba_n_groups "
        "mamba_n_heads mamba_proj_bias num_experts_per_tok output_router_logits router_aux_loss_coef time_step_limit time_step_max time_step_min",
        must={"num_local_experts": 0, "position_embedding_type": "rope", "normalization_function": "rmsnorm"},
        tensors={"down": "shared_mlp.output_linear.weight"},
        joined={"gu": "shared_mlp.input_linear.weight"},
        sizes={"ffn": "shared_intermediate_size"},
    ),
    "olmo2": Type("Olmo2ForCausalLM", config={"qk_norm": "whole", "norms_behind": True}, tensors=BEHIND),
    "olmo3": Type("Olmo3ForCausalLM", config={"qk_norm": "whole", "norms_behind": True}, tensors=BEHIND, window=4096),
    "smollm3": Type("SmolLM3ForCausalLM", "no_rope_layers no_rope_layer_interval", tied=True),
    "phi3": Type(
        "Phi3ForCausalLM",
        "embd_pdrop full_attn_mod interpolate_factor original_max_position_embeddings partial_rotary_factor resid_pdrop",
        joined={"qkv": "self_attn.qkv_proj.weight", "gu": "mlp.gate_up_proj.weight"},
        ways=("default", "longrope"),
    ),
    "hunyuan_v1_dense": Type(
        "HunYuanDenseV1ForCausalLM",
        "add_classification_head attention_head_dim cla_share_factor class_num dense_list eod_token_id im_end_id im_newline_id im_start_id mask_init_id org_vocab_size "
        "pad_id pool_type sep_token_id text_end_id text_start_id use_cla",
        must={"use_qk_norm": True, "use_rotary_pos_emb": True, "norm_type": "rms"},
        config={"qk_norm": "after"},
        tensors={"qn": "self_attn.query_layernorm.weight", "kn": "self_attn.key_layernorm.weight"},
        ways=("default", "dynamic"),
    ),
    "k2_horizon": Type(  # only its plain models, without experts and gates
        "K2HorizonForCausalLM",
        "decoder_sparse_step original_max_position_embeddings mlp_only_layers moe_gate_bias moe_intermediate_size mova_num_experts_per_tok norm_topk_prob num_experts_per_tok num_shared_experts "
        "output_router_logits rope_head_dim router_aux_loss_coef router_scaling_factor router_score_func",
        must={"num_experts": 0, "mova_num_experts": (0, None), "query_key_norm": False, "attention_gate_func": None},  # not given = 0 in the code
        sizes={"norm_groups": "layernorm_num_groups"},
    ),
    "nanbeige": Type(  # runs its layers num_loops times, with the last norm behind every pass; only its plain models
        "NanbeigeForCausalLM",
        "depth_attention_recent_window depth_attention_static_anchor_once kv_channels mhc_init_gating_factor mhc_sinkhorn_iterations ngram_fused_mode num_loops num_residual_streams",
        must=dict.fromkeys(("insert_ngram_layer_idx", "loop_loss_weights"), ([], None))  # a list of loss weights sets the number of passes too
        | dict.fromkeys(
            "enable_depth_attention enable_double_loop_split enable_h_res_identity enable_hyper_connection enable_mhc loop_share_kv mhc_diff_for_loop mhc_identity_nohresparam "
            "ngram_compressed_tokenizer ngram_insert_all_layers ngram_mod_force_prime qk_layernorm skip_loop_final_norm skip_ngram_for_input".split(),
            (False, None),
        ),
        ways=("default",),
    ),
}
# Code that the author ships beside the model. Phi's class is in the transformers library too. K2 Horizon and Nanbeige have nothing but this code,
# and it was read for the table above.
OWN_CODE = {
    "phi3": {"AutoConfig": "configuration_phi3.Phi3Config", "AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM"},
    "k2_horizon": {
        "AutoConfig": "configuration_k2_horizon.K2HorizonConfig",
        "AutoModel": "modeling_k2_horizon.K2HorizonModel",
        "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM",
    },
    "nanbeige": {
        "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
        "AutoModel": "modeling_nanbeige.NanbeigeModel",
        "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
    },
}


@dataclass(frozen=True)
class Whole:
    """A model of several parts, of which this tool takes the decoder."""

    name: str
    keys: str
    prefix: str            # in front of the names of the decoder's weights
    others: tuple          # what the names of the other parts begin with
    note: str


WHOLES = {
    "mistral3": Whole(
        "Mistral3ForConditionalGeneration",
        "image_token_index multimodal_projector_bias projector_hidden_act spatial_merge_size vision_config vision_feature_layer",
        "language_model.",
        ("vision_tower.", "multi_modal_projector."),
        "The model also looks at pictures. The file holds its language part only.",
    )
}


def needed(c, key):
    if c.get(key) is None:
        raise Refused(f"config.json does not say {key}, and this tool does not guess it.")
    return c[key]


def language_part(c):
    """(the settings of the decoder, the Whole that it is a part of, or None)"""
    if c.get("quantization_config") or (c.get("text_config") or {}).get("quantization_config"):
        raise Refused("The weights are already rounded (quantization_config). Take the original model instead; some authors keep it under a name with BF16 at its end.")
    whole = WHOLES.get(c.get("model_type"))
    if whole is None:
        return c, None
    check_class(c, whole.name)
    inner = dict(needed(c, "text_config"))
    tie = "tie_word_embeddings"
    if len(said := {x[tie] for x in (c, inner) if x.get(tie) is not None}) > 1:
        raise Refused(f"config.json says both true and false for {tie}.")
    inner |= {tie: said.pop()} if said else {}
    outside = unknown({k: v for k, v in c.items() if k != "text_config" and v != inner.get(k)}, set(whole.keys.split()) | SILENT)
    refuse_unknown(outside)
    if inner.get("model_type") not in TYPES:
        raise Refused(unknown_type(inner.get("model_type")))
    return {**outside, **inner, "architectures": [TYPES[inner["model_type"]].name]}, whole


def unknown_type(kind):
    return f"Models of the type {kind} are not supported; supported are {', '.join([*TYPES, *WHOLES])}."


def check_class(c, name):
    if c.get("architectures") != [name]:
        raise Refused(f"config.json names the class {c.get('architectures')}; for the type {c['model_type']} this tool knows {name} only.")


# Other names for the same numbers, as some tools for training write them beside the known ones.
SAME = {"ffn_hidden_size": "intermediate_size", "kv_channels": "head_dim", "num_query_groups": "num_key_value_heads", "rotary_base": "rope_theta", "seq_length": "max_position_embeddings"}


def unknown(c, known):
    return {k: v for k, v in c.items() if k not in known and v is not None and not (k in SAME and v == c.get(SAME[k]))}


def is_remark(value):
    return value is False or isinstance(value, str)


def refuse_unknown(found):
    if names := sorted(k for k, v in found.items() if not is_remark(v)):
        raise Refused(f"config.json holds {', '.join(names)}, which this tool does not know; it may change what the model computes.")


def known_keys(c):
    t = TYPES[c["model_type"]]
    code = {k: v for k, v in (c.get("auto_map") or {}).items() if k != "AutoTokenizer"}
    keys = SILENT | HANDLED | set(t.keys.split()) | set(t.must) | set(t.sizes.values()) | {"lm_head_bias"}
    return keys | ({"auto_map"} if code == OWN_CODE.get(c["model_type"]) else set())


def notes(c, whole):
    """Sentences for the user: what of the model is left out, and what was taken for a remark."""
    found = [f"{k} = {json.dumps(v)[:60]}" for k, v in sorted(unknown(c, known_keys(c)).items())]
    told = f"config.json also holds {', '.join(found)}. This tool does not know that and takes it for a remark that changes nothing."
    again = f"The model runs its {c['num_hidden_layers']} layers {passes(c)} times. Here every pass counts as layers of its own; their weights are stored once."
    return ([whole.note] if whole else []) + ([again] if passes(c) > 1 else []) + ([told] if found else [])


def check(c):
    kind = c.get("model_type")
    if kind not in TYPES:
        raise Refused(unknown_type(kind))
    t = TYPES[kind]
    check_class(c, t.name)
    refuse_unknown(unknown(c, known_keys(c)))
    for key, allowed in {**ONLY, "lm_head_bias": (False, None), **t.only}.items():
        if key in c and c[key] not in allowed:
            raise Refused(f"config.json sets {key} to {json.dumps(c[key])}; this tool can only write {json.dumps(allowed[0])}.")
    for key, value in t.must.items():
        allowed = value if isinstance(value, tuple) else (value,)
        if c.get(key) not in allowed:
            raise Refused(f"config.json sets {key} to {json.dumps(c.get(key))}; for the type {kind} this tool can only write {json.dumps(allowed[0])}.")
    if other := sorted(set(c.get("layer_types") or ()) - {*WHOLE_TEXT, "sliding_attention"}):
        raise Refused(f"Some layers are of the kind {other[0]} (layer_types); this tool only writes layers with attention.")


# The rotary positions


def rope_settings(c):
    """What config.json says about them: older files under rope_scaling, newer ones under rope_parameters."""
    old, new = (one_spelling(c.get(k) or {}) for k in ("rope_scaling", "rope_parameters"))
    if old and new and any(k not in new or new[k] != v for k, v in old.items()):
        raise Refused("config.json describes the rotary positions twice, under rope_scaling and under rope_parameters, and not in the same way.")
    return new or old


def one_spelling(rope):
    """The way of scaling is called type in older files and rope_type in newer ones."""
    return {("rope_type" if k == "type" and "rope_type" not in rope else k): v for k, v in rope.items() if v is not None}


def one_rotation(c, rope, width):
    rope = one_spelling(rope)
    inside, outside = rope.pop("rope_theta", None), c.get("rope_theta")
    base = inside or outside or TYPES[c["model_type"]].base
    if base is None:
        raise Refused("config.json does not say rope_theta, and this tool does not guess it.")
    if outside not in (None, base):
        raise Refused(f"config.json gives two values for rope_theta, {inside} and {outside}.")
    before = "original_max_position_embeddings"
    if c.get(before) and rope.get(before) not in (None, c[before]):
        raise Refused(f"config.json gives two values for {before}.")
    for key in (before, "partial_rotary_factor"):  # some authors keep these two beside the other settings
        rope[key] = c.get(key) or rope.get(key)
    if rope.pop("partial_rotary_factor") not in (None, c.get("partial_rotary_factor") or 1.0):
        raise Refused("config.json gives no single partial_rotary_factor, and this tool does not guess it.")
    way = rope.get("rope_type", "default")
    if way not in TYPES[c["model_type"]].ways:
        raise Refused(f"The rotary positions are scaled in a way that this tool does not know for the type {c['model_type']} ({way}).")
    if way == "default":
        rope.pop(before)  # it says nothing where nothing is scaled
    return read_rotation(rope, base, width, needed(c, "max_position_embeddings"))


def rotation_fields(c, head_dim):
    """(the fields of record.Config about the rotation, the number of positions up to which they hold)"""
    turned = int(head_dim * (c.get("partial_rotary_factor") or 1.0))
    rope, kinds, layers = rope_settings(c), c.get("layer_types") or (), ()
    if c["model_type"] == "olmo3":  # the layers with a window turn by the base alone, the others by what the settings say
        if "full_attention" in rope or "sliding_attention" in rope:
            near, rope = rope.get("sliding_attention") or {}, rope.get("full_attention") or {}
            if one_rotation(c, near, turned) != one_rotation(c, {"rope_theta": rope.get("rope_theta")}, turned):
                raise Refused("config.json scales the rotary positions of the layers with a window, which this tool does not know.")
        if len(kinds) != needed(c, "num_hidden_layers"):
            raise Refused("config.json does not say for every layer whether it has a window (layer_types).")
        layers = tuple(i for i, kind in enumerate(kinds) if kind in WHOLE_TEXT)
    r = one_rotation(c, rope, turned)
    fields = {"theta": r.base, "frequencies": r.frequencies, "rope_gain": r.gain, "turned": 0 if turned == head_dim else turned}
    return fields | ({"frequency_layers": layers} if r.frequencies else {}), r.longest


def unturned_layers(c):
    if c["model_type"] != "smollm3":
        return ()
    turns, every = c.get("no_rope_layers"), c.get("no_rope_layer_interval")
    if not turns and not every:
        raise Refused("config.json does not say which layers leave the positions out (no_rope_layers).")
    turns = turns or [int((i + 1) % every != 0) for i in range(needed(c, "num_hidden_layers"))]
    if len(turns) != c["num_hidden_layers"]:
        raise Refused("no_rope_layers in config.json does not have one value for every layer.")
    return tuple(i for i, turn in enumerate(turns) if not turn)


# The whole


def passes(c):
    """How many times the model runs its layers."""
    return needed(c, "num_loops") if "num_loops" in TYPES[c["model_type"]].keys.split() else 1


def limits(c, turn_limit):
    """[(positions, why no more)]"""
    found = [(needed(c, "max_position_embeddings"), "The model was made for {} positions")]
    window = c["sliding_window"] if "sliding_window" in c else TYPES[c["model_type"]].window
    if window and c.get("use_sliding_window") is not False:
        found.append((window, "The model looks back over {} positions only"))
    elif "sliding_attention" in (c.get("layer_types") or ()):
        raise Refused("Some layers look back over a window (layer_types), but config.json does not say how long it is.")
    if turn_limit:
        found.append((turn_limit, "Behind {} positions the model turns its heads in another way"))
    return found


def choose_context(asked, found):
    longest, why = min(found)
    if asked is None:
        return min(CONTEXT, longest // 64 * 64)
    if asked > longest:
        raise Unusable(f"{why.format(longest)}; {asked} were asked for.")
    if asked < 64 or asked % 4:  # a GPU joins the operators of an attention only for a cache of such a length
        raise Unusable(f"The context has to be a multiple of 4 and at least 64; {asked} was asked for.")
    return asked


def without_doubles(config):
    """A cache whose length is no other size of the model. Many are 4,096 wide, and then the proof of the graph can not tell the two apart and has
    to run at full length, which takes ten times as long."""
    group = config.heads // config.kv_heads
    sizes = other_sizes(config) | {group * tokens for tokens in (64, 256, 1024)}
    return replace(config, cache=next((n for n in range(config.cache, 63, -64) if n not in sizes), config.cache))


def to_config(c, context=None):
    """The Config for the graph writer. `context` is the number of tokens that the file shall have room for."""
    check(c)
    t = TYPES[c["model_type"]]
    sizes = {ours: needed(c, theirs if c.get(theirs) is not None else t.same.get(theirs, theirs)) for ours, theirs in {**SIZES, **t.sizes}.items()}
    if c.get("head_dim") is None and sizes["hidden"] % sizes["heads"]:
        raise Refused("config.json gives no head_dim, and hidden_size is not a multiple of num_attention_heads.")
    head_dim = c.get("head_dim") or sizes["hidden"] // sizes["heads"]
    for key in ("attention_head_dim", "kv_channels", "rope_head_dim"):
        if c.get(key) not in (None, head_dim):
            raise Refused(f"config.json gives two sizes of a head (head_dim and {key}).")
    rotation, turn_limit = rotation_fields(c, head_dim)
    cache = choose_context(context, limits(c, turn_limit))
    scale = float(needed(c, "attention_multiplier")) if "attention_multiplier" in t.keys else 0.0
    own, sizes["layers"] = sizes["layers"], sizes["layers"] * passes(c)
    between = tuple(range(own - 1, sizes["layers"] - 1, own))
    try:
        config = Config(**sizes, head_dim=head_dim, cache=cache, q_scale=scale, unrotated=unturned_layers(c), norms_between=between, **rotation, **t.config)
        if context in (config.kv_heads, config.head_dim):
            raise Unusable(f"{context} is also a size of this model, and the test of the file could not tell the two apart. Take --context {context + 4}.")
        return config if context else without_doubles(config)
    except ValueError as e:
        raise Refused(f"config.json describes a decoder that this tool can not write: {e}.") from None


def factors(c):
    """Granite multiplies the token vectors, what each part adds, and the scores. Here the weights carry these factors. The last matrix gets
    the factor of the token table, so that a table which serves as both is stored once, and the gain of the last norm makes up for it."""
    if "residual_multiplier" not in TYPES[c["model_type"]].keys:
        return {}
    part, table = float(needed(c, "residual_multiplier")), float(needed(c, "embedding_multiplier"))
    return {"embed": table, "head": table, "norm": 1 / (table * float(needed(c, "logits_scaling"))), "o": part, "down": part}

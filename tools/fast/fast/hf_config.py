"""Reads config.json of an original model: which decoder it describes, and under which names the checkpoint keeps its weights.

config.json decides what the model computes, so nothing in it is passed over: a type that is not listed here, a value that the graph can not
express, and a key that this module does not know all end the work with one sentence. Only a text and a switch that is off are taken for
remarks when their key is not known, and the user is told; what changes a model comes with a number, a list or a switch that is on.
"""
import json
from dataclasses import dataclass, field, replace

from . import mixtures, passes as looped
from .errors import Refused, Unusable
from .graph import frequencies
from .hf_layers import active_window, check_schedule, scheduled, unturned_layers
from .hf_rotation import olmo_rotations, read_rotation, relic_rotations
from .lengths import without_doubles
from .record import Config, ExpertLinearConfig, LinearConfig, MixedConfig, Mixture
from .wholes import OWN_CODE, WHOLES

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
LINEAR = "linear_attention"                   # and one that keeps a matrix for each head in place of the text
SHORT = "conv"                                # or the last few tokens, for a convolution
PICTURES = "mrope_interleaved", "mrope_section"  # how three positions share a head where a picture is read; in a text the three are the same number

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
LFM = {
    "norm": "model.embedding_norm.weight", "in_norm": "operator_norm.weight", "post_norm": "ffn_norm.weight",
    "gate": "feed_forward.w1.weight", "up": "feed_forward.w3.weight", "down": "feed_forward.w2.weight",
}  # fmt: skip
CONVOLUTION = {"abc": "conv.in_proj.weight", "filter": "conv.conv.weight", "o": "conv.out_proj.weight"}


@dataclass(frozen=True)
class Type:
    """How a type of model differs from Llama."""

    name: str                                     # its class in the transformers library
    keys: str = ""                                # further keys of config.json that change nothing, or that this module reads
    must: dict = field(default_factory=dict)      # keys that have to be there with this value, because the graph knows no other
    config: dict = field(default_factory=dict)    # fields of record.Config that the type decides
    tensors: dict = field(default_factory=dict)   # weights that have another name than in Llama
    joined: dict = field(default_factory=dict)    # matrices that are one in the checkpoint, by the names of pack.JOINED
    mixed: str = ""                               # what layer_types calls its layers without such an attention
    other: dict = field(default_factory=dict)     # and the names of the weights in these layers
    by_head: tuple = ()                           # two matrices whose rows take turns in one of the checkpoint, head by head; it has the name of the first
    less_one: tuple = ()                          # gains that are stored as what they are more than 1
    rope: tuple = ()                              # further rotary settings that this module knows
    begin: dict = field(default_factory=dict)     # {another beginning of the names of weights: how they begin with the other authors}
    others: tuple = ()                            # what the names of weights begin with that no answer needs
    sizes: dict = field(default_factory=dict)     # sizes that have another name than in Llama
    output_bits: int = 4                          # of the output matrix in a file with --bits 4, where the user says nothing
    only: dict = field(default_factory=dict)      # values that it takes in place of those in ONLY
    ways: tuple = ("default", "llama3", "yarn")   # the ways of scaling the rotary positions that the type can have
    # What the transformers library takes where config.json is silent:
    head_dim: int | None = None                   # else the hidden size by the number of heads
    window: int | None = None                     # how far a layer looks back
    near: bool = False                            # the layers with a window get it in the graph; else no file has room for more tokens than the window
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
    "qwen3": Type("Qwen3ForCausalLM", config={"qk_norm": "before"}, head_dim=128, window=4096),
    "relic": Type(  # Qwen 3, but the layers with a window turn by a base of their own. config.json calls it qwen3, see `settled`
        "Y2kSwaForCausalLM",
        "rope_local_base_freq",
        must={"use_sliding_window": True, "attention_bias": (False, None)},
        config={"qk_norm": "before"},
        ways=("default",),
        near=True,
    ),
    "qwen3_vl_text": Type("Qwen3VLTextModel", config={"qk_norm": "before"}, rope=PICTURES, ways=("default",)),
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
    "olmo3": Type("Olmo3ForCausalLM", config={"qk_norm": "whole", "norms_behind": True}, tensors=BEHIND, window=4096, near=True),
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
    "qwen3_5_text": Type(  # three layers of four have linear attention
        "Qwen3_5ForCausalLM",
        "full_attention_interval linear_num_key_heads linear_num_value_heads linear_value_head_dim mamba_ssm_dtype mtp_num_hidden_layers mtp_use_dedicated_embeddings partial_rotary_factor",
        must={"attn_output_gate": (True, None), "rms_norm_eps": 1e-6, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "output_gate_type": (None, "silu", "swish"), "mlp_only_layers": ([], None)},
        config={"qk_norm": "before", "channel_gates": True, "gate_groups": ("z", "ba"), "log_rate": True},
        mixed=LINEAR,
        other={
            "channels": "linear_attn.in_proj_qkv.weight", "filter": "linear_attn.conv1d.weight", "z": "linear_attn.in_proj_z.weight",
            "b": "linear_attn.in_proj_b.weight", "a": "linear_attn.in_proj_a.weight", "a_bias": "linear_attn.dt_bias", "a_log": "linear_attn.A_log",
            "out_norm": "linear_attn.norm.weight", "o": "linear_attn.out_proj.weight",
        },
        by_head=("q", "channel_gate"),
        less_one=("in_norm", "post_norm", "qn", "kn", "norm"),
        rope=(*PICTURES, "partial_rotary_factor"),
        begin={"model.language_model.": "model."},
        others=("mtp.", "model.visual."),
        ways=("default",),
        head_dim=256,
        output_bits=8,  # as in the files that are published for this family
    ),
    "lfm2": Type(  # LFM 2 and 2.5: a short convolution in place of the attention in two layers of three; what only its training used is read by nobody
        "Lfm2ForCausalLM",
        "block__name_mlp block_auto_adjust_ff_dim block_ffn_dim_multiplier block_ffn_te_autocast block_ffn_use_quantized_params block_mlp_init_scale block_multiple_of "
        "block_out_init_scale block_sequence_parallel_norm_across_tp block_use_xavier_init conv_use_xavier_init ffn_te_autocast ffn_use_quantized_params full_attn_idxs "
        "lfm2_attention_backend lfm2_flash_varlen_blhd_fastpath lfm2_frozen_input_grad_only_linear mm_config_image_embedder sequence_parallel_norm_across_tp",
        must={"conv_L_cache": 3, "conv_bias": (False, None), "block_use_swiglu": (True, None), "use_pos_enc": (True, None), "output_softcap": (0.0, None)},
        config={"qk_norm": "before"},
        tensors={**LFM, "qn": "self_attn.q_layernorm.weight", "kn": "self_attn.k_layernorm.weight", "o": "self_attn.out_proj.weight"},
        mixed=SHORT,
        other=CONVOLUTION,
        sizes={"norm_eps": "norm_eps"},
        ways=("default",),
        tied=True,
        base=1000000.0,
    ),
    "lfm3": Type(  # half of its layers have the convolution, over seven tokens; a norm before and behind each part, and a gate for each head
        "Lfm3ForCausalLM",
        must={"conv_L_cache": 7, "conv_bias": (False, None), "use_sandwich_norm": (True, None), "use_attention_gate": (True, None)},
        config={"qk_norm": "before", "head_gates": True, "extra_norms": True},
        tensors={**LFM, "attn_post_norm": "post_operator_norm.weight", "ffn_post_norm": "post_ffn_norm.weight", "head_gate": "self_attn.gate_proj.weight"},
        mixed=SHORT,
        other=CONVOLUTION,
        sizes={"norm_eps": "norm_eps"},
        ways=("default",),
        window=256,
        near=True,
        tied=True,
    ),
    "dory2": Type("Dory2ForCausalLM", looped.KEYS),
}
TYPES["qwen3_5_moe_text"] = replace(  # the same layers; behind each stand routed experts and, beside them, a dense part with a gate
    TYPES["qwen3_5_text"],
    name="Qwen3_5MoeForCausalLM", sizes={"ffn": "shared_expert_intermediate_size"},
    keys=TYPES["qwen3_5_text"].keys + " moe_intermediate_size num_experts num_experts_per_tok output_router_logits router_aux_loss_coef",
    tensors={
        "gate": "mlp.shared_expert.gate_proj.weight", "up": "mlp.shared_expert.up_proj.weight", "down": "mlp.shared_expert.down_proj.weight",
        "shared_gate": "mlp.shared_expert_gate.weight", "expert_router": "mlp.gate.weight",
    },
)
TYPES["minicpm5_moe"] = Type(
    "MiniCPM5MoeForCausalLM",
    "n_routed_experts n_shared_experts num_experts_per_tok moe_intermediate_size first_k_dense_replace mlp_layer_types "
    "n_group topk_group norm_topk_prob routed_scaling_factor use_gated_attention",
    tensors={"expert_router": "mlp.gate.weight", "expert_bias": "mlp.gate.e_score_correction_bias"},
    config={"channel_gates": True}, by_head=("q", "channel_gate"), ways=("default",), head_dim=128, base=5_000_000.,
    only={"sliding_window": (None,), "use_sliding_window": (False, None), "max_window_layers": (None,),
          "output_router_logits": (False,), "mlp_hidden_act": ("silu",), "scoring_func": ("sigmoid",)},
)

# Paired decoders and models with a schedule of single blocks.
DECODERS = TYPES | {"nemotron_h": Type("NemotronHForCausalLM", begin={"model.": "backbone."}, tensors={"embed": "backbone.embeddings.weight"})}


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
        return settled(c), None
    check_class(c, whole.name)
    if whole.flat:
        kind, others = needed(c, "text_model_type"), {*whole.keys.split(), *own_code(c)}
        if kind not in TYPES:
            raise Refused(unknown_type(kind))
        return {k: v for k, v in c.items() if k not in others} | {"model_type": kind, "architectures": [TYPES[kind].name]}, whole
    inner = settled(dict(needed(c, "text_config")))
    tie = "tie_word_embeddings"
    if len(said := {x[tie] for x in (c, inner) if x.get(tie) is not None}) > 1:
        raise Refused(f"config.json says both true and false for {tie}.")
    inner |= {tie: said.pop()} if said else {}
    inside = {**(inner.get("rope_parameters") or inner.get("rope_scaling") or {}), **inner}  # some authors write a setting of the rotation once more outside
    outside = unknown({k: v for k, v in c.items() if k != "text_config" and v != inside.get(k)}, set(whole.keys.split()) | SILENT | own_code(c))
    refuse_unknown(outside)
    if inner.get("model_type") not in TYPES:
        raise Refused(unknown_type(inner.get("model_type")))
    return {**outside, **inner, "architectures": [TYPES[inner["model_type"]].name]}, whole


def settled(c):
    """LFM has names of its own for three settings, and they win over the usual names; a fourth says how the width of the feed-forward part is made.
    The settings with the usual names alone, as the classes of these models make them. Relic is told from Qwen 3 by its class alone."""
    if c.get("model_type") == "qwen3" and c.get("architectures") == [TYPES["relic"].name]:
        return {**c, "model_type": "relic"}
    if c.get("model_type") not in ("lfm2", "lfm3"):
        return scheduled(c)
    check_schedule(c)
    c = dict(c)
    for own, usual in (("tie_embedding", "tie_word_embeddings"), ("block_ff_dim", "intermediate_size")):
        if (said := c.pop(own, None)) is not None:
            c[usual] = said
    attention, count = c.get("full_attn_idxs"), c.get("num_hidden_layers")
    if c.get("layer_types") is None and attention is not None and count:
        c["layer_types"] = ["full_attention" if i in attention else SHORT for i in range(count)]
    if c["model_type"] == "lfm2" and c.get("block_auto_adjust_ff_dim", True) and c.get("intermediate_size"):
        width, times, every = int(2 * c["intermediate_size"] / 3), c.get("block_ffn_dim_multiplier", 1.0), c.get("block_multiple_of", 256)
        c["intermediate_size"] = width if times is None else -(-int(times * width) // every) * every
    return c


def own_code(c):
    """{"auto_map"} where it names the code that this module was written for, or none."""
    code = {k: v for k, v in (c.get("auto_map") or {}).items() if k != "AutoTokenizer"}
    return {"auto_map"} if code == OWN_CODE.get(c["model_type"], {}) else set()


def unknown_type(kind):
    return f"Models of the type {kind} are not supported; supported are {', '.join([*DECODERS, *WHOLES])}."


def check_class(c, name):
    if name == "MiniCPM5MoeForCausalLM" and c.get("architectures") == ["MiniCPM5MoEForCausalLM"]:
        return
    if c.get("architectures") != [name]:
        raise Refused(f"config.json names the class {c.get('architectures')}; for the type {c['model_type']} this tool knows {name} only.")


# Other names for the same numbers, as some tools for training write them beside the known ones.
SAME = {
    "ffn_hidden_size": "intermediate_size", "kv_channels": "head_dim", "num_query_groups": "num_key_value_heads", "rotary_base": "rope_theta", "seq_length": "max_position_embeddings",
    "block_dim": "hidden_size", "conv_dim": "hidden_size", "conv_dim_out": "hidden_size", "num_heads": "num_attention_heads", "block_norm_eps": "norm_eps", "theta": "rope_theta",
}  # fmt: skip


def unknown(c, known):
    return {k: v for k, v in c.items() if k not in known and v is not None and not (k in SAME and v == c.get(SAME[k]))}


def is_remark(value):
    return value is False or isinstance(value, str)


def refuse_unknown(found):
    if names := sorted(k for k, v in found.items() if not is_remark(v)):
        raise Refused(f"config.json holds {', '.join(names)}, which this tool does not know; it may change what the model computes.")


def known_keys(c):
    t = TYPES[c["model_type"]]
    return SILENT | HANDLED | set(t.keys.split()) | set(t.must) | set(t.only) | set(t.sizes.values()) | {"lm_head_bias"} | own_code(c)


def notes(c, whole):
    """Sentences for the user: what of the model is left out, and what was taken for a remark."""
    if c["model_type"] == "nemotron_h":
        return []
    found = [f"{k} = {json.dumps(v)[:60]}" for k, v in sorted(unknown(c, known_keys(c)).items())]
    told = f"config.json also holds {', '.join(found)}. This tool does not know that and takes it for a remark that changes nothing."
    again = f"The model runs its {c['num_hidden_layers']} layers {passes(c)} times. Here every pass counts as layers of its own; their weights are stored once."
    ahead = "The author's layers for guessing several tokens ahead (mtp), if the checkpoint has them, are left out. No answer depends on them."
    return ([whole.note] if whole else []) + ([ahead] if c.get("mtp_num_hidden_layers") else []) + ([again] if passes(c) > 1 else []) + ([told] if found else [])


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
    if other := sorted(set(c.get("layer_types") or ()) - {*WHOLE_TEXT, "sliding_attention", t.mixed}):
        raise Refused(f"Some layers are of the kind {other[0]} (layer_types); for the type {kind} this tool can not write them.")


# The rotary positions


def rope_settings(c):
    """What config.json says about them: older files under rope_scaling, newer ones under rope_parameters."""
    old, new = (one_spelling(c.get(k) or {}) for k in ("rope_scaling", "rope_parameters"))
    if c.get("model_type") == "ministral3":
        for settings in (old, new):
            if settings.pop("max_position_embeddings", None) not in (None, c.get("max_position_embeddings")):
                raise Refused("The rotation and model lengths differ. Use matching values for max_position_embeddings in config.json.")
        if not (old or new):
            raise Refused("Ministral 3 needs explicit rotation settings. Use a config.json with rope_parameters or rope_scaling.")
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
    if rope.pop("partial_rotary_factor") not in (None, turned_share(c)):
        raise Refused("config.json gives no single partial_rotary_factor, and this tool does not guess it.")
    for key in TYPES[c["model_type"]].rope:
        rope.pop(key, None)
    way = rope.get("rope_type", "default")
    if way not in TYPES[c["model_type"]].ways:
        raise Refused(f"The rotary positions are scaled in a way that this tool does not know for the type {c['model_type']} ({way}).")
    if way == "default":
        rope.pop(before)  # it says nothing where nothing is scaled
    return read_rotation(rope, base, width, needed(c, "max_position_embeddings"))


def turned_share(c):
    """The part of a head that the positions turn, given on its own or among the rotary settings."""
    key = "partial_rotary_factor"
    if key not in TYPES[c["model_type"]].rope:
        return c.get(key) or 1.0
    said = {x for x in (c.get(key), rope_settings(c).get(key)) if x is not None}
    if not said and c["model_type"] in ("qwen3_5_text", "qwen3_5_moe_text"):
        return 0.25
    if len(said) != 1:
        raise Refused(f"config.json gives no single {key}, and this tool does not guess it.")
    return said.pop()


def kinds_of_layers(c):
    kinds = c.get("layer_types") or ()
    if len(kinds) != needed(c, "num_hidden_layers"):
        raise Refused("config.json does not say for every layer which kind it is (layer_types).")
    return kinds


def mixed_layers(c):
    """The class of record that knows the layers of this type of model, and its fields about those without an ordinary attention."""
    if c["model_type"] == "minicpm5_moe":
        return mixtures.minicpm(c)
    mixed = TYPES[c["model_type"]].mixed
    if not mixed:
        return Config, {}
    fields = {"conv_layers": tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind == mixed)}
    if mixed == SHORT:
        return MixedConfig, fields | {"conv_length": needed(c, "conv_L_cache")}
    sizes = {"linear_heads": "linear_num_value_heads", "linear_keys": "linear_num_key_heads", "linear_value": "linear_value_head_dim"}
    fields |= {ours: needed(c, theirs) for ours, theirs in sizes.items()}
    if "num_experts" not in TYPES[c["model_type"]].keys.split():
        return LinearConfig, fields
    every = tuple(range(c["num_hidden_layers"]))  # the layers with experts, with a dense part beside them, and with a gate for that part
    mixture = Mixture(*(needed(c, key) for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size")))
    return ExpertLinearConfig, fields | dict(expert_layers=every, shared_layers=every, gated_shared=every, shared_width=needed(c, "shared_expert_intermediate_size"), mixture=mixture)


def window(c):
    return active_window(c, DECODERS[c["model_type"]].window)


def near_layers(c, cache):
    """The fields of record.Config about the layers that see only the last tokens, where the file has room for more."""
    if not TYPES[c["model_type"]].near or not window(c) or window(c) >= cache:
        return {}
    layers = tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind == "sliding_attention")
    return {"window": window(c), "window_layers": layers} if layers else {}


def in_groups(turned, width):
    """How many numbers of a head turn. A graph for a GPU has no way to turn a part of a head but in groups of eight."""
    if turned <= 0:
        raise Refused("No part of the head would turn. Use a partial_rotary_factor that turns at least one group of eight.")
    if turned != width and turned % 8:
        raise Refused(f"The positions turn {turned} of the {width} numbers of a head. Choose a partial_rotary_factor that turns a multiple of eight.")
    return turned


def two_rotations(c, width):
    """LFM 3: the layers with a window turn whole heads, by a base of their own. The others turn the first numbers of both halves of a head, and the rest
    stays as it is. The author's code calls that `default` as well, the transformers library `proportional`."""
    rope = rope_settings(c)
    near, far = (one_spelling(rope.get(kind) or {}) for kind in ("sliding_attention", "full_attention"))
    layers = tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind in WHOLE_TEXT)
    if not layers and "sliding_attention" in rope:
        return {"theta": one_rotation(c, near, width).base}, None
    share = far.pop("partial_rotary_factor", None)
    if set(rope) != {"sliding_attention", "full_attention"} or not share or near.get("partial_rotary_factor") not in (None, 1):
        raise Refused("config.json does not say for both kinds of layers how their heads turn (rope_parameters), and this tool does not guess it.")
    if far.get("rope_type") == "proportional":
        far["rope_type"] = "default"
    near, far = one_rotation(c, near, width), one_rotation(c, far, width)
    turns = frequencies(far.base, width)
    turns[in_groups(int(share * width), width) // 2 :] = 0
    return {"theta": near.base, "frequencies": tuple(turns.tolist()), "frequency_layers": layers}, None


def rotation_fields(c, head_dim):
    """(the fields of record.Config about the rotation, the number of positions up to which they hold)"""
    if c["model_type"] == "lfm3":
        return two_rotations(c, head_dim)
    if c["model_type"] == "relic":
        return relic_rotations(c, tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind in WHOLE_TEXT), head_dim)
    turned = in_groups(int(head_dim * turned_share(c)), head_dim)
    if c["model_type"] == "olmo3":
        layers = tuple(i for i, kind in enumerate(kinds_of_layers(c)) if kind in WHOLE_TEXT)
        return olmo_rotations(c, layers, turned)
    r = one_rotation(c, rope_settings(c), turned)
    return {"theta": r.base, "frequencies": r.frequencies, "rope_gain": r.gain, "turned": 0 if turned == head_dim else turned}, r.longest


# The whole


def passes(c):
    """How many times the model runs its layers."""
    return needed(c, "num_loops") if "num_loops" in DECODERS[c["model_type"]].keys.split() else 1


def limits(c, turn_limit):
    """[(positions, why no more)]"""
    found = [(needed(c, "max_position_embeddings"), "The model was made for {} positions")]
    if (length := window(c)) and not TYPES[c["model_type"]].near:
        found.append((length, "The model looks back over {} positions only"))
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


def to_config(c, context=None, count=None):
    """The Config for the graph writer. `context` is the number of tokens that the file shall have room for."""
    if c.get("model_type") == "dory2":
        return looped.settings(c, context, count)
    if count is not None:
        raise Unusable("--passes is only for models of type dory2.")
    if c.get("model_type") == "nemotron_h":
        from .nemotron import config as nemotron_config

        return nemotron_config(c, context)
    if c.get("model_type") == "minicpm5_moe":
        c = mixtures.minicpm_settings(c)
    c = scheduled(c)
    check(c)
    t = TYPES[c["model_type"]]
    sizes = {ours: needed(c, theirs if c.get(theirs) is not None else t.same.get(theirs, theirs)) for ours, theirs in {**SIZES, **t.sizes}.items()}
    head_dim = c.get("head_dim") or t.head_dim
    if head_dim is None and sizes["hidden"] % sizes["heads"]:
        raise Refused("config.json gives no head_dim, and hidden_size is not a multiple of num_attention_heads.")
    head_dim = head_dim or sizes["hidden"] // sizes["heads"]
    for key in ("attention_head_dim", "kv_channels", "rope_head_dim"):
        if c.get(key) not in (None, head_dim):
            raise Refused(f"config.json gives two sizes of a head (head_dim and {key}).")
    rotation, turn_limit = rotation_fields(c, head_dim)
    bounds = limits(c, turn_limit)
    cache = choose_context(context, bounds)
    scale = float(needed(c, "attention_multiplier")) if "attention_multiplier" in t.keys else 0.0
    if "attention_multiplier" in t.keys and scale == 0:
        raise Refused("This tool cannot write zero attention scaling. Use a checkpoint with a nonzero attention_multiplier.")
    own, sizes["layers"] = sizes["layers"], sizes["layers"] * passes(c)
    between = tuple(range(own - 1, sizes["layers"] - 1, own))
    try:
        kind, more = mixed_layers(c)
        config = kind(**sizes, head_dim=head_dim, cache=cache, q_scale=scale, unrotated=unturned_layers(c), norms_between=between, **rotation, **more, **near_layers(c, cache), **t.config)
        if context is None:
            config = without_doubles(config)
        taken = config.kv_heads, config.head_dim
        if config.cache not in taken:
            return config
        longest = min(bounds)[0]
        for n in (config.cache + 4, config.cache - 4, config.cache + 8, config.cache - 8):
            if 64 <= n <= longest and n not in taken:
                if context is None:
                    return replace(config, cache=n)
                raise Unusable(f"The file check cannot distinguish context {context} from a model dimension. Take --context {n}.")
        raise Unusable("No context fits this model and its file check. Use a checkpoint that allows a longer context.")
    except ValueError as e:
        raise Refused(f"config.json describes a decoder that this tool can not write: {e}.") from None


def factors(c):
    """Granite multiplies the token vectors, what each part adds, and the scores. Here the weights carry these factors. The last matrix gets
    the factor of the token table, so that a table which serves as both is stored once, and the gain of the last norm makes up for it."""
    if "residual_multiplier" not in DECODERS[c["model_type"]].keys:
        return {}
    part, table = float(needed(c, "residual_multiplier")), float(needed(c, "embedding_multiplier"))
    logits = float(needed(c, "logits_scaling"))
    if not table or not logits:
        raise Refused("Cannot scale the last norm. Use a checkpoint with nonzero embedding_multiplier and logits_scaling.")
    return {"embed": table, "head": table, "norm": 1 / (table * logits), "o": part, "down": part}

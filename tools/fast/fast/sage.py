"""Sage-NCP Preview. Line numbers refer to configuration_sage_ncp.py."""
from dataclasses import dataclass
import math

import numpy as np

from .errors import Refused
from .hf_rotation import check_number, yarn
from .record import LinearConfig

KIND = "sage_ncp"
CODE = dict(AutoConfig="configuration_sage_ncp.SageNCPConfig", AutoModelForCausalLM="modeling_sage_ncp.SageNCPForCausalLM")
STAGES = "encoder", "predictor", "decoder"
FIXED = dict(attention_output_gate=False, branch_output_rmsnorm=True, concept_merge_mode="raw_logits", mla_rotary_percent=1.,
             self_mudd_block_size=4, cross_mudd_block_size=4, linear_conv_kernel_dim=4, linear_key_head_dim=128,
             chunk_size=4, shift_tokens=3, tie_word_embeddings=False, use_cache=False, runtime_mode="pure_hf_full_prefix_recompute",
             layernorm_epsilon=1e-6, rms_norm_eps=1e-6, mudd_epsilon=1e-6, cross_mudd_epsilon=1e-6,
             concept_route_epsilon=1e-5, concept_hlm_learnable_target_norm=True)


@dataclass(frozen=True)
class Sage(LinearConfig):
    sage = True
    depths: tuple = ()
    q_rank: int = 0
    kv_rank: int = 0
    books: int = 0
    entries: int = 0

    @property
    def banks(self):
        return tuple(1 + (n + 3) // 4 for n in self.depths[:2])

    @property
    def histories(self):
        return "kv_cache_c_pool", "kv_cache_c_concept"


def require(settings, fixed):
    for key, value in fixed.items():
        x = settings.get(key, value)
        if x != value or not (type(x) is type(value) or type(value) is float and type(x) is int):
            raise Refused(f"Sage-NCP needs {key} set to {value}.")


def rotation(s, base, fraction):
    # configuration 10-54, 214-221 and rotary_sage_ncp.py 34-54
    if not isinstance(s, dict):
        raise Refused("Give explicit YaRN settings for Sage-NCP.")
    s = dict(s)
    if "type" in s:
        require(s, dict(type="yarn"))
        s.setdefault("rope_type", s.pop("type"))
    required = dict(rope_type="yarn", mscale=1., mscale_all_dim=0., rope_theta=float(base), partial_rotary_factor=fraction)
    require(s, required)
    if s.get("rope_type") != "yarn" or type(s.get("truncate", True)) is not bool:
        raise Refused("Use YaRN with a boolean truncate setting.")
    if extra := s.keys() - required.keys() - {"factor", "original_max_position_embeddings", "truncate", "beta_fast", "beta_slow", "attention_factor"}:
        raise Refused(f"Sage-NCP does not use the rotary setting {min(extra)}.")
    before = s.get("original_max_position_embeddings")
    if type(before) is not int or before < 1:
        raise Refused("Give a positive integer for original_max_position_embeddings.")
    for key, default in (("factor", None), ("beta_fast", 32.), ("beta_slow", 1.)):
        check_number(key, s.setdefault(key, default))
    gain = 1 + .1 * math.log(s["factor"])
    check_number("attention_factor", s.setdefault("attention_factor", gain))
    if s["factor"] < 1 or s["beta_fast"] < s["beta_slow"] or not math.isclose(s["attention_factor"], gain, rel_tol=1e-12):
        raise Refused("Use a YaRN factor of at least one, beta_fast at least beta_slow and the matching attention_factor.")
    return s


def config(c, context):
    from .hf_config import check_class, choose_context

    check_class({"architectures": ["SageNCPForCausalLM"]} | c, "SageNCPForCausalLM")
    used = {"rotary_base", "rope_parameters", "rope_scaling", "architectures", "model_type", "dtype", "torch_dtype",
            "bos_token_id", "eos_token_id", "pad_token_id", "transformers_version", "_name_or_path", "validation_status"}

    def size(key, default):
        used.add(key)
        n = c.get(key, default)
        if type(n) is not int or n < 1:
            raise Refused(f"Give a positive integer for {key} in config.json.")
        return n

    # 64-104, 173-212
    depths = tuple(size(stage + "_layers", n) for stage, n in zip(STAGES, (8, 16, 8)))
    h, heads = size("hidden_size", 4096), size("num_attention_heads", 24)
    width = size("qk_pos_emb_head_dim", 64)
    d = size("qk_head_dim", 192) + width
    base = c.get("rotary_base", 1e7)
    check_number("rotary_base", base)
    if base <= 1 or width % 2:
        raise Refused("Sage-NCP needs rotary_base above one and an even qk_pos_emb_head_dim.")
    fixed = dict(auto_map=CODE, num_hidden_layers=sum(depths), num_key_value_heads=heads, head_dim=d,
                 rotary_percent=width/d, partial_rotary_factor=width/d, rope_theta=float(base),
                 encoder_cross_num_sources=1+(depths[0]+3)//4, predictor_cross_num_sources=1+(depths[1]+3)//4)
    for key in ("encoder_cross_num_sources", "predictor_cross_num_sources"):
        if c.get(key) is None:
            c = c | {key: fixed[key]}
    require(c, FIXED | fixed)
    if size("v_head_dim", 256) != d:
        raise Refused("Sage-NCP needs the same head width for keys and values.")
    turns = [rotation(c[k], base, width/d) for k in ("rope_parameters", "rope_scaling") if c.get(k) is not None]
    if not turns or turns[0] != turns[-1]:
        raise Refused("Give one consistent YaRN rotation in config.json.")
    # rotary_sage_ncp.py 40-54 rounds the powers and both subtractions to 32 bits.
    turn = yarn(turns[0], base, width, turns[0]["original_max_position_embeddings"], dtype=np.float32)
    books = size("num_codebooks", 32)
    if h % books:
        raise Refused("Make hidden_size divisible by num_codebooks.")
    cache = choose_context(context, [(size("max_position_embeddings", 8192), "Sage-NCP was made for {} positions")])
    layers = [i % 4 != 3 for n in depths for i in range(n)]
    try:
        result = Sage(layers=sum(depths), depths=depths, hidden=h, heads=heads, kv_heads=heads, head_dim=d, turned=width,
                      ffn=size("intermediate_size", 12288), vocab=size("vocab_size", 248320), cache=cache, theta=base,
                      frequencies=turn.frequencies, rope_gain=turn.gain, norm_eps=1e-6, activation_note="fp32",
                      q_rank=size("q_lora_rank", 1536), kv_rank=size("kv_lora_rank", 512), books=books, entries=size("codebook_size", 128),
                      conv_layers=tuple(i for i, linear in enumerate(layers) if linear), log_rate=True,
                      linear_heads=size("linear_num_value_heads", 32), linear_keys=size("linear_num_key_heads", 16),
                      linear_value=size("linear_value_head_dim", 128), prefill_input="tokens")
    except ValueError as e:
        raise Refused(f"Check the Sage-NCP sizes because {e}.") from None
    if extra := c.keys() - used - fixed.keys() - FIXED.keys():
        raise Refused(f"Sage-NCP does not use the setting {min(extra)}.")
    return result


def options(a):
    from .forms import version, wanted
    if a.runtime and version(wanted(a.runtime)) < version("0.21.0"):
        raise Refused("Sage-NCP needs LiteRT-LM 0.21.0 or later.")
    if a.form or a.layers_from or a.long_outputs or getattr(a, "kv_cache", None) or a.media or getattr(a, "pictures", False):
        raise Refused("Use the original Sage-NCP text layers with floating point caches and the default graph.")
    if a.rounding != "plain" or a.scales != "32" or a.output_scales or a.spread:
        raise Refused("Use plain rounding with the default scales for Sage-NCP.")


def plan(own, a, names):
    from .decoder import write_graph
    from .given import opened

    options(a)
    if names or opened(own.config.cache) != own.config.cache:
        raise Refused("Use a fixed context and the default Sage-NCP graph.")
    own.oldest_runtime = "0.21.0"
    own.form = {part: {"decoder": KIND} for part in ("decode", "prompt")}
    own.reasons = ["The predictor reads each completed group of four tokens."]
    own.graph = write_graph(own.config, lengths=own.lengths)
    if a.bits == 4 and not a.no_test and not a.no_sums:
        own.notes.append("The short sums check does not support Sage-NCP.")
        a.no_sums = True

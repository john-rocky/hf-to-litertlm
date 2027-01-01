"""Inkling 2 Mini. The layers own weights, the visits own state."""
from dataclasses import dataclass

from .errors import Refused
from .record import ExpertConfig, Mixture

KIND = "inkling2_loop_text"
NOTE = "This file holds text only. Pictures, sound and the author's separate prediction model are left out."
META = set("architectures model_type dtype torch_dtype transformers_version bos_token_id eos_token_id pad_token_id".split())
SIZES = dict(layers="num_hidden_layers", hidden="hidden_size", heads="num_attention_heads", kv_heads="num_key_value_heads",
             head_dim="head_dim", ffn="intermediate_size", vocab="vocab_size", output="unpadded_vocab_size",
             window="sliding_window_size", relative="d_rel", extent="rel_extent", floor="log_scaling_n_floor",
             block="n_layers_per_attn_res_block")
FLOATS = dict(norm_eps="rms_norm_eps", alpha="log_scaling_alpha", clip="qk_l2_clip_threshold", rel_clip="rel_l2_clip_threshold",
              gate_cap="mlp_gate_softcap", up_cap="mlp_up_softcap", cap="final_logit_softcapping")
FIXED = dict(q_bias=False, o_bias=False, use_value_norm_no_gamma=True, attn_res_normalize_values=True,
             n_shared_experts=0, use_gate_bias=True, sconv_kernel_size=4)
OPTIONAL = dict(tie_word_embeddings=False, hidden_act="silu", scoring_func="sigmoid", attention_dropout=0.)
LOOP = dict(first="core_start", end="core_end", passes="num_passes", rank="gate_rank")


@dataclass(frozen=True)
class Inkling(ExpertConfig):
    inkling = True
    first: int = 0
    end: int = 0
    passes: int = 0
    rank: int = 0
    block: int = 0
    output: int = 0
    relative: int = 0
    extent: int = 0
    floor: int = 0
    alpha: float = 0.
    clip: float = 0.
    rel_clip: float = 0.
    gate_cap: float = 0.
    up_cap: float = 0.
    cap: float = 0.
    conv_length = 4

    @property
    def order(self):
        return (*range(self.first), *(tuple(range(self.first, self.end)) * self.passes), *range(self.end, self.layers))

    @property
    def draft_start(self):
        return len(self.order)


def known(c, keys, where):
    if not isinstance(c, dict):
        raise Refused(f"Give an object for {where}.")
    if extra := c.keys() - set(keys):
        raise Refused(f"This tool does not know {min(extra)} in {where}.")


def fixed(c, values):
    for k, v in values.items():
        if type(c.get(k)) is not type(v) or c[k] != v:
            raise Refused(f"Inkling needs {k} set to {v}.")


def unpack(outer, whole):
    known(outer, META | set(whole.keys.split()) | {"text_config"}, "config.json")
    fixed(outer, dict(architectures=[whole.name]))
    if (q := outer.get("quantization_config")) is not None and q != dict(quant_method="modelopt", quant_algo="NVFP4"):
        raise Refused("Use Inkling's original ModelOpt NVFP4 quantization_config or floating point weights.")
    inner = outer.get("text_config")
    if not isinstance(inner, dict) or inner.get("model_type") != KIND:
        raise Refused(f"Give {KIND} in text_config.")
    return inner, whole


def sizes(c, names):
    for key in names:
        if type(c.get(key)) is not int or c[key] < 1:
            raise Refused(f"Give a positive integer for {key} in config.json.")


def settings(c, context):
    from .hf_config import choose_context

    extra = "loop_config local_layer_ids n_routed_experts num_experts_per_tok model_max_length route_scale"
    same = ("num_attention_heads", "num_key_value_heads", "head_dim")
    known(c, META | set(extra.split()) | set(SIZES.values()) | set(FLOATS.values()) | set(FIXED) | set(OPTIONAL)
          | {"swa_" + k for k in same}, "text_config")
    fixed(c, FIXED)
    fixed(OPTIONAL | c, OPTIONAL)
    if "architectures" in c:
        fixed(c, dict(architectures=["Inkling2LoopForCausalLM"]))
    sizes(c, (*SIZES.values(), "n_routed_experts", "num_experts_per_tok", "model_max_length"))
    fixed(c, {"swa_" + k: c[k] for k in same})
    for key in (*FLOATS.values(), "route_scale"):
        if type(c.get(key)) not in (int, float) or not 1.1755e-38 <= c[key] <= 3.4028234e38:
            raise Refused(f"Give a positive finite FLOAT32 number for {key}.")
    loop = c.get("loop_config")
    known(loop, {*LOOP.values(), "is_varloop"}, "loop_config")
    fixed(loop, dict(is_varloop=False))
    sizes(loop, LOOP.values())
    fields = {k: c[v] for k, v in (SIZES | FLOATS).items()} | {k: loop[v] for k, v in LOOP.items()}
    n, b, first, end = (fields[k] for k in ("layers", "block", "first", "end"))
    if not first < end <= n or first % b or end % b or fields["passes"] < 2:
        raise Refused("Give at least two passes and a nonempty core of complete blocks after the first block in loop_config.")
    local = c.get("local_layer_ids")
    if (not isinstance(local, list) or not local or any(type(i) is not int or not 0 <= i < n for i in local)
            or len(set(local)) != len(local)):
        raise Refused("List the sliding layers once each in local_layer_ids.")
    if fields["output"] > fields["vocab"]:
        raise Refused("unpadded_vocab_size must fit in vocab_size.")
    cache = choose_context(context, [(c["model_max_length"], "Inkling was made for {} positions")])
    try:
        m = Mixture(c["n_routed_experts"], c["num_experts_per_tok"], fields["ffn"], "sigmoid", bias=True, total=c["route_scale"])
        return Inkling(**fields, window_layers=tuple(sorted(local)), mixture=m, expert_layers=tuple(range(n)), cache=cache,
                       theta=1., unrotated=tuple(range(n)), prefill_input="tokens", activation_note="fp32")
    except ValueError as why:
        raise Refused(f"Check the Inkling sizes in config.json. {why}.") from None

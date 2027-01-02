"""Interpret compressed attention directly from the original settings for the checks."""
import math

from . import check_fp8, check_rotation
from .errors import Refused
from .record import ExpertConfig, Latent, Mixture

KINDS = {"deepseek_v2": ("DeepseekV2ForCausalLM", 0, 1.),
         "glm4_moe_lite": ("Glm4MoeLiteForCausalLM", 1, 1.8),
         "deepseek_v3": ("DeepseekV3ForCausalLM", 3, 2.5),
         "mistral4": ("Mistral4ForCausalLM", 0, 1.)}


def tied(outer):
    key = "tie_word_embeddings"
    values = [d[key] for d in (outer, outer.get("text_config") or {}) if d.get(key) is not None]
    if any(type(x) is not bool or x != values[0] for x in values):
        raise Refused("Check tie_word_embeddings in the original and its text_config.")
    return any(values)


def source(raw):
    kind = raw["model_type"]
    if kind == "glm4_moe_lite":
        c = dict(vocab_size=154880, hidden_size=2048, intermediate_size=10240, num_attention_heads=20,
                 num_hidden_layers=47, max_position_embeddings=202752, kv_lora_rank=512, qk_nope_head_dim=192,
                 v_head_dim=256, n_routed_experts=64, num_experts_per_tok=4, moe_intermediate_size=1536, rms_norm_eps=1e-5)
    elif kind == "deepseek_v2":
        c = dict(vocab_size=102400, hidden_size=4096, intermediate_size=11008, num_attention_heads=32,
                 num_hidden_layers=30, max_position_embeddings=2048, kv_lora_rank=512, qk_nope_head_dim=128,
                 v_head_dim=128, n_routed_experts=None, n_shared_experts=None, num_experts_per_tok=None,
                 moe_intermediate_size=1407, rms_norm_eps=1e-6, norm_topk_prob=False)
    elif kind == "deepseek_v3":
        c = dict(vocab_size=129280, hidden_size=7168, intermediate_size=18432, num_attention_heads=128,
                 num_hidden_layers=61, max_position_embeddings=4096, kv_lora_rank=512, qk_nope_head_dim=128,
                 v_head_dim=128, n_routed_experts=256, num_experts_per_tok=8, moe_intermediate_size=2048, rms_norm_eps=1e-6,
                 num_nextn_predict_layers=1)
    else:
        c = dict(vocab_size=131072, hidden_size=4096, intermediate_size=12288, num_attention_heads=32,
                 num_hidden_layers=36, max_position_embeddings=1048576, kv_lora_rank=256, qk_nope_head_dim=64,
                 v_head_dim=128, n_routed_experts=128, num_experts_per_tok=4, moe_intermediate_size=2048, rms_norm_eps=1e-6)
    c.update(num_key_value_heads=c["num_attention_heads"], qk_rope_head_dim=64)
    if "num_local_experts" in raw:
        c["n_routed_experts"] = raw["num_local_experts"]
        if raw.get("n_routed_experts", c["n_routed_experts"]) != c["n_routed_experts"]:
            raise Refused("Check num_local_experts against n_routed_experts in the original.")
    if kind == "glm4_moe_lite" and "head_dim" in raw:
        c["qk_rope_head_dim"] = raw["head_dim"]
    if kind == "deepseek_v3" and "num_mtp_layers" in raw:
        c["num_nextn_predict_layers"] = raw["num_mtp_layers"]
        if raw.get("num_nextn_predict_layers", raw["num_mtp_layers"]) != raw["num_mtp_layers"]:
            raise Refused("Check num_nextn_predict_layers and num_mtp_layers in the original.")
    return c | raw


def dimensions(outer, context, text=None):
    from .check_checkpoint import ALIASES, METADATA, OFF, OPTIONS, decoder

    c = decoder(outer) if text is None else text
    kind = c["model_type"]
    cls, dense, factor = KINDS[kind]
    deep = kind == "deepseek_v3"
    v2, kimi = kind == "deepseek_v2", outer["model_type"] == "kimi_vl"
    groups = [c.get("n_group", 8 if deep else 1), c.get("topk_group", 4 if deep else 1)]
    grouped = groups != [1, 1] or any(type(x) is not int for x in groups)
    rounded = check_fp8.layout(outer) is False
    if rounded or grouped:
        why = []
        if rounded:
            why.append("FP8 or other rounded weights (quantization_config, weight_block_size, fmt or activation_scheme)")
        if grouped:
            why.append("expert groups (n_group or topk_group)")
        raise Refused("The original uses " + " and ".join(why) + ".")
    if c.get("architectures", [cls] if c is not outer else []) != [cls]:
        raise Refused("Check architectures for the original decoder.")
    wrapper = "KimiVLForConditionalGeneration" if kimi else "Mistral3ForConditionalGeneration"
    if c is not outer and outer.get("architectures") != [wrapper]:
        raise Refused("Check the original wrapper architectures.")
    tied(outer)
    wrapped = c is not outer
    c = source(c)
    if kimi:
        allowed = METADATA | {"architectures", "auto_map", "model_type", "text_config", "tie_word_embeddings",
                              "vision_config", "media_placeholder_token_id", "ignore_index", "vocab_size"}
        if extra := outer.keys() - allowed:
            raise Refused(f"Check {min(extra)} in the original Kimi-VL wrapper.")
        code = {"AutoConfig": "configuration_kimi_vl.KimiVLConfig",
                "AutoModel": "modeling_kimi_vl.KimiVLForConditionalGeneration",
                "AutoModelForCausalLM": "modeling_kimi_vl.KimiVLForConditionalGeneration"}
        mapping = outer.get("auto_map", {})
        if not isinstance(mapping, dict) or mapping and {k: v for k, v in mapping.items() if k != "AutoTokenizer"} != code:
            raise Refused("Check auto_map in the original Kimi-VL wrapper.")
    elif wrapped:
        allowed = METADATA | {"architectures", "model_type", "text_config", "quantization_config", "tie_word_embeddings",
                              "image_token_index", "multimodal_projector_bias", "projector_hidden_act", "spatial_merge_size",
                              "vision_config", "vision_feature_layer"}
        mapping = outer.get("auto_map")
        if mapping is not None and (not isinstance(mapping, dict) or mapping.keys() - {"AutoTokenizer"}):
            raise Refused("Check auto_map outside the original text_config.")
        allowed.add("auto_map")
        nested = c.get("rope_scaling") or c.get("rope_parameters") or {}
        for key in outer.keys() - allowed:
            value = outer[key]
            if value is None or value is False or isinstance(value, str):
                continue
            if value != c.get(key) and (not isinstance(nested, dict) or value != nested.get(key)):
                raise Refused(f"Check {key} outside the original text_config.")
    if c.get("auto_map") is not None:
        mapping = c["auto_map"]
        expected = {"AutoConfig": "configuration_deepseek.DeepseekV3Config", "AutoModel": "modeling_deepseek.DeepseekV3Model",
                    "AutoModelForCausalLM": "modeling_deepseek.DeepseekV3ForCausalLM"} if deep else {}
        if v2:
            expected = {"AutoConfig": "configuration_deepseek.DeepseekV2Config", "AutoModel": "modeling_deepseek.DeepseekV2Model",
                        "AutoModelForCausalLM": "modeling_deepseek.DeepseekV2ForCausalLM"}
        if not isinstance(mapping, dict) or {k: v for k, v in mapping.items() if k != "AutoTokenizer"} != expected:
            raise Refused("Check auto_map in the original.")
    known = (METADATA | OPTIONS) - {"num_experts"}
    if deep:
        known.add("num_mtp_layers")
    known |= set("""
        architectures auto_map n_routed_experts n_shared_experts first_k_dense_replace n_group topk_group
        kv_lora_rank q_lora_rank qk_head_dim qk_nope_head_dim qk_rope_head_dim v_head_dim rope_interleave
        num_nextn_predict_layers routed_scaling_factor moe_layer_freq aux_loss_alpha seq_aux ep_size
        scoring_func topk_method quantization_config
    """.split())
    if kimi or v2:
        known |= OFF
        if type(c.get("ep_size", 1)) is not int or c.get("ep_size", 1) != 1:
            raise Refused("Use ep_size equal to one in the original.")
        if c.get("rope_interleave", True) is not True:
            raise Refused("Check rope_interleave in the original.")
    for key in c.keys() - known:
        if key in ALIASES and c[key] == c.get(ALIASES[key]):
            continue
        if kimi or v2 or c[key] is not None and c[key] is not False and not isinstance(c[key], str):
            raise Refused(f"The original uses an unsupported setting for {key}.")
    eps = c["rms_norm_eps"]
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise Refused("Check rms_norm_eps in the original.")
    scoring = "softmax" if v2 or kind == "mistral4" else "sigmoid"
    for key in OFF | {"sliding_window", "use_sliding_window"}:
        if c.get(key):
            raise Refused(f"Disable {key} in the original.")
    frequency = c.get("moe_layer_freq", 1)
    method = c.get("topk_method", "greedy" if v2 else "noaux_tc")
    if type(frequency) is not int or frequency < 1 or not (kimi or v2) and frequency != 1:
        raise Refused("Check moe_layer_freq in the original.")
    methods = ("noaux_tc", "greedy") if kimi else ("greedy", "group_limited_greedy") if v2 else ("noaux_tc",)
    if method not in methods:
        raise Refused("Check topk_method in the original.")
    norm = c.get("norm_topk_prob", True)
    if type(norm) is not bool or not (kimi or v2 or norm):
        raise Refused("Check norm_topk_prob in the original.")
    for key, required in (("scoring_func", scoring), ("hidden_act", "silu")):
        if c.get(key, required) != required:
            raise Refused(f"Check {key} in the original.")
    n, h, heads = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"]
    rank = {"deepseek_v2": 1536, "deepseek_v3": 1536, "mistral4": 1024, "glm4_moe_lite": 768}[kind]
    interleave = c.get("rope_interleave", True)
    if interleave is None and kind != "glm4_moe_lite":
        interleave = False
    a = Latent(c.get("q_lora_rank", rank), c["kv_lora_rank"], c["qk_nope_head_dim"], c["v_head_dim"], interleave)
    r = c["qk_rope_head_dim"]
    for key in ("num_hidden_layers", "hidden_size", "num_attention_heads", "vocab_size", "intermediate_size",
                "max_position_embeddings", "qk_rope_head_dim", "kv_lora_rank", "qk_nope_head_dim", "v_head_dim",
                "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size", "n_shared_experts", "q_lora_rank"):
        x = c.get(key, 1)
        if x is None and (key == "q_lora_rank" or key == "n_shared_experts" and (v2 or kimi)):
            continue
        if type(x) is not int or x <= 0:
            raise Refused(f"Check {key} in the original.")
    kv = c["num_key_value_heads"]
    if kv is None and kind != "glm4_moe_lite":
        kv = heads
    if type(kv) is not int or kv != heads:
        raise Refused("Check num_key_value_heads against num_attention_heads in the original.")
    head = r + a.plain if kind == "mistral4" else r
    if c.get("head_dim", head) != head or type(c.get("head_dim", head)) is not int:
        raise Refused("Check head_dim against qk_rope_head_dim and qk_nope_head_dim.")
    layers = c.get("layer_types")
    if layers is not None and (not isinstance(layers, list) or len(layers) != n or any(x not in ("full_attention", "attention") for x in layers)):
        raise Refused("Check layer_types for full attention.")
    start = c.get("first_k_dense_replace", dense)
    if type(start) is not int or not 0 <= start <= n:
        raise Refused("Check first_k_dense_replace in the original.")
    if type(a.interleave) is not bool or r % 2 or type(c.get("qk_head_dim", r)) is not int or c.get("qk_head_dim", r+a.plain) != r+a.plain:
        raise Refused("Check rope_interleave, qk_head_dim and qk_rope_head_dim in the original.")
    ahead = c.get("num_nextn_predict_layers")
    if v2 and ahead or ahead is not None and (type(ahead) is not int or ahead < 0):
        raise Refused("Check num_nextn_predict_layers in the original.")
    types = c.get("mlp_layer_types")
    sparse = tuple(i for i in range(start, n) if not i % frequency)
    if types is not None:
        if not isinstance(types, list) or len(types) != n or any(t not in ("dense", "sparse") for t in types):
            raise Refused("Check mlp_layer_types in the original.")
        chosen = tuple(i for i, t in enumerate(types) if t == "sparse")
        if chosen != sparse and ("first_k_dense_replace" in c or kind != "glm4_moe_lite"):
            raise Refused("The original mlp_layer_types and first_k_dense_replace disagree.")
    if kind == "glm4_moe_lite":
        sparse = chosen if types is not None else tuple(range(1, n))
    mistral = kind == "mistral4"
    total = c.get("routed_scaling_factor", factor)
    if not sparse:
        raise Refused("Check mlp_layer_types and first_k_dense_replace for at least one expert layer.")
    normalize = norm and c["num_experts_per_tok"] > 1
    if v2 and normalize:
        total = 1.
    check_rotation.number("routed_scaling_factor", total)
    if total > 3.4028234663852886e38:
        raise Refused("Check routed_scaling_factor in the original.")
    if mistral and total != 1:
        raise Refused("The original needs routed_scaling_factor equal to one.")
    rule = {} if mistral else dict(shares="sigmoid", direct=True, bias=True, total=total)
    if v2:
        rule = {} if normalize else dict(shares="all", share_scale=total)
    if kimi:
        rule = dict(shares="sigmoid", bias=method == "noaux_tc", total=total if normalize else 0.,
                    share_scale=1. if normalize else total)
    try:
        mix = Mixture(c["n_routed_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"], **rule)
    except ValueError as why:
        raise Refused(f"Check n_routed_experts and num_experts_per_tok ({why}).") from None
    width = (c.get("n_shared_experts", 1) or 0) * mix.width
    rp = check_rotation.parameters(c)
    if mistral and (rp.get("rope_type") != "yarn" or "llama_4_scaling_beta" not in rp):
        raise Refused("Check rope_type and llama_4_scaling_beta in the original.")
    fraction = rp.get("partial_rotary_factor", c.get("partial_rotary_factor", r / head))
    check_rotation.number("partial_rotary_factor", fraction)
    if fraction > 1 or int(fraction * head) != r:
        raise Refused("The original partial_rotary_factor disagrees with qk_rope_head_dim.")
    if context == r + a.rank:
        raise Refused(f"{context} is also a size of this model, and the test of the file could not tell the two apart. Take --context {context + 4}.")
    if kimi and rp.get("rope_type", "default") != "default":
        raise Refused("Use the original Kimi-VL rotation without scaling.")
    if v2 and rp.get("rope_type") == "yarn":
        rp.setdefault("original_max_position_embeddings", 4096)
        if extra := rp.keys() & {"attention_factor", "llama_4_scaling_beta", "truncate"}:
            raise Refused(f"Check {min(extra)} in the original YaRN settings.")
        for key in ("factor", "beta_fast", "beta_slow"):
            check_rotation.rotary_number(key, rp.get(key, 1))
    rot = check_rotation.rotation(c, rp, r, context)
    scale = (r + a.plain) ** -.5
    if rp.get("mscale_all_dim"):
        if rp.get("factor") is None:
            raise Refused("Give a YaRN factor for mscale_all_dim.")
        gain = 1. + .1 * rp["mscale_all_dim"] * math.log(max(1., rp["factor"]))
        scale *= gain ** 2
    check_rotation.rotary_number("mscale_all_dim and factor", scale)
    return ExpertConfig(n, h, heads, 1, r + a.rank, c["intermediate_size"], c["vocab_size"], context,
                        rot.base, c["rms_norm_eps"], q_scale=scale,
                        frequencies=rot.frequencies, rope_gain=rot.gain, turned=r, latent=a,
                        mixture=mix, expert_layers=sparse, shared_layers=sparse if width else (), shared_width=width, activation_note="fp32")


def expected(c, prefix):
    a, n, h = c.latent, c.heads, c.hidden
    prefix += "self_attn."
    rows = n * (a.plain + c.turned)
    shapes = {"kv_a_proj_with_mqa": ("kv", (c.head_dim, h)), "kv_a_layernorm": ("kn", (a.rank,)),
              "kv_b_proj": ("kb", (n * (a.value + a.plain), a.rank)), "o_proj": ("o", (h, n * a.value))}
    if a.query:
        shapes.update(q_a_proj=("qa", (a.query, h)), q_a_layernorm=("qn", (a.query,)),
                      q_b_proj=("q", (rows, a.query)))
    else:
        shapes["q_proj"] = ("q", (rows, h))
    for name, (key, shape) in shapes.items():
        yield prefix + name + ".weight", key, key, shape


def prediction_layers(text):
    c = source(text)
    n = c["num_hidden_layers"]
    count = c.get("num_nextn_predict_layers")
    if count is None:
        count = 0
    if type(n) is not int or type(count) is not int or count < 0:
        raise Refused("Check num_hidden_layers and num_nextn_predict_layers.")
    return range(n, n + count)


def entries(outer, raw):
    """Keep original prefixes through scale pairing, then remove the wrapper."""
    if "text_config" not in outer:
        return raw
    found = {}
    for name, entry in raw.items():
        key = name.removeprefix("language_model.")
        if key in found:
            raise Refused(f"The original has two tensors for {key}.")
        found[key] = entry
    return found


class Fold:
    """Evaluate the expanded maps on blocks of coordinates, with the contractions transposed."""
    def __init__(self, c, role, source, expansion):
        self.c, self.role, self.source, self.expansion = c, role, source, expansion
        a = c.latent
        self.shape = {"q": (c.heads * c.head_dim, a.query or c.hidden),
                      "kv": (c.head_dim, c.hidden), "o": (c.hidden, c.heads * a.rank)}[role]
        self.data = self  # Only shape and length are needed by the row comparison.

    def __len__(self):
        return self.shape[0]

    def rows(self, start, count):
        return self.floats(start, start + count)

    def floats(self, start, stop):
        import numpy as np
        c, a = self.c, self.c.latent
        d, p, v, r = c.head_dim, a.plain, a.value, c.turned

        def read(source, lo, hi):
            data = source.floats(lo, hi) if hasattr(source, "floats") else source.rows(lo, hi - lo)
            return data.astype(np.float64)

        def ordered(turn):
            return np.vstack((turn[::2], turn[1::2])) if a.interleave else turn

        if self.role == "kv":
            matrix = read(self.source, 0, d)
            return np.vstack((matrix[:a.rank], ordered(matrix[a.rank:])))[start:stop].astype("f4")
        if self.role == "o":
            weights = read(self.source, start, stop).reshape(stop - start, c.heads, v)
            result = np.empty((stop - start, c.heads * a.rank), "f4", order="F")
            for i in range(c.heads):
                end = (i + 1) * (p + v)
                values = read(self.expansion, end - v, end)
                result[:, i*a.rank:(i+1)*a.rank] = (values.T @ weights[:, i].T).T
            return result
        rows = []
        for i in range(start // d, (stop - 1) // d + 1):
            q = read(self.source, i * (p + r), (i + 1) * (p + r))
            k = read(self.expansion, i * (p + v), i * (p + v) + p)
            block = np.vstack(((q[:p].T @ k).T, ordered(q[p:])))
            rows.append(block[max(0, start - i*d):stop - i*d])
        return np.vstack(rows).astype("f4")


def fold(c, found, banks=None):
    for i in range(c.layers):
        def key(role):
            return (i, role) if banks is not None else f"{i}.{role}"

        expansion = found.pop(key("kb"))
        for role in ("q", "kv", "o"):
            found[key(role)] = Fold(c, role, found[key(role)], expansion)
        if banks is not None and i in banks and c.mixture.bias:
            banks[i].bias = found[key("expert bias")].floats(0, c.mixture.experts).ravel()

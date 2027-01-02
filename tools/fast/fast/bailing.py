"""Ling 3 Tiny. Both checkpoint layouts describe the same decoder."""
from dataclasses import dataclass
from types import SimpleNamespace

from .errors import Refused
from .mixtures import sparse_layers
from .record import ExpertLinearConfig, Latent, Mixture

KIND = "bailing_hybrid"
AUTHOR = "BailingMoeV3ForCausalLM"


@dataclass(frozen=True)
class Groups(Mixture):
    groups: int = 1
    selected: int = 1

    def __post_init__(self):
        super().__post_init__()
        if (not 1 <= self.selected <= self.groups or self.experts % self.groups or self.experts // self.groups < 2
                or self.chosen > self.selected * (self.experts // self.groups)):
            raise ValueError("give each group at least two experts and keep enough groups for the requested choices")


@dataclass(frozen=True)
class Bailing(ExpertLinearConfig):
    query_rank: int = 0
    kv_rank: int = 0
    plain_width: int = 0  # of an original key, without the numbers that turn
    value_width: int = 0
    lower_bound: float = -5.

    @property
    def compressed(self):
        """What latent.py and latent_weights.py ask of a model, for the layers with attention. Their cache holds one row for all heads."""
        ranks = Latent(self.query_rank, self.kv_rank, self.plain_width, self.value_width, True)
        return SimpleNamespace(latent=ranks, heads=self.heads, hidden=self.hidden, turned=self.turned, head_dim=self.head_dim)

    @property
    def key_width(self):
        return self.linear_value


def description(Type):
    return Type(
        "BailingHybridForCausalLM",
        "embedding_dropout output_dropout output_router_logits mtp_loss_scaling_factor seq_aux "
        "layer_group_size first_k_dense_replace mlp_layer_types linear_head_dim linear_num_heads "
        "q_lora_rank kv_lora_rank qk_head_dim qk_nope_head_dim qk_rope_head_dim rotary_dim v_head_dim partial_rotary_factor "
        "num_experts num_experts_per_tok n_group topk_group moe_intermediate_size moe_shared_expert_intermediate_size "
        "routed_scaling_factor kda_lower_bound expert_swiglu_limit_list share_expert_swiglu_limit_list",
        only=dict(sliding_window=(None,), use_sliding_window=(False,), num_nextn_predict_layers=(0,),
                  kda_safe_gate=(True,), linear_conv_kernel_dim=(4,), short_conv_kernel_size=(4,),
                  norm_topk_prob=(True,), num_shared_experts=(1,), use_qkv_bias=(False,), use_bias=(False,),
                  group_norm_size=(1,), gated_attention_proj_granularity_type=("head_wise",), use_qk_norm=(True,),
                  rope_interleave=(True,), no_kda_lora=(True,), use_kda_lora=(False,), linear_silu=(True,),
                  num_kv_heads_for_linear_attn=(0,), scoring_func=("sigmoid",), score_function=("sigmoid",),
                  use_mla_nope=(False,), scale_router_input=(False,), up_proj_norm=(False,),
                  use_nGPT=(False,), value_norm=(False,), mtp_use_kda=(False,),
                  router_dtype=("fp32",), moe_router_enable_expert_bias=(True,), topk_method=("noaux_tc",)),
        config=dict(head_gates=True, activation_note="fp32"),
        tensors=dict(expert_router="mlp.gate.weight", expert_bias="mlp.gate.e_score_correction_bias",
                     qa="self_attn.q_a_proj.weight", qb="self_attn.q_b_proj.weight", qn="self_attn.q_a_layernorm.weight",
                     kva="self_attn.kv_a_proj_with_mqa.weight", kvb="self_attn.kv_b_proj.weight",
                     kn="self_attn.kv_a_layernorm.weight", head_gate="self_attn.g_proj.weight"),
        mixed="linear_attention",
        other=dict(filter="self_attn.conv1d.weight", output_gate="self_attn.g_proj.weight", b="self_attn.b_proj.weight",
                   forget="self_attn.forget_gate.f_proj.weight", a_bias="self_attn.forget_gate.dt_bias",
                   rate="self_attn.forget_gate.A_log", out_norm="self_attn.o_norm.weight"),
        ways=("default",), base=6_000_000.,
    )


def settings(raw):
    """Resolve aliases used by Transformers when saving a model."""
    c = dict(raw)
    for old, key in (("model_max_length", "max_position_embeddings"), ("moe_renormalize", "norm_topk_prob"),
                     ("num_expert_group", "n_group"), ("num_experts_per_token", "num_experts_per_tok"),
                     ("num_local_experts", "num_experts"), ("n_shared_experts", "num_shared_experts"),
                     ("num_mtp_layers", "num_nextn_predict_layers"),
                     ("swiglu_limits", "expert_swiglu_limit_list"), ("swiglu_limits_shared", "share_expert_swiglu_limit_list")):
        if old in c:
            if key in c and c[key] != c[old]:
                raise Refused(f"Give matching values for {old} and {key}.")
            c[key] = c.pop(old)
    for key in ("num_hidden_layers", "num_attention_heads", "hidden_size", "intermediate_size", "vocab_size",
                "max_position_embeddings", "head_dim", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                "qk_rope_head_dim", "v_head_dim", "layer_group_size", "n_group", "topk_group",
                "num_experts", "num_experts_per_tok", "moe_intermediate_size"):
        if type(c.get(key)) is not int or c[key] <= 0:
            raise Refused(f"Give a positive integer for {key} in config.json.")
    h, r, n = c["num_attention_heads"], c["qk_rope_head_dim"], c["num_hidden_layers"]
    d = c.get("linear_head_dim", c["head_dim"])
    if type(d) is not int or d <= 0 or c["head_dim"] not in (d, r):
        raise Refused("Check head_dim and linear_head_dim in config.json.")
    for key in ("rope_scaling", "rope_parameters"):
        rope = c.get(key)
        if rope is not None and not isinstance(rope, dict):
            raise Refused(f"Give a dictionary for {key}.")
        theta = (rope or {}).get("rope_theta", c.get("rope_theta", 6_000_000.))
        if type(theta) not in (float, int) or not 0 < theta <= 3.4e38:
            raise Refused("Give a positive finite rope_theta.")
    if c.get("architectures") == [AUTHOR]:
        if (n % c["layer_group_size"] or c["num_experts_per_tok"] < 2 or c["head_dim"] != d
                or c.get("no_kda_lora") is not True or c.get("rope_interleave") is not True):
            raise Refused("Use the Ling Tiny layout with complete groups, interleaved rotation and at least two chosen experts.")
    for key, expected in dict(num_key_value_heads=h, linear_num_heads=h, rotary_dim=r, qk_head_dim=c["qk_nope_head_dim"] + r,
                              moe_shared_expert_intermediate_size=c["moe_intermediate_size"]).items():
        if c.get(key, expected) != expected:
            raise Refused(f"Use {expected} for {key}.")
    c.setdefault("num_key_value_heads", h)
    c["linear_head_dim"] = d
    if c["v_head_dim"] > c["qk_nope_head_dim"] + r or c["v_head_dim"] % 4 or r % 8 or c["qk_nope_head_dim"] % 8:
        raise Refused("Use rotary and unturned widths divisible by eight. Values must fit into keys in groups of four.")
    for key in ("expert_swiglu_limit_list", "share_expert_swiglu_limit_list"):
        if c.get(key) is not None and c[key] != [0] * n:
            raise Refused(f"Use unclipped experts. Check {key}.")
    layers = ["linear_attention" if (i + 1) % c["layer_group_size"] else "full_attention" for i in range(n)]
    if c.get("layer_types") is not None and c["layer_types"] != layers:
        raise Refused("Give matching layer_types and layer_group_size.")
    c["layer_types"] = layers
    c.setdefault("first_k_dense_replace", 2)
    c.setdefault("routed_scaling_factor", 2.5)
    c.setdefault("kda_lower_bound", -5.)
    for key in ("routed_scaling_factor", "rms_norm_eps", "kda_lower_bound"):
        v = c.get(key)
        if type(v) not in (int, float) or not 0 < (-v if key == "kda_lower_bound" else v) <= 3.4e38:
            raise Refused(f"Check {key} in config.json.")
    if c["rms_norm_eps"] != 1e-6:
        raise Refused("Use rms_norm_eps of 0.000001 for Ling Tiny.")
    return c


def fields(c):
    sparse = sparse_layers(c)
    mixture = Groups(c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"], "sigmoid",
                     bias=True, total=c["routed_scaling_factor"], groups=c["n_group"], selected=c["topk_group"])
    return Bailing, dict(conv_layers=tuple(i for i, k in enumerate(c["layer_types"]) if k == "linear_attention"),
                         linear_heads=c["num_attention_heads"], linear_keys=c["num_attention_heads"], linear_value=c["linear_head_dim"],
                         expert_layers=sparse, shared_layers=sparse, shared_width=mixture.width, mixture=mixture,
                         query_rank=c["q_lora_rank"], kv_rank=c["kv_lora_rank"], plain_width=c["qk_nope_head_dim"],
                         value_width=c["v_head_dim"], lower_bound=c["kda_lower_bound"])


def sizes(c):
    """The heads of the cache, the numbers of a row of it, and the factor in front of the scores, which comes from the width of the original keys."""
    turned = c["qk_rope_head_dim"]
    return 1, c["kv_lora_rank"] + turned, (c["qk_nope_head_dim"] + turned) ** -.5


def attention_shapes(c):
    """Of the original, for a layer of each kind."""
    h, n, r = c.heads, c.hidden, c.turned
    w = h * c.linear_value
    linear = dict.fromkeys(("q", "k", "v", "output_gate", "forget"), (w, n))
    linear.update(filter=(3*w, 4), b=(h, n), a_bias=(w,), rate=(h,), out_norm=(c.linear_value,), o=(n, w))
    latent = dict(qa=(c.query_rank, n), qn=(c.query_rank,), qb=(h * (c.plain_width + r), c.query_rank),
                  kva=(c.kv_rank + r, n), kn=(c.kv_rank,), kvb=(h * (c.plain_width + c.value_width), c.kv_rank),
                  head_gate=(h, n), o=(n, h * c.value_width))
    return linear, latent


def stored_shapes(c, shapes):
    """The same for the file, where the expansion of keys and values has gone into the matrices on both sides of the cache."""
    found = {name: shape for name, shape in shapes.items() if not name.endswith(".kvb")}
    for i in set(range(c.layers)) - set(c.conv_layers):
        found[f"{i}.qb"], found[f"{i}.o"] = (c.heads * c.head_dim, c.query_rank), (c.hidden, c.heads * c.kv_rank)
    return found


def fold(c, weights):
    from .latent_weights import Projection

    for i in set(range(c.layers)) - set(c.conv_layers):
        expansion = weights.pop(f"{i}.kvb")
        for name, role in (("qb", "q"), ("kva", "kv"), ("o", "o")):
            weights[f"{i}.{name}"] = Projection(c.compressed, role, weights[f"{i}.{name}"], expansion)


def canonical(name):
    """The public checkpoint uses three filter tensors and individual experts."""
    name = name.replace("model.word_embeddings.", "model.embed_tokens.").replace(".attention.", ".self_attn.")
    name = name.replace(".self_attn.dense.", ".self_attn.o_proj.").replace(".gate.expert_bias", ".gate.e_score_correction_bias")
    for role in ("A_log", "dt_bias", "f_proj.weight"):
        if name.endswith(".self_attn." + role):
            return name[:-len(role)] + "forget_gate." + role
    return name


def filters(checkpoint, i, widths, attention="self_attn"):
    """The three filters of q, k and v, which have so many channels, as one."""
    from .read_hf import Vector
    import numpy as np

    class Joined(Vector):
        def codes(self, start, count):
            rows = [np.frombuffer(Vector(w).codes(0, 1), "<f4").reshape(4, -1) for w in self.parts]
            return np.concatenate(rows, axis=1).reshape(self.shape)[start:start + count].tobytes()

    parts = [checkpoint.weight(f"model.layers.{i}.{attention}.{k}_conv1d.weight", 0, (n, 1, 4), 0, (n, 4)) for k, n in zip("qkv", widths, strict=True)]
    joined = Joined(parts[0])
    joined.parts, joined.shape = parts, (1, 4 * sum(widths))
    return joined


PLAIN = "kimi.rows"
USUAL = ("kimi.block", "kimi_scan.tiles", "kimi_step.pair", "kimi_groups.compact", "kimi_norm.joined", "kimi_cache.split", "kimi_router.reuse", "kimi_unit.rms")


def usual(c):
    """The forms of a new file, which were timed together on a GPU, without those that the widths of this model do not allow. PLAIN leaves all of them out."""
    allowed = {"kimi_cache.split": c.kv_rank % 4 == 0, "kimi_unit.rms": c.linear_value & (c.linear_value - 1) == 0}
    return [name for name in USUAL if allowed.get(name, True)]


def forms_for(form, reasons, sizes=None):
    """The Qwen block and joint rotation in forms.json cannot express this model."""
    for parts in form.values():
        if "activations" in parts:
            raise Refused("Keep 32-bit activations for the Ling router and state.")
        parts.pop("linear_attention", None)
        parts.pop("prompt", None)
        if parts.get("kimi") == "rows":
            del parts["kimi"]
        if parts.get("rotation") == "fused":
            parts["rotation"] = "operator"
        # No kernel changes the matrix states in place, and one file keeps all its states in the same way.
        parts.update(cache="written", attention="written", mask="float")
    reasons[:] = [r for r in reasons if not r.startswith(("linear_attention.", "rotation.fused", "prompt.lengths", "cache.", "attention.", "mask."))]
    reasons.append("Ling uses a separate rotary key and a decay for each key channel.")
    if sizes:
        reasons.append(f"Ling prompt lengths in tokens are {', '.join(map(str, sizes))}.")


def lengths(form, cache):
    if form["prompt"].get("kimi_scan") == "tiles":
        return [t for t in (1024, 256, 64, 16, 4) if t <= cache]
    if form["prompt"].get("kimi_prompt") == "long":
        return [t for t in (256, 64, 16) if t <= cache]
    return [16]


def fitting(form, c):
    """Those of them that a context of this size leaves. The shortest one stays."""
    from .given import opened
    from .prompt_lengths import fits

    sizes = lengths(form, opened(c.cache))
    return [t for t in sizes if fits(t, c)] or sizes[-1:]


def cache_piece(c, kind, row):
    """Partition a full reference row, with the slot axis before the channels."""
    return row[..., c.kv_rank:] if kind == "k" else row[..., :c.kv_rank]


def split_cache(c, signature):
    """Accept only two complete layouts. The slot axis can be shortened for proof."""
    if not c.query_rank:
        return False
    widths = {kind: {tensor.shape[axis] for side in (signature.inputs, signature.outputs)
                     for name, tensor in side.items() if name.startswith(f"kv_cache_{kind}_")}
              for kind, axis in (("k", -1), ("v", -2))}
    if widths == {"k": {c.turned}, "v": {c.kv_rank}}:
        return True
    if any(w - {c.head_dim} for w in widths.values()):
        raise Refused("Use complete rotary and latent caches throughout the signature.")
    return False

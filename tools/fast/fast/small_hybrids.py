"""Schedules and checkpoint layouts for the three small recurrent decoders.

Matrix names use physical layer numbers. Only ports and depth queries count visits.
"""
from dataclasses import dataclass
import math

import numpy as np

from .errors import Refused
from .record import Config, Matrix


def types(Type):
    shared = "attention_every gdn_heads gdn_head_dim gdn_norm_eps"
    tiny = ("d_ff d_model num_physical_layers full_attn_interval gdn_num_heads gdn_head_dim gdn_chunk_size "
            "gqa_head_dim gqa_num_heads gqa_num_kv_heads partial_rotary_factor max_seq_len shared_layer_indices "
            "loss_chunk_size gdn_beta_init_bias v_res_init_logit use_fused_kernels attn_dropout")
    base = dict(tied=True, loader=config, config=dict(qk_norm="before", prefill_input="tokens", activation_note="fp32"))
    return {
        "tinynx": Type("TinyNXForCausalLM", tiny, tensors=dict(embed="embed_tokens.weight", norm="final_norm.weight"),
                       must=dict(gdn_conv_kernel=4, qk_norm=True, attn_gate_mode="elementwise", use_value_residual=True,
                                 gdn_allow_neg_eigval=True), **base),
        "klm": Type("KLMForCausalLM", shared + " n_bigrams n_trigrams ngram_dim", must=dict(decay_floor=-20.),
                    tensors=dict(embed="model.embed.weight"), **base),
        "kestrel": Type("KestrelForCausalLM", shared + " attnres_group lookup_dim lookup_rows repeat gate_rank erase_rank",
                        must=dict(compose_misses=True, recurrent_rule="kda_plus", static_query_gain=True, write_rank=0),
                        tensors=dict(embed="model.embed.weight"), **base),
    }


@dataclass(frozen=True)
class Hybrid(Config):
    hybrid: str = ""
    visits: tuple = ()
    conv_layers: tuple = ()
    linear_heads: int = 0
    linear_value: int = 0
    output_eps: float = 0.
    gate_rank: int = 0
    erase: tuple = ()
    group: int = 0
    lexical: tuple = ()
    lookup_width: int = 0
    eos: int = 0
    channel_gates = True
    conv_length = 4

    @property
    def channels(self):
        return 3 * self.linear_heads * self.linear_value

    def states(self, layer):
        return f"kv_cache_c_{layer}", f"kv_cache_r_{layer}"

    def norms(self, step):
        i = self.visits[step]
        return f"{step}.again_" if self.hybrid == "kestrel" and i in self.visits[:step] else f"{i}."


def config(c, context):
    from .hf_config import DECODERS, SILENT, SIZES, check_class, choose_context, needed

    kind = c["model_type"]
    spec = DECODERS[kind]
    check_class(c, spec.name)
    fields = SILENT | set(SIZES.values()) | set(spec.keys.split()) | set(spec.must)
    extra = set(c) - fields - {"max_position_embeddings", "rope_theta", "tie_word_embeddings", "auto_map"}
    if extra:
        raise Refused(f"Remove the unknown setting {min(extra)} or use a supported checkpoint.")
    if "auto_map" in c:
        name = spec.name.removesuffix("ForCausalLM")
        if c["auto_map"] != {"AutoConfig": f"configuration_{kind}.{name}Config", "AutoModelForCausalLM": f"modeling_{kind}.{spec.name}"}:
            raise Refused(f"Check auto_map. This tool knows only the published {spec.name} class.")
    for key, value in (spec.must | {"tie_word_embeddings": True}).items():
        if c.get(key) != value or isinstance(c[key], bool) != isinstance(value, bool):
            raise Refused(f"This tool needs {key} set to {value} for {kind}.")

    def positive(value, key):
        if type(value) is not int or value < 1:
            raise Refused(f"Give a positive integer for {key}.")
        return value

    def size(key):
        return positive(needed(c, key), key)

    def number(key):
        value = needed(c, key)
        if type(value) not in (int, float) or not 0 < value <= 3.4e38:
            raise Refused(f"Give a finite positive number for {key}.")
        return float(value)

    def indices(key):
        values = needed(c, key)
        if not isinstance(values, list) or any(type(i) is not int or i < 0 for i in values):
            raise Refused(f"Give a list of nonnegative integers for {key}.")
        return values

    tiny = kind == "tinynx"
    sizes = {name: size(key) for name, key in SIZES.items() if name != "norm_eps"}
    layers, hidden, heads = (sizes[key] for key in ("layers", "hidden", "heads"))
    every = size("full_attn_interval" if tiny else "attention_every")
    if not 2 <= every <= layers:
        raise Refused("The layer schedule needs both kinds of attention.")
    plan = list(range(layers))
    eps = number("rms_norm_eps")
    d = size("gdn_head_dim")
    more = {}
    if tiny:
        for a, b in zip(("d_model", "d_ff", "num_physical_layers", "gqa_num_heads", "gqa_num_kv_heads", "max_seq_len"),
                        ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "max_position_embeddings")):
            if size(a) != size(b):
                raise Refused(f"Give {a} and {b} the same value.")
        for key in ("gdn_chunk_size", "loss_chunk_size"):
            if key in c:
                size(key)
        shared = indices("shared_layer_indices")
        if len(set(shared)) != len(shared) or any(i >= layers or i in (0, every - 1) for i in shared):
            raise Refused("Check shared_layer_indices. Keep the first layer of each kind unshared.")
        plan = [i for i in plan for _ in range(1 + (i in shared))]
        width = size("gqa_head_dim")
        share = number("partial_rotary_factor")
        if share > 1 or int(width * share) == 0:
            raise Refused("Check partial_rotary_factor. At least one pair must turn.")
        more.update(turned=int(width * share), output_eps=eps)
    else:
        width = hidden // heads
        if hidden % heads:
            raise Refused("The attention heads must divide hidden_size.")
        if kind == "klm":
            rows = size("n_bigrams"), size("n_trigrams")
            more.update(group=1, gate_rank=d, lookup_width=size("ngram_dim"))
        else:
            rows = indices("lookup_rows")
            span = indices("repeat")
            if span:
                if len(span) != 2 or not span[0] < span[1] <= layers:
                    raise Refused("Give repeat as a start and an exclusive end within the layers.")
                a, b = span
                plan[b:b] = plan[a:b]
            ranks = [size("erase_rank")] * 2 if type(c.get("erase_rank")) is int else indices("erase_rank")
            if len(ranks) != 2 or min(ranks) < 1:
                raise Refused("Give two positive erase ranks.")
            count = layers - layers // every
            more.update(group=size("attnres_group"), gate_rank=size("gate_rank"), lookup_width=size("lookup_dim"),
                        erase=tuple(ranks[2 * (i - i // every) >= count] for i in range(layers)))
        if len(rows) != 2 or min(rows) < 1 or max(rows) > 524288 or sizes["vocab"] > 46340:
            raise Refused("Give two nonempty lookup tables of at most 524288 rows and a vocabulary of at most 46340 tokens.")
        eos = needed(c, "eos_token_id")
        if type(eos) is not int or not 0 <= eos < sizes["vocab"]:
            raise Refused("Give one eos_token_id in the vocabulary.")
        more.update(lexical=tuple(rows), eos=eos, output_eps=number("gdn_norm_eps"), prefill_causal=False, decode_causal=False)
    sizes["layers"] = len(plan)
    cache = choose_context(context, [(size("max_position_embeddings"), "The model was made for {} positions")])
    try:
        return Hybrid(**sizes, **spec.config, **more, hybrid=kind, norm_eps=eps, theta=number("rope_theta"), cache=cache,
                      visits=tuple(plan), conv_layers=tuple(j for j, i in enumerate(plan) if (i + 1) % every),
                      head_dim=width, linear_heads=size("gdn_num_heads" if tiny else "gdn_heads"), linear_value=d)
    except ValueError as why:
        raise Refused(f"Check the settings of {kind}. {why}") from None


def layout(c):
    """Graph name -> (checkpoint name, full shape, first row, rows). A zero row count takes the whole tensor."""
    from .hf_config import DECODERS, ENDS

    tiny = c.hybrid == "tinynx"
    n, h, d = c.hidden, c.linear_heads, c.linear_value
    inner, q, k = h * d, c.heads * c.head_dim, c.kv_heads * c.head_dim
    spec = DECODERS[c.hybrid]
    ends = ENDS | spec.tensors
    result = {}

    def add(name, source, *shape):
        result[name] = source, shape, 0, 0

    def parts(source, widths):
        first = 0
        for role, rows in widths.items():
            result[p + role] = source, (sum(widths.values()), n), first, rows
            first += rows

    for name in ("head", "embed"):
        add(name, ends["embed"], c.vocab, n)
    add("norm", ends["norm"], n)
    if not tiny:
        for role in ("query", "norm"):
            add("depth_" + role, "model.attn_res_" + role, 2 * c.layers + 1, n)
        m = "model.memory." if c.hybrid == "klm" else "model.lexical."
        w = c.lookup_width
        for order, word in enumerate(("bigram", "trigram"), 2):
            add(word, m + word + ".weight", c.lexical[order - 2] + 1, w)
            out = f"out{order}"
            add(out, m + (word + "_proj" if c.hybrid == "klm" else out) + ".weight", n, w)
        if c.hybrid == "kestrel":
            for j in range(3):
                add(f"factor{j}", m + f"factors.{j}.weight", w, n)
            add("absorb", m + "absorb", w)
            add("miss_scale", m + "scale", 2)
    first, revisit = set(), 0
    for step, i in enumerate(c.visits):
        if i in c.visits[:step]:
            if c.hybrid == "kestrel":
                for j, name in enumerate(("in_norm", "post_norm")):
                    add(c.norms(step) + name, f"model.revisit_norms.{revisit}.{j}.weight", n)
                revisit += 1
            continue
        p = f"{i}."
        layer = ("layers." if tiny else "model.blocks.") + p
        mix = layer + "mixer."
        add(p + "in_norm", layer + "mixer_norm.weight", n)
        add(p + "post_norm", layer + "ffn_norm.weight", n)
        if tiny:
            parts(layer + "ffn.gate_up_proj.weight", dict(gate=c.ffn, up=c.ffn))
        else:
            for role in ("gate", "up"):
                add(p + role, layer + "ffn." + role + ".weight", c.ffn, n)
        add(p + "down", layer + ("ffn.down_proj.weight" if tiny else "ffn.down.weight"), n, c.ffn)
        delta = step in c.conv_layers
        add(p + "o", mix + "o_proj.weight", n, inner if delta else q)
        widths = dict(q=inner, k=inner, v=inner) if delta else dict(q=q, k=k, v=k)
        if tiny:
            parts(mix + "qkvg_proj.weight", widths | (dict(z=inner) if delta else dict(channel_gate=q)))
            if delta in first:
                add(p + "blend", mix + "v_res_gate", h if delta else c.kv_heads)
            first.add(delta)
        else:
            for role, rows in widths.items():
                add(p + role, mix + role + "_proj.weight", rows, n)
            if not delta:
                add(p + "blend", mix + "value_mix", 2)
                add(p + "channel_gate", mix + "gate_proj.weight", q, n)
        if not delta:
            for role in "qk":
                add(p + role + "n", mix + role + "_norm.weight", c.head_dim)
            continue
        add(p + "out_norm", mix + "o_norm.weight", d)
        add(p + "a_log", mix + "A_log", h)
        add(p + "a_bias", mix + "dt_bias", h if tiny else inner)
        if tiny:
            parts(mix + "ab_proj.weight", dict(a=h, b=h))
            add(p + "beta_bias", mix + "beta_bias", h)
            add(p + "filter", mix + "qkv_conv.weight", c.channels, 1, 4)
        else:
            for role in "qkv":
                add(p + role + "_filter", mix + role + "_conv1d.weight", inner, 1, 4)
            for role in "fg":
                add(p + role + "0", mix + role + "_proj.0.weight", c.gate_rank, n)
                add(p + role + "1", mix + role + "_proj.1.weight", inner, c.gate_rank)
            add(p + "g_bias", mix + "g_proj.1.bias", inner)
            add(p + "write", mix + "w_proj.weight", inner, n)
            if c.erase:
                add(p + "erase0", mix + "b_proj.0.weight", c.erase[i], n)
                add(p + "erase1", mix + "b_proj.1.weight", inner, c.erase[i])
                add(p + "gain", mix + "query_gain", h, d)
            else:
                add(p + "erase", mix + "b_proj.weight", inner, n)
    return result


def vector(name, shape):
    return len(shape) != 2 or name.startswith("depth_") or name.endswith(".gain")


def shapes(c):
    return {name: (math.prod(shape),) if vector(name, shape) else (rows or shape[0], shape[1])
            for name, (_, shape, _, rows) in layout(c).items()}


class Array(Matrix):
    """A small constant computed from checkpoint rows."""
    bits, scale_bits = 32, 0

    def __init__(self, x):
        self.data = np.ascontiguousarray(x, "<f4")
        self.shape = self.data.shape if self.data.ndim == 2 else (1, self.data.size)
        if not np.isfinite(self.data).all():
            raise Refused("Check the checkpoint for nonfinite values.")
        if self.data.ndim == 2:
            self.inside, self.tensor_shape = True, self.shape

    def codes(self, start, count):
        return self.data.reshape(self.shape)[start:start + count].tobytes()

    def scales(self, start, count):
        return b""


def read(folder, settings, c, checkpoint):
    from .read_hf import Original, Vector
    from .lexical import indexes

    weights, vectors = {}, {}
    for name, (source, shape, first, rows) in layout(c).items():
        if name == "head":
            continue
        if len(shape) == 3:
            view = (shape[0], 4)
        elif vector(name, shape):
            view = (math.prod(shape),)
        else:
            view = (rows or shape[0], shape[1])
        w = checkpoint.weight(source, first, shape, 0, view)
        if vector(name, shape):
            vectors[name] = Vector(w)
        else:
            weights[name] = w
    weights["head"] = weights["embed"]
    checkpoint.tie(weights["embed"].shape, weights["embed"].name)
    if c.lexical:
        prefix = "model.memory." if c.hybrid == "klm" else "model.lexical."
        for order, word in enumerate(("bigram", "trigram"), 2):
            key = prefix + word + "_keys"
            length = c.lexical[order - 2]
            dtype = "I32" if order == 2 else "I64"
            if key not in checkpoint.tensors or checkpoint.tensors[key][1:3] != (dtype, [length]):
                raise Refused(f"Give {key} as {length} integers of type {dtype}.")
            path, _, _, offset = checkpoint.tensors[key]
            keys = np.fromfile(path, "<i4" if order == 2 else "<i8", length, offset=offset).astype("i8")
            checkpoint.used.add(key)
            vectors.update(indexes(word, keys, c.vocab, order))
    else:
        check_rotation(c, checkpoint, settings["max_seq_len"])
    checkpoint.check_all_used()
    prepared(c, vectors)
    return Original(c.hybrid, c, weights, vectors, [], folder)


def check_rotation(c, checkpoint, length):
    from .graph import frequencies

    inv = frequencies(c.theta, c.turned)
    for name, op in (("inv_freq", None), ("cos_cached", np.cos), ("sin_cached", np.sin)):
        source = "rotary_emb." + name
        w = checkpoint.weight(source, 0, (length, c.turned) if op else (len(inv),), 0,
                              (length, c.turned) if op else (len(inv),))
        for start in range(0, length if op else 1, 256):
            count = min(256, length - start) if op else 1
            got = w.rows(start, count)
            angles = np.arange(start, start + count, dtype="f4")[:, None] * np.tile(inv, 2)
            apart = 2e-6 + 2.4e-7 * angles if op else 0  # frequency and angle are rounded to 32 bits, so the difference grows with the place
            if not np.allclose(got, op(angles) if op else inv, atol=apart, rtol=2e-6):
                raise Refused(f"{source} disagrees with the rotation in config.json.")
            if not op:
                inv = got[0]


def prepared(c, vectors):
    """Fold operations on constants. The GPU requires a runtime input to each operator."""
    def take(name):
        return np.frombuffer(vectors.pop(name).codes(0, 1), "<f4")

    if c.lexical:
        vectors["depth"] = Array((take("depth_query") * take("depth_norm")).reshape(-1, c.hidden))
    for i in sorted(set(c.visits)):
        p = f"{i}."
        if p + "a_log" in vectors:
            with np.errstate(over="ignore"):
                rate = -np.exp(take(p + "a_log"))
            if not np.all(np.isfinite(rate) & (rate < 0)):
                raise Refused(f"Check the decay rates of layer {i}.")
            vectors[p + "rate"] = Array(rate)
            if c.lexical:
                taps = np.concatenate([take(p + role + "_filter").reshape(4, -1) for role in "qkv"], 1)
                for j, tap in enumerate(taps):
                    vectors[p + f"tap{j}"] = Array(tap)
        if p + "blend" in vectors:
            x = take(p + "blend")
            if c.lexical:
                new, first = x[:1], x[1:]
            else:
                first = np.exp(-np.logaddexp(0., -x))
                new = 1 - first
            vectors[p + "current"] = Array(new)
            vectors[p + "first"] = Array(first)


def choose(c, kind, bits, path, runtime, switches):
    from . import forms

    # No fused delta kernel implements these updates. Keep the unrolled graph small.
    absent = ("linear_attention.block", "end.cache", "prompt.lengths")
    form, reasons = forms.choose(c, kind, bits, path, runtime, switches, without=absent)
    # The unrolled update reads the previous state with ordinary operators.
    # It needs separate input and output buffers for every cache.
    for switch in switches:
        if switch.rpartition(":")[2].startswith(("attention.", "cache.", "rotation.fused")):
            raise Refused(f"Omit --form {switch}. A small hybrid needs separate buffers for its recurrent state.")
    for part in form.values():
        if "activations" in part or part.get("products") == "fp16":
            raise Refused("Keep 32-bit activations and products for a small hybrid.")
        part.pop("cache", None)
        part.pop("attention", None)
    reasons = [s for s in reasons if not s.startswith(("cache.", "attention.", "asked for: attention."))]
    reasons.append("Ordinary operators update the recurrent states. Attention uses separate cache buffers too.")
    form["prompt"]["end"] = "logits"
    reasons.append("Each prompt call reads up to 16 tokens. It returns logits so the check can compare a full prompt.")
    return form, reasons

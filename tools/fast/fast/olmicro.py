"""Olmicro: four layers of five have gated linear attention, the others an ordinary attention, and no layer knows the positions of the tokens.

Qwen 3.5 has such linear layers too, and one kernel computes each of them as a whole (gated_delta.py). Here it does not fit: a head has 256 numbers of
v and that kernel takes at most 128, and a correction can count up to twice where that kernel stops at once. So only the recurrence is an operator of
its own, with the same convolution in front of it:

    odml.short_conv_step    q, k and v, mixed with those of the last three tokens
    odml.rms_norm           q / |q| / sqrt(128), and once more k / |k|
    gated_delta_update      state = keep * state;  state += take * k (v - k state);  y = q state
    odml.rms_norm           y / rms(y) * gain, then times the gate

The vector of a token passes a norm before the first layer. That depends on the token alone, so the token table of the file holds the result.
"""
from dataclasses import dataclass

import numpy as np

from . import bailing, convolutions, delta_block, gated_delta, recurrent, short_conv
from .errors import Refused
from .graph import OP, single
from .mamba_step import small_step as softplus
from .operators import activated, rms_norm
from .passes import RUNTIME
from .record import LinearConfig

KIND = "olmicro"
LINEAR, FULL = "linear_attention", "full_attention"
# The author's code has these two as numbers, whatever rms_norm_eps says. Here they are what 32 bits store of them, as in the file.
UNIT_EPS, READ_EPS = single(1e-6), single(1e-5)
NAME = "gated_delta_update"
BLOCK = "linear_attention.block"
# What the author's configuration class takes where config.json is silent. None: it depends on other settings.
DEFAULTS = dict(
    vocab_size=100352, hidden_size=640, intermediate_size=5120, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=8,
    hidden_act="silu", max_position_embeddings=8192, rms_norm_eps=1e-6, tie_word_embeddings=False, attention_bias=False, layer_types=None,
    linear_num_key_heads=None, linear_num_value_heads=None, linear_key_head_dim=None, linear_value_head_dim=None, linear_conv_kernel_dim=4,
    linear_allow_neg_eigval=True, embed_scale=None, embedding_norm_eps=1e-6, use_attention_gate=True, use_head_qk_norm=True, head_dim=128,
)
COUNTS = [key for key in DEFAULTS if key.startswith("num_") or key.endswith(("_size", "max_position_embeddings", "_heads", "head_dim", "kernel_dim"))]
ROTATION = "rope_parameters", "rope_scaling", "rope_theta"  # the author's code never reads them


@dataclass(frozen=True)
class Olmicro(LinearConfig):
    """A linear layer has the matrices q, k, v, z, b and a, and the weights filter, rate, a_bias, out_norm and o."""

    beta_scale: float = 1.0  # two where the model lets a correction overshoot
    linear_mean: bool = True  # the same norms on q and k, as a GPU computes them
    channels_apart = extra_norms = True
    unit_eps, read_eps = UNIT_EPS, READ_EPS

    @property
    def value_widths(self):
        return tuple(16 << i for i in range(7))  # the powers of two that the kernel takes

    def epsilon_of(self, gain):
        """The epsilon of the norm with this gain."""
        role = gain.rpartition(".")[2]
        return {"out_norm": READ_EPS, "unit_q": UNIT_EPS / self.key_width, "unit_k": UNIT_EPS / self.key_width}.get(role, self.norm_eps)


def description(Type):
    return Type(
        "OlmicroForCausalLM",
        "embed_scale embedding_norm_eps use_attention_gate linear_num_key_heads linear_num_value_heads linear_value_head_dim linear_allow_neg_eigval "
        "linear_a_log_max linear_a_log_min linear_dt_init_floor linear_dt_max linear_dt_min",  # the last five are for the first step of the training
        must={"linear_conv_kernel_dim": 4, "linear_key_head_dim": gated_delta.KEY_WIDTH, "use_head_qk_norm": True},
        config={"qk_norm": "before", "gate_groups": ("z", "ba"), "activation_note": "fp32"},
        tensors={"attn_post_norm": "post_attention_layernorm.weight", "post_norm": "ffn_layernorm.weight",
                 "ffn_post_norm": "post_feedforward_layernorm.weight", "channel_gate": "self_attn.attn_gate.weight"},
        mixed=LINEAR,
        other={**{role: f"linear_attn.{name}_proj.weight" for role, name in dict(q="q", k="k", v="v", z="g", b="b", a="a", o="o").items()},
               "filter": "linear_attn.q_conv1d.weight", "a_bias": "linear_attn.dt_bias", "rate": "linear_attn.A_log", "out_norm": "linear_attn.o_norm.weight"},
        others=("mtp.",), ways=("default",), base=10000.0,  # no head turns, and the base only fills its place
    )


def settings(raw):
    """All settings, with the author's own defaults."""
    # The full attention layers use the same causal mask regardless of window settings.
    c = DEFAULTS | {k: v for k, v in raw.items() if k not in (*ROTATION, "sliding_window", "use_sliding_window", "max_window_layers")}
    for key in ROTATION[:2]:
        if not isinstance(raw.get(key) or {}, dict):
            raise Refused(f"Give a dictionary for {key} in config.json, or leave it out.")
    for key, default in dict(linear_num_key_heads="num_attention_heads", linear_num_value_heads="num_attention_heads", linear_key_head_dim="head_dim").items():
        if c[key] is None:
            c[key] = c[default]
    for key in COUNTS:
        if key == "linear_value_head_dim" and c[key] is None:
            c[key] = 2 * c["linear_key_head_dim"]
        if type(c[key]) is not int or c[key] < 1:
            raise Refused(f"Give a positive integer for {key} in config.json.")
    for key in ("linear_allow_neg_eigval", "use_attention_gate", "use_head_qk_norm", "tie_word_embeddings"):
        if type(c[key]) is not bool:
            raise Refused(f"Give true or false for {key} in config.json.")
    if c["embed_scale"] is None:
        c["embed_scale"] = c["hidden_size"] ** 0.5
    for key in ("embed_scale", "embedding_norm_eps", "rms_norm_eps"):
        if type(c[key]) not in (int, float) or not 2**-149 <= c[key] <= 3.4e38:
            raise Refused(f"Give a positive finite number for {key} in config.json.")
    if c["layer_types"] is None:
        kinds = [FULL if i % 5 == 4 else LINEAR for i in range(c["num_hidden_layers"])]
        c["layer_types"] = kinds if FULL in kinds else kinds[:-1] + [FULL]
    kinds = c["layer_types"]
    if not isinstance(kinds, list) or len(kinds) != c["num_hidden_layers"] or not all(isinstance(k, str) for k in kinds):
        raise Refused("Give one entry in layer_types for each of the num_hidden_layers in config.json.")
    if set(kinds) != {LINEAR, FULL}:
        raise Refused(f"Name both {LINEAR} and {FULL} in layer_types of config.json, and no other kind.")
    if c["linear_num_value_heads"] % c["linear_num_key_heads"]:
        raise Refused("Give a linear_num_value_heads in config.json that is a multiple of linear_num_key_heads.")
    return c


def fields(c):
    return Olmicro, dict(
        conv_layers=tuple(i for i, kind in enumerate(c["layer_types"]) if kind == LINEAR),
        linear_heads=c["linear_num_value_heads"], linear_keys=c["linear_num_key_heads"], linear_value=c["linear_value_head_dim"],
        channel_gates=c["use_attention_gate"], beta_scale=2.0 if c["linear_allow_neg_eigval"] else 1.0,
    )


# The checkpoint


def linear_shapes(c):
    """{role: shape} of a layer with linear attention, without what all layers have."""
    keys, values, heads = c.linear_keys * c.key_width, c.linear_heads * c.linear_value, c.linear_heads
    return dict(q=(keys, c.hidden), k=(keys, c.hidden), v=(values, c.hidden), z=(values, c.hidden), b=(heads, c.hidden), a=(heads, c.hidden),
                o=(c.hidden, values), filter=(c.channels, 4), a_bias=(heads,), rate=(heads,), out_norm=(c.linear_value,))


def filters(checkpoint, i, c):
    """The filters of q, k and v as one."""
    keys = c.linear_keys * c.key_width
    return bailing.filters(checkpoint, i, (keys, keys, c.linear_heads * c.linear_value), "linear_attn")


def first_norm(settings, checkpoint, found):
    """Puts the norm behind the token table into its rows."""
    from .read_hf import Vector, Weight

    class Normed(Weight):
        """table * scale / rms(table * scale) * gain, computed in 64 bits."""

        def __init__(self, table, gain):
            self.__dict__.update(table.__dict__)
            self.gain = gain

        def rows(self, start, count):
            # Round once to float32 because intermediate BF16 rounding loses precision in the folded rows.
            x = super().rows(start, count).astype("f8") * settings["embed_scale"]
            size = np.sqrt((x * x).mean(-1, keepdims=True) + settings["embedding_norm_eps"])
            return (x / size * self.gain).astype("f4")

    width = settings["hidden_size"],
    gain = Vector(checkpoint.weight("model.embed_norm.weight", 0, width, 0, width)).codes(0, 1)
    found["embed"] = Normed(found["embed"], np.frombuffer(gain, "<f4").astype("f8"))


# The graph


def choose(c, kind, bits, path, runtime, switches, **more):
    """The forms of every other model but for the linear attention, for which there is this one way."""
    from . import forms

    for switch in switches:
        if switch.rpartition(":")[2] == BLOCK:
            raise forms.LedgerError(f"Omit --form {switch}. That kernel takes values of at most 128 numbers a head and no correction above one.")
    if runtime and forms.version(forms.wanted(runtime)) < forms.version(RUNTIME):
        raise Refused(f"An Olmicro file needs LiteRT-LM {RUNTIME} or later, so give no earlier --runtime.")
    form, reasons = forms.choose(c, kind, bits, path, runtime, switches, without=(BLOCK,), **more)
    reasons.append(f"The layers with linear attention are written around {NAME}, with their norms and gates in front of it and behind it.")
    return form, reasons


def layer(call, index, x):
    """What goes into the matrix `o` of the layer, [1, T, heads * numbers]."""
    g, c, t = call.g, call.c, call.t
    p, h, d = f"{index}.", c.linear_heads, c.linear_value
    conv, state = c.states(index)
    # Calls need a nonempty prefix of real tokens because the convolution counts rows from the left and a single row always advances the state.
    if t > 1 and index == c.conv_layers[0]:
        call.real = convolutions.real_tokens(g, call.mask, t)
    mask, count = call.real if t > 1 else (None, None)
    row, gates = projections(call, p, x)
    previous = call.port(conv, [1, c.conv_length - 1, c.channels])
    old = call.port(state, [1, h, c.key_width, d])
    mixed, history = delta_block.convolve(g, c, row, previous, p + "filter", count)
    call.result(conv, history)
    take = call.scaled(g.each(OP.LOGISTIC, gates["b"]), c.beta_scale)
    decay = g.multiply(softplus(g, g.add(gates["a"], g.weight(p + "a_bias", [h]))), g.weight(p + "rate", [h]))
    if mask is not None:  # an empty row of a prompt changes nothing
        take, decay = g.multiply(take, mask), g.multiply(decay, mask)
    take, decay = (g.reshape(y, [1, h, 1]) if t == 1 else g.transpose(y, [0, 2, 1]) for y in (take, decay))
    y, new = update(g, c, *heads(g, c, mixed), take, decay, old)
    call.result(state, new)
    y = rms_norm(g, y if t == 1 else g.transpose(y, [0, 2, 1, 3]), g.weight(p + "out_norm", [d]), c, epsilon=c.read_eps)
    return g.multiply(g.reshape(y, [1, t, h * d]), activated(g, gates["z"], "silu"))


def projections(call, p, x):
    """(the joined row of q, k and v, {name of a gate: its row})."""
    c, g = call.c, call.g
    keys, values = c.linear_keys * c.key_width, c.linear_heads * c.linear_value
    if call.form.projection == "joined":
        row = call.linear(x, p + "qkv", c.channels)
    else:
        row = g.concat([call.linear(x, p + part, n) for part, n in zip("qkv", (keys, keys, values))], 2)
    gates, rows = {}, dict(z=values, b=c.linear_heads, a=c.linear_heads)
    for group in c.gate_groups:
        widths = [rows[name] for name in group]
        made = call.linear(x, p + group, sum(widths))
        gates.update(zip(group, [made] if len(group) == 1 else delta_block.split(g, made, widths), strict=True))
    return row, gates


def heads(g, c, mixed):
    """q / |q| / sqrt(width), k / |k| and v, [1, heads, T, numbers]. A norm divides by the root of the mean square, so its gain makes up for the width."""
    t, width, first, found = g.shapes[mixed][1], c.key_width, 0, []
    for part, count, size in (("q", c.linear_keys, width), ("k", c.linear_keys, width), ("v", c.linear_heads, c.linear_value)):
        x = g.slice(mixed, [0, 0, first], [1, t, count * size])
        x = g.reshape(x, [1, count, 1, size] if t == 1 else [1, t, count, size])
        if part != "v":
            gain = g.constant(np.full(size, 1 / width if part == "q" else width ** -0.5), [size], name=f"unit_{part}")
            x = rms_norm(g, x, gain, c, epsilon=c.unit_eps / width)
        found.append(x if t == 1 else g.transpose(x, [0, 2, 1, 3]))
        first += count * size
    return found


def update(g, c, q, k, v, take, decay, old):
    """The recurrence as one operator, and for a CPU the same in ordinary ones. q, k, v [1, heads, T, numbers], take and decay [1, heads, T]."""
    _, h, t, d = g.shapes[v]
    width, repeat = c.key_width, h // c.linear_keys

    def body(b, q, k, v, take, decay, old):
        if repeat > 1:
            q, k = (b.gather(x, b.integers(np.repeat(np.arange(c.linear_keys), repeat)), 1) for x in (q, k))
        if t == 1:
            q, k, v, take, decay = (b.reshape(x, s) for x, s in zip((q, k, v, take, decay), ([1, 1, h, width], [1, 1, h, width], [1, 1, h, d], [1, 1, h], [1, 1, h])))
        else:
            q, k, v = (b.transpose(x, [0, 2, 1, 3]) for x in (q, k, v))
            take, decay = (b.transpose(x, [0, 2, 1]) for x in (take, decay))
        y, new = delta_block.update(b, q, k, v, take, decay, old)
        return (b.reshape(y, [1, h, 1, d]) if t == 1 else b.reshape(b.transpose(y, [1, 0, 2]), [1, h, t, d])), new

    return g.composite(NAME, [q, k, v, take, decay, old], [[1, h, t, d], g.shapes[old]], dict(gated_delta.PLAIN), body)


def ports(signature, c):
    """Each layer reads and writes its own two states, in the order of the layers, and both operators get what their kernels read."""
    t, ops = signature.inputs["input_pos"].shape[0], signature.graph.operators
    steps = {o.inputs[1]: o for o in ops if o.kind == short_conv.NAME}
    updates = {o.inputs[5]: o for o in ops if o.kind == NAME}
    order = []
    for i in c.conv_layers:
        conv, state = c.states(i)
        for port, shape in ((conv, (1, c.conv_length - 1, c.channels)), (state, (1, c.linear_heads, c.key_width, c.linear_value))):
            if any(side[port].shape != shape or side[port].type != "FLOAT32" for side in (signature.inputs, signature.outputs)):
                raise Refused(f"The state {port} of {signature.name} does not fit its linear attention layer.")
        step, update = steps.get(signature.inputs[conv]), updates.get(signature.inputs[state])
        if not step or not update or step.outputs[1] is not signature.outputs[conv] or update.outputs[1] is not signature.outputs[state]:
            raise Refused(f"The two states of layer {i} in {signature.name} need a convolution and an update of their own.")
        kinds, _ = short_conv.sizes(short_conv.attributes(step.attributes), step.inputs, step.outputs)
        if kinds != ["x", "state", "weight"] + ["count"] * (t > 1) or step.attributes != recurrent.conv_attributes(c):
            raise Refused(f"The convolution of layer {i} in {signature.name} must mix four tokens and apply SiLU.")
        keys, values = (1, c.linear_keys, t, c.key_width), (1, c.linear_heads, t, c.linear_value)
        if update.attributes != gated_delta.PLAIN or [x.shape for x in update.inputs[:5]] != [keys, keys, values, values[:3], values[:3]]:
            raise Refused(f"The update of layer {i} in {signature.name} has other sizes or settings than its kernel takes.")
        convolutions.same_filter(signature.graph.model.graph(step.body), step.inputs[2])
        order.append((step.at, update.at))
    if order != sorted(order) or not len(steps) == len(updates) == len(order):
        raise Refused(f"The states of {signature.name} do not follow the order of its layers.")

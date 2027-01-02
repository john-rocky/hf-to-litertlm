"""Do the operators of a graph say in their attributes what their bodies compute?

A composite such as `odml.rms_norm` carries a body and attributes. Where a runtime has a kernel for its name, as every GPU path does,
it goes by the attributes and never reads the body. The proof runs the bodies. So a file whose attributes tell another story than its
bodies gives other answers on another machine, and nobody can say which of them the author meant: it is refused.
"""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from . import contract, places
from .errors import Refused
from .flow import Flow
from .graph import frequencies
from .rotation import base_of, computed_row, partial


def near(a, b, part=1e-5):
    return math.isclose(a, b, rel_tol=part)


def turned_by(body, c):
    """(frequencies, gain) of the rotation in the body of an operator. Where some layers of a model turn in another way than the others, each operator is
    for one of the two, and its body holds the frequencies of that one."""
    ways = [(frequencies(c.theta, c.turned or c.head_dim), 1.0)] if c.frequency_layers or not c.frequencies else []
    ways += [(c.frequencies, c.rope_gain)] if c.frequencies else []
    if any(s.kind in ("COS", "SIN") for s in body.operators):
        flow = Flow(SimpleNamespace(graph=body, inputs={}, outputs=dict(enumerate(body.outputs))))
        row = computed_row(flow, flow.outputs, c.head_dim)
        ways = [way for way in ways if len(row) == len(way[0]) and np.allclose(row, way[0], rtol=1e-6, atol=0)]
    if len(ways) != 1:
        raise Refused("The rotation in the body of an operator does not match one row of frequencies of the model.")
    return ways[0]


def wanted(o, c, value_caches):
    """{attribute: (whether it is right, what the body computes with)} for one operator and the Config that its graph was read as."""
    a, out = o.attributes, {}

    def say(name, right, value):
        if name == "max_timescale" and "base" in a:
            name = "base"
        if name in a:
            out[name] = right(a[name]) if callable(right) else a[name] == right, value

    def equal(name, value):
        say(name, value, value)

    def epsilon():
        say("epsilon", lambda x: near(x, c.norm_eps), c.norm_eps)

    def rotation():
        if "base" in a and "max_timescale" in a and a["base"] != a["max_timescale"]:
            raise Refused(f"The rotation in {o.kind} gives different values for base and max_timescale. Use the same base for both.")
        body = o.inputs[0].model.graph(o.body)
        if not any(x is body.inputs[1] for step in body.operators for x in step.inputs):  # the positions are not read: nothing turns
            return equal("proportion", 0.0)
        if o.kind == "odml.qkv_norm_rope" and c.turned not in (0, c.head_dim):
            return say("max_timescale", False, "a rotation of a part of each head")
        say("min_timescale", lambda x: x == 1, 1.0)
        row, gain = turned_by(body, c)
        if gain == 1 and (turn := partial(row)):
            n = np.count_nonzero(row)
            say("max_timescale", lambda b: 0 < b < math.inf and np.array_equal(frequencies(b, 2 * len(row))[:n], row[:n]), turn[0])
            equal("proportion", turn[1])
            # Without a proportion a GPU turns every pair. odml.rope also accepts another name for it.
            if "proportion" not in a and contract.attributes(o).get("proportion", 1.0) != turn[1]:
                raise Refused(f"The body of {o.kind} turns a fraction {turn[1]} of the pairs, but the operator does not give that proportion.")
            return
        fits = lambda base: 0 < base < math.inf and gain == 1 and np.allclose(frequencies(base, 2 * len(row)), row, rtol=1e-6, atol=0)
        base = c.theta if fits(c.theta) else base_of(np.array(row, "<f4"), 2 * len(row))[0]
        say("max_timescale", fits, base if fits(base) else "a rotation that no base describes")
        equal("proportion", 1.0)

    if o.kind == "odml.rms_norm":
        # The body always supplies a number. Only the attribute reaches the kernel.
        if not isinstance(a.get("epsilon"), float):
            raise Refused("The operator odml.rms_norm needs a floating point epsilon.")
        eps = 1e-6 if getattr(c, "latent", None) and o.inputs[1].name.endswith((".qn", ".kn")) else c.norm_eps
        if getattr(c, "post_norm_eps", 0.) and o.inputs[1].name.endswith((".attn_post_norm", ".ffn_post_norm")):
            eps = c.post_norm_eps
        if getattr(c, "query_rank", 0):
            shape = o.inputs[0].shape
            prompt_head = (len(shape) == 4 and shape[0] == 1 and shape[1] > 1 and shape[2:] == (c.linear_heads, c.linear_value)
                           and o.inputs[1].name == "kimi_head_gain" and o.inputs[1].place)
            if prompt_head or shape == (1, 2 * c.linear_heads, 1, c.linear_value):
                # Kimi heads use a sum of squares. An RMS kernel takes the mean.
                eps /= c.linear_value
        if getattr(c, "channels_apart", False):
            eps = c.epsilon_of(o.inputs[1].name)
        say("epsilon", lambda x: 0 < x and np.float32(x) == np.float32(eps), eps)
    elif o.kind == "odml.rope":
        rotation()
    elif o.kind == "odml.qkv_norm_rope":
        rotation()
        heads, kv = c.heads, c.kv_heads
        if c.heads_per_layer and len(o.inputs) == 4:
            heads, rest = divmod(o.inputs[0].shape[-1], c.head_dim)
            heads -= 2 * kv
            if rest or heads not in c.heads_per_layer or o.outputs[0].shape[1] != heads:
                raise Refused("The joined projection and its query heads disagree.")
        if len(o.inputs) == 3 and len(o.outputs) == 1:
            # A separate q or k projection uses the query slot of the kernel.
            # There are no additional key or value rows in this call.
            shape = o.outputs[0].shape
            if (len(shape) != 4 or shape[1] not in (c.heads, c.kv_heads, *c.heads_per_layer) or shape[-1] != c.head_dim
                    or o.inputs[0].shape != (1, shape[2], shape[1] * c.head_dim) or o.inputs[2].shape != (c.head_dim,)
                    or c.qk_norm != "before"):
                raise Refused(f"A single rotated projection needs query or key heads of width {c.head_dim}. Use output shape [batch, heads, tokens, width], input shape [1, tokens, heads * width], a gain of that width, and normalization before rotation.")
            heads, kv = shape[1], 0
        for name, value in (("num_heads", heads), ("num_kv_heads", kv), ("head_dim", c.head_dim)):
            equal(name, value)
        if a.get("has_v_norm", False) != bool(getattr(c, "layer_width", 0) and kv):
            raise Refused("The has_v_norm setting of odml.qkv_norm_rope disagrees with its body. A GPU takes it as false when it is missing.")
        if c.qk_norm == "none":  # the kernel's norm has to let the numbers pass, and the gains hold the scale of q
            say("epsilon", lambda x: x > 1e6, "none, for the model has no norm on q and k")
        else:
            epsilon()
    elif o.kind == "odml.swiglu":
        width = o.outputs[0].shape[-1]
        if getattr(c, "layer_width", 0) and a.get("activation") != c.activation:
            raise Refused("Use approximate GELU for the joined gate.")
        equal("gate_size", width if c.shared_layers and width == c.shared_width else c.ffn)
    elif o.kind == "odml.cache_update":
        heads, width = places.cache_heads(o.inputs[3], c)
        for name, value in (("cache_size", c.cache), ("head_size", width), ("kv_cache_batch_size", heads), ("is_ring_buffer", False)):
            equal(name, value)
    elif o.kind == "odml.runtime_bmm":
        equal("is_src", o.inputs[1] in value_caches)
    elif o.kind == "odml.sdpa_transposed":
        equal("k_ts_idx", 2)
        equal("v_ts_idx", 3)
    return out


def passing_gains(o, c):
    """Whether the two gains of a fused rotation without norms are what its kernel needs: the scale of q, and 1 for k."""
    if o.kind != "odml.qkv_norm_rope" or c.qk_norm != "none" or len(o.inputs) != 4:
        return True
    scales = {c.q_scale, c.unrotated_q_scale or c.q_scale} if c.unrotated else {c.q_scale}
    rows = [t.values().astype(np.float64) / math.sqrt(o.attributes["epsilon"]) for t in o.inputs[2:] if t.place is not None]
    if len(rows) != 2:
        return False
    q, k = rows
    if c.inverse_layer_scale:
        scales = {c.q_scale / (i + 1) for i in range(c.layers)}
    return any(np.allclose(q, s, rtol=1e-3, atol=0) for s in scales) and np.allclose(k, 1, rtol=1e-3, atol=0)


def compare(signature, config, owners=None):
    """Raises Refused for the first operator whose attributes and body disagree."""
    ops = signature.graph.operators
    value_caches = {t for name, t in signature.outputs.items() if name.startswith("kv_cache_v_")}
    # The kernel uses sums of squares. Its two head norms use means, with epsilon divided by the width.
    inner = {i for layer in getattr(signature.graph, "counted", {}).values() for i in layer.head_norms}
    for o in ops:
        if o.body is None:
            continue
        if o.kind == "odml.rms_norm" and o.outputs[0].index in inner:
            continue  # Both epsilons are checked against the kernel in recurrent.ports.
        c = owners.get(o, config) if owners else config
        if getattr(c, "layer_width", 0) and o.kind in (contract.FUSED, contract.TURN, contract.WRITE):
            width = o.outputs[0].shape[-1]
            if width == c.full_width:
                c = replace(c, head_dim=width, frequency_layers=())
            else:
                c = replace(c, frequencies=(), frequency_layers=())
        for name, (right, value) in wanted(o, c, value_caches).items():
            if not right:
                raise Refused(
                    f"The file contradicts itself: an operator {o.kind} in {signature.name} says {name} = {o.attributes[name]}, and its body "
                    f"computes with {value}. A GPU goes by the first and a CPU by the second, so the two give different answers."
                )
        if not passing_gains(o, c):
            raise Refused(f"The file contradicts itself: an operator {o.kind} in {signature.name} scales q or k in another way than its body does.")

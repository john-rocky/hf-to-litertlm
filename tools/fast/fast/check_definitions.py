"""What a GPU computes for an operator with a kernel of its own: from its attributes and its inputs, never from its body.

The definitions follow the reference that LiteRT tests its kernels with (litert/test/generators), and what its GPU delegate reads
from an operator (ml_drift_delegate/delegate/composite). Beside the attributes of the operator, `a` holds two facts about its place
in the graph: "slots", the length of the cache, and "written", whether its cache comes from odml.cache_update."""
import numpy as np

from .errors import Refused


class Disagree(Exception):
    """What an operator is told contradicts the graph around it."""


def rms_norm(a, x, gain):
    if not isinstance(a.get("epsilon"), float) or not a["epsilon"] > 0:
        raise Disagree("the norm needs a positive floating point epsilon")
    return [_unit(x, a["epsilon"]) * gain]


def rope(a, x, positions):
    """x [1, heads, tokens, numbers of a head] turned by positions [1, tokens]."""
    half = x.shape[-1] // 2
    turning = int(a.get("proportion", 1.0) * half)
    scales = a.get("min_timescale", 1.0) * (a["max_timescale"] / a.get("min_timescale", 1.0)) ** (np.arange(half) / half)
    angles = np.where(np.arange(half) < turning, positions.reshape(-1, 1) / scales, 0)
    left, right, cos, sin = x[..., :half], x[..., half:], np.cos(angles), np.sin(angles)
    return [np.concatenate([left * cos - right * sin, right * cos + left * sin], -1)]


def qkv_norm_rope(a, x, positions, q_gain, k_gain=None):
    """The joined row cut into q, k and v; a norm and a gain on q and k, then the rotation."""
    if (k_gain is None) != (a["num_kv_heads"] == 0) or k_gain is None and a.get("has_v_norm"):
        raise Disagree("the gain inputs disagree with the key and value heads")
    heads, kv_heads, width = a["num_heads"], a["num_kv_heads"], a["head_dim"]
    rows = x.reshape(-1, heads + 2 * kv_heads, width).transpose(1, 0, 2)[None]
    q, k, v = np.split(rows, [heads, heads + kv_heads], axis=1)
    if k_gain is None:
        return rope(a, _unit(q, a["epsilon"]) * q_gain, positions)
    if a.get("has_v_norm"):
        v = _unit(v, a["epsilon"])
    q, k = (rope(a, _unit(y, a["epsilon"]) * gain, positions)[0] for y, gain in ((q, q_gain), (k, k_gain)))
    return [q, k, v]


def swiglu(a, x):
    gate, up = x[..., : a["gate_size"]], x[..., a["gate_size"] :]
    if a.get("activation") == "gelu_tanh":
        t = np.sqrt(2 / np.pi) * gate * (1 + .044715 * gate * gate)
        return [.5 * gate * (1 + np.tanh(t)) * up]
    return [gate / (1 + np.exp(-gate)) * up]


def sdpa_transposed(a, q, k, v, mask, _):
    """softmax(q k^T, masked) v, with k [1, heads, slots, numbers] and v [1, heads, numbers, slots]."""
    if (a.get("k_ts_idx", 2), a.get("v_ts_idx", 3)) != (2, 3) or (k.shape[2], v.shape[3]) != (a["slots"],) * 2:
        raise Disagree("the slots of its cache are not where it is told")
    if a.get("from_cache_update", a["written"]) != a["written"]:
        raise Disagree(f"from_cache_update is {a['from_cache_update']}, and its k and v {'do' if a['written'] else 'do not'} come from there")
    if a.get("is_causal") and mask.shape[2] != q.shape[2]:
        raise Disagree("is_causal is set, and its rows are not one a token")
    if k.dtype == np.int8:
        k, v = (x.astype("f4") * s for x, s in zip((k, v), a["steps"]))
    group = q.shape[1] // k.shape[1]
    scores = q @ np.repeat(k, group, 1).transpose(0, 1, 3, 2)
    scores = np.where(mask, scores, -1e30) if mask.dtype == bool else scores + mask  # not infinity: a row that fills up a short prompt sees no slot
    shares = np.exp(scores - scores.max(-1, keepdims=True))
    return [shares / shares.sum(-1, keepdims=True) @ np.repeat(v, group, 1).transpose(0, 1, 3, 2)]


def runtime_bmm(a, x, y, _):
    """x y^T, where y is a cache: k, or with is_src v, whose slots come last."""
    if not a["is_global"]:
        raise Refused("odml.runtime_bmm with is_global = False: this test does not know what a GPU makes of it.")
    if a.get("rhs_cache_update") and not a["written"]:
        raise Disagree("rhs_cache_update is set, and its cache does not come from there")
    if y.shape[3 if a["is_src"] else 2] != a["slots"]:
        raise Disagree(f"is_src is {bool(a['is_src'])}, and its cache is the other one")
    if y.dtype == np.int8:
        y = y.astype("f4") * a["steps"][0]
    return [x @ y.transpose(0, 1, 3, 2)]


def cache_update(a, k, v, live, cache_k, cache_v, *_):
    """k and v [1, heads, tokens, numbers] written into the caches from the first of the `live` slots on."""
    if a.get("is_ring_buffer"):
        raise Refused("odml.cache_update with is_ring_buffer: this test does not know what a GPU makes of it.")
    _, heads, slots, width = cache_k.shape
    if (a["kv_cache_batch_size"], a["cache_size"], a["head_size"]) != (heads, slots, width):
        raise Disagree("its attributes name another size than its cache has")
    start, tokens, cache_k, cache_v = live.flat[0], k.shape[2], cache_k.copy(), cache_v.copy()
    if cache_k.dtype == np.int8:
        k, v = (np.clip(np.rint(x / a["scale_" + p]), -128, 127) for p, x in zip("kv", (k, v)))
    cache_k[:, :, start : start + tokens] = k
    cache_v[..., start : start + tokens] = v.transpose(0, 1, 3, 2)
    return [cache_k, cache_v]


def short_conv_step(a, joined, state, w, count=None, real=None):
    """The kernel keeps the last L - 1 real products, even if a prompt is shorter than that."""
    length = a.get("conv_L_cache")
    _, t, width = joined.shape
    bias = 0
    if "channels_last" in a or real is not None:
        if (a.get("channels_last") is not True or length != 4 or a.get("is_gated") is not False
                or count is None or count.shape != (1, 1, width) or count.dtype != np.float32):
            raise Disagree("the Mamba convolution requires channels-last layout, four taps, no convolution gate, and a FLOAT32 bias of shape [1, 1, channels]")
        bias, count = count, real
    if a.get("is_gated") is False:
        if (length not in (4, 5) or type(length) is not int or a.get("use_silu") is not True
                or state.shape != (1, length - 1, width) or w.shape != (1, length, width)
                or (count is None) != (t == 1) or count is not None and (count.shape != (1,) or count.dtype != np.int32)):
            raise Disagree("the convolution does not fit the linear attention layer")
        rows = np.concatenate([state, joined.astype("f8")], axis=1)
        first = 1 if count is None else int(count[0])
        y = sum(rows[:, j : j + t] * w[:, j] for j in range(length)) + bias
        return [y / (1 + np.exp(-y)), rows[:, first : first + length - 1]]
    if "is_gated" in a or "use_silu" in a:
        raise Disagree("the short convolution has unknown gate settings")
    n = width // 3
    if (type(length) is not int or length not in (3, 7) or joined.shape != (1, t, 3 * n)
            or state.shape != (1, length - 1, n) or w.shape != (1, length, n)
            or (count is None) != (t == 1) or count is not None and (count.shape != (1,) or count.dtype != np.int32)):
        raise Disagree("the inputs do not fit the length of the short convolution")
    left, gate, right = np.split(joined.astype("f8"), 3, axis=2)
    rows = np.concatenate([state, left * right], axis=1)
    first = 1 if count is None else int(count[0])
    y = sum(rows[:, j : j + t] * w[:, j] for j in range(length))
    return [gate * y, rows[:, first : first + length - 1]]


def gated_delta_block(a, *inputs):
    from . import gated_delta

    if a.get("mode") != 0 or not all(isinstance(a.get(n), float) and a[n] > 0 for n in ("eps", "norm_eps")):
        raise Disagree("the block needs mode zero and two positive epsilons")
    if inputs[0].shape[1] > 1 and len(inputs) < 7:
        raise Disagree("nobody tells the block which tokens of a prompt are real, so it takes the empty places into its state")
    _, heads, _, value = inputs[5].shape
    gated_delta.sizes([list(x.shape) for x in inputs], [[1, inputs[0].shape[1], heads * value], list(inputs[5].shape)])
    return gated_delta.kernel(a, *(x.astype("f8") for x in inputs))


def delta_steps(a, *inputs):
    from .gated_delta import custom_update

    if a.get("mode") != 0 or a.get("state_dtype") != "float32":
        raise Disagree("the three updates need mode zero and a float32 state")
    return custom_update(None, *(x.astype("f8") for x in inputs))


def _unit(x, epsilon):
    return x / np.sqrt(np.mean(np.square(x, dtype="f8"), -1, keepdims=True) + epsilon)


# {name: (definition, number of inputs, the attributes that it takes in)}. All others are refused.
TURN = ("min_timescale", "max_timescale", "proportion")
DEFINITIONS = {
    "gated_delta_update": (delta_steps, 6, ("mode", "state_dtype")),
    "odml.short_conv_step": (short_conv_step, (3, 4, 5), ("conv_L_cache", "is_gated", "use_silu", "channels_last")),
    "odml.gated_delta_block": (gated_delta_block, (6, 7), ("eps", "norm_eps", "mode")),
    "odml.rms_norm": (rms_norm, 2, ("epsilon",)),
    "odml.rope": (rope, 2, TURN),
    "odml.qkv_norm_rope": (qkv_norm_rope, (3, 4), (*TURN, "num_heads", "num_kv_heads", "head_dim", "epsilon", "has_v_norm")),
    "odml.swiglu": (swiglu, 1, ("gate_size",)),
    "odml.sdpa_transposed": (sdpa_transposed, 5, ("is_causal", "from_cache_update", "k_ts_idx", "v_ts_idx")),
    "odml.runtime_bmm": (runtime_bmm, 3, ("is_src", "is_global", "rhs_cache_update")),
    "odml.cache_update": (cache_update, 7, ("kv_cache_batch_size", "cache_size", "head_size", "is_ring_buffer")),
}


def definition(name, attributes, inputs, int8_cache=False):
    """The definition of an operator, if this test knows all of it."""
    if name not in DEFINITIONS:
        raise Refused(f"the operator {name}: this test does not know what a GPU makes of it.")
    function, count, known = DEFINITIONS[name]
    if inputs not in (count if isinstance(count, tuple) else (count,)):
        raise Refused(f"{name} with {inputs} inputs: this test knows it with {count}.")
    if name == "odml.cache_update" and int8_cache:
        if "scale_k" not in attributes or "scale_v" not in attributes:
            raise Refused("An 8-bit cache needs both scale_k and scale_v.")
        known += ("scale_k", "scale_v")
    if name == "odml.swiglu" and attributes.get("activation") == "gelu_tanh":
        known += ("activation",)
    if unknown := sorted(set(attributes) - set(known)):
        raise Refused(f"{name} with the attribute {unknown[0]}: this test does not know what a GPU makes of it.")
    return function

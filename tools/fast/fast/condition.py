"""Prepare the weights once per physical layer and the gains once per visit."""
import math

import numpy as np

from .errors import Unusable
from .passes import FF, FULL, LINEAR
from .record import Matrix


def projections(c, part):
    """The first products, in the order of the joined rows, and the last product."""
    if part == FF:
        return {"up": {"up": c.ffn}}, "down", c.ffn
    if part == FULL:
        q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
        return {"qkv": dict(q=q, k=k, v=k)}, "o", q
    v, k, h = c.linear_heads * c.linear_value, c.linear_keys * c.linear_width, c.linear_heads
    return {"vkq": dict(v=3*v, k=3*k, q=k), "ab": dict(a=h, b=3*h), "z": dict(z=v)}, "out", v


def matrix_sizes(c):
    """Shapes after joining rows, for the choice of scales."""
    d = c.hidden
    sizes = {"reduce": (c.rank, d), "expand": (d, c.rank), "update": (d, d)}
    for part in dict.fromkeys(c.parts):
        first, last, width = projections(c, part)
        sizes.update({role: (sum(group.values()), d) for role, group in first.items()})
        sizes[last] = d, width
    return sizes


def shapes(c):
    """Every tensor in the checkpoint, including the small network used only at conversion."""
    d, n, r = c.hidden, c.condition, c.rank
    sizes = {"lm_head.weight": (c.vocab, d), "embed_tokens.weight": (c.vocab, d), "norm_f.weight": (d,),
             "state_update.proj.weight": (d, d), "state_update.proj.bias": (d,), "state_update.base_alpha_raw": (d,),
             "loop_seam.entry_norm.weight": (d,)}

    def pair(name, rows, cols=n):
        sizes[name + ".weight"], sizes[name + ".bias"] = (rows, cols), (rows,)

    pair("loop_conditioner.mlp.0", n, 2*n)
    pair("loop_conditioner.mlp.2", n)
    for name in ("entry_gamma", "entry_beta", "input_mix", "exit_gate"):
        pair("loop_seam." + name, d)
    for i, part in enumerate(c.parts):
        p = f"layers.{i}."
        sizes[p + "norm.weight"] = d,
        if i >= c.first:
            l = p + "loop_conditioning."
            for name in ("gamma_head", "beta_head", "gate_head", "adapter_gate"):
                pair(l + name, r if name == "adapter_gate" else d)
            sizes[l + "down_proj.weight"], sizes[l + "up_proj.weight"] = (r, d), (d, r)
        m = p + "mixer."
        first, last, width = projections(c, part)
        for group in first.values():
            for key, rows in group.items():
                sizes[m + key + "_proj.weight"] = rows, d
        sizes[m + last + "_proj.weight"] = d, width
        if part == LINEAR:
            sizes[m + "conv1d.weight"] = c.channels, 1, 4
            sizes[m + "dt_bias"] = sizes[m + "A_log"] = c.linear_heads,
            sizes[m + "norm.weight"] = width,
    return {k if k.startswith("lm_head.") else "model." + k: v for k, v in sizes.items()}


def order(c, role):
    def heads(h, steps, width):
        return np.arange(h * steps * width).reshape(steps, h, width).swapaxes(0, 1).ravel()

    if role == "vkq":
        v = heads(c.linear_heads, 3, c.linear_value)
        return np.concatenate([v, len(v) + heads(c.linear_keys, 4, c.linear_width)])
    if role == "ab":
        return heads(c.linear_heads, 4, 1)


class Row(Matrix):
    bits, scale_bits = 32, 0

    def __init__(self, x):
        self.x = np.asarray(x, "<f4").reshape(1, -1)
        if not np.isfinite(self.x).all():
            raise Unusable("The loop conditioning produced a non-finite value.")
        self.shape = self.x.shape

    def codes(self, start, count):
        return self.x[start:start + count].tobytes()

    def scales(self, start, count):
        return b""


class Projection:
    """Gather runs of rows on demand. A whole folded copy of the output stack would take gigabytes."""

    def __init__(self, name, parts, index=None, adapter=None, gain=None):
        self.name, self.adapter, self.gain = name, adapter, gain
        self.shape = sum(w.shape[0] for w in parts.values()), next(iter(parts.values())).shape[1]
        self.index = np.arange(self.shape[0]) if index is None else index
        self.runs = []
        start = 0
        for key, w in parts.items():
            steps = 3 if key == "b" or index is not None and key in ("v", "k") else 1
            size = w.shape[0] // steps
            for i in range(steps):
                self.runs.append((w, start, i * size, size, key == "a"))
            start += w.shape[0]

    def rows(self, start, count):
        out = np.empty((count, self.shape[1]), "f4")
        for w, base, at, size, negate in self.runs:
            ids = self.index[start:start + count] - base
            use = (ids >= at) & (ids < at + size)
            if use.any():
                rows = ids[use]
                x = w.rows(int(rows[0]), len(rows))
                out[use] = -x if negate else x
        if self.adapter:
            up, gate, down = self.adapter
            out += ((out @ up) * gate) @ down
        if self.gain is not None:
            out *= self.gain[start:start + count, None]
        return out


def conditions(c, read):
    half = c.condition // 2
    freq = np.exp(np.arange(half, dtype="f4") * (-math.log(100) / half))

    def embed(x):
        a = freq * (100 * x)
        return np.concatenate([np.cos(a), np.sin(a)])

    x = np.stack([np.concatenate([embed((r+1) / c.passes), embed(c.passes / c.budget)]) for r in range(c.passes)])
    x = x @ read("loop_conditioner.mlp.0.weight").T + read("loop_conditioner.mlp.0.bias")
    x = x / (1 + np.exp(-x))
    return x @ read("loop_conditioner.mlp.2.weight").T + read("loop_conditioner.mlp.2.bias")


def prepare(c, checkpoint, folder=None):
    from .read_hf import Original

    w = {name.removeprefix("model."): checkpoint.weight(name, 0, shape, 0, (shape[0], shape[-1]) if len(shape) == 3 else shape)
         for name, shape in shapes(c).items()}
    checkpoint.check_all_used()

    def read(key):
        a = w[key]
        return a.rows(0, a.shape[0]).reshape(a.shape) if len(a.shape) > 1 else a.rows(0, 1)[0]

    cs = conditions(c, read)
    weights = {"embed": w["embed_tokens.weight"], "head": w["lm_head.weight"]}
    vectors = {"norm": Row(read("norm_f.weight"))}
    update_bias = Row(read("state_update.proj.bias"))
    for j, i in enumerate(c.order):
        part, p, source = c.parts[i], f"{j}.", f"layers.{i}."
        m, l = source + "mixer.", source + "loop_conditioning."
        r = min((j - c.first) // c.middle, c.passes - 1)

        def head(name, prefix=l):
            return read(prefix + name + ".weight") @ cs[r] + read(prefix + name + ".bias")

        gain, adapter, gate = read(source + "norm.weight"), None, None
        if i >= c.first:
            gain *= 1 + head("gamma_head")
            shift, gate, control = head("beta_head"), 1 + head("gate_head"), head("adapter_gate")
            down = read(l + "down_proj.weight")
            if j < c.layers - c.last:
                weights[p + "reduce"], weights[p + "expand"] = w[l + "down_proj.weight"], w[l + "up_proj.weight"]
                vectors[p + "reduce_bias"], vectors[p + "expand_bias"] = Row(down @ shift), Row(shift)
                vectors[p + "control"], vectors[p + "gate_gain"] = Row(control), Row(gate)
                gate = None
            else:
                adapter = read(l + "up_proj.weight"), control, down
        vectors[p + "in_norm"] = Row(gain)
        if c.starts(j) and r:
            vectors[p + "entry_norm"] = Row(read("loop_seam.entry_norm.weight") * (1 + head("entry_gamma", "loop_seam.")))
            for key in ("entry_beta", "input_mix"):
                vectors[p + key] = Row(head(key, "loop_seam."))
        if c.ends(j):
            weights[p + "update"] = w["state_update.proj.weight"]
            vectors[p + "update_bias"] = update_bias
            # The first pass takes the whole step, a later one only what its gate has learned (the makers' equation).
            vectors[p + "step"] = Row(np.logaddexp(0, read("state_update.base_alpha_raw")) * (head("exit_gate", "loop_seam.") + int(r == 0)))
        first, last, _ = projections(c, part)
        if r > 0 and not adapter:
            # The first visit has already joined and reordered this layer's rows.
            for role in (*first, last):
                weights[p + role] = weights[f"{i}.{role}"]
            if part == LINEAR:
                for role in ("ab_bias", "filter", "fade", "out_norm"):
                    vectors[p + role] = vectors[f"{i}.{role}"]
            continue
        for role, group in first.items():
            if len(group) == 1 and not adapter:
                # The up and z matrices already have their final row order.
                weights[p + role] = w[m + role + "_proj.weight"]
                continue
            joined = {key: w[m + key + "_proj.weight"] for key in group}
            a = weights[p + role] = Projection(m + role, joined, order(c, role), adapter)
            if adapter or role == "ab":
                bias = np.zeros(a.shape[0], "f4")
                if adapter:
                    for at in range(0, len(bias), 512):
                        rows = bias[at:at + 512]
                        rows[:] = a.rows(at, len(rows)) @ shift
                if role == "ab":
                    bias[::4] -= read(m + "dt_bias")
                vectors[p + role + "_bias"] = Row(bias)
        out = w[m + last + "_proj.weight"]
        weights[p + last] = out if gate is None else Projection(out.name, {last: out}, gain=gate)
        if part == LINEAR:
            vectors[p + "filter"] = Row(read(m + "conv1d.weight")[order(c, "vkq")].T)
            vectors[p + "fade"] = Row(np.exp(read(m + "A_log")))
            vectors[p + "out_norm"] = Row(read(m + "norm.weight"))
    return Original("dory2", c, weights, vectors, [], folder)

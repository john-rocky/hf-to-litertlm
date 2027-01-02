"""Reconstruct the balanced checkpoint for the independent weight and decoder checks."""
import json
from dataclasses import replace
from threading import Lock

import numpy as np

from .errors import Refused
from .given import context_for
from .kv_cache import DESCRIPTION, quarters


def folds(file, c, own):
    description = file.decoder.model.description or b""
    if not description.startswith(DESCRIPTION.encode()):
        raise Refused("The INT8 file has no record of the balance to compare with the original.")
    try:
        data = json.loads(description[len(DESCRIPTION):])
        group = c.heads // c.kv_heads
        shared = c.qk_norm in ("before", "after")
        for i in sorted(file.kv_scales):
            if not 0 <= i < c.layers:
                raise ValueError
            owner = c.order.index(c.order[i]) if c.parts else i % own
            key = np.asarray(data[str(owner)])
            if (key.shape != (1 if shared else c.kv_heads, c.head_dim) or key.dtype.kind != "i" or np.abs(key).max() > 56
                    or c.qk_norm == "none" and np.any(key % 4)):
                raise ValueError
            n = (c.turned or c.head_dim) // 2
            if i not in c.unrotated and not np.array_equal(key[:, :n], key[:, n:2*n]):
                raise ValueError
            q = -key if shared else -np.repeat(key, group, 0)
            parts = {"q": q, "k": key} if c.qk_norm == "none" else {"qn": q, "kn": key}
            if c.qkv_bias:
                parts.update({p + "_bias": parts[p] for p in "qk" if p in parts})
            if c.parts:
                parts = {"qkv": np.concatenate([q, key, np.zeros_like(key)])}
                if i >= c.layers - c.last:
                    parts["qkv_bias"] = parts["qkv"]
            yield i, {name: quarters(x.ravel()) for name, x in parts.items()}
    except (ValueError, KeyError, TypeError, IndexError, OverflowError):
        raise Refused("The INT8 balance does not fit the heads and rotations of this model.") from None


class Tensor:
    def __init__(self, tensor, scale):
        self.tensor, self.data = tensor, tensor.data
        self.scale = scale[None, :] if self.data.shape[0] == 1 else scale[:, None]
        if self.scale.shape[0] > 1:
            self.row_factors = self.scale

    def floats(self, start, stop):
        x = self.tensor.floats(start, stop)
        if self.scale.shape[0] == 1:
            return x * self.scale
        return x * self.scale[start:stop]


def projections(file, folder, original, own):
    from .read_hf import read_settings

    c = read_settings(folder, context_for(file.decoder.slots()))[2]
    for layer, parts in folds(file, c, own):
        if layer >= own:
            continue
        if (layer, "q k v") in original:
            parts["q k v"] = np.concatenate([parts.pop(p, np.ones(n * c.head_dim, "f4")) for p, n in zip("qkv", (c.heads, c.kv_heads, c.kv_heads))])
        for name, scale in parts.items():
            key = layer, name.replace("_bias", " bias")
            original[key] = Tensor(original[key], scale)


def balanced(file, original, cache=False):
    """The fold alone leaves the original scores unchanged. Only the file also rounds the cache."""
    from .kv_balance import Rows
    from .hf_config import passes
    from .read_hf import read_settings

    if not file.kv_scales:
        return original
    c = original.config
    own = c.layers if c.parts else c.layers // passes(read_settings(original.weights["embed"].path.parent, context_for(c.cache))[0])
    vectors, weights = original.vectors.copy(), original.weights.copy()
    for i, parts in folds(file, c, own):
        for part, scale in parts.items():
            name = f"{i}.{part}"
            if name in vectors:
                if c.parts:
                    from .condition import Row
                    vectors[name] = Row(vectors[name].x * scale)
                else:
                    vectors[name] = Rows(vectors[name], scale)
            else:
                weights[name] = Projection(weights[name], scale)
    if cache:
        c = replace(c, kv_scales=tuple(file.kv_scales.get(i, ()) for i in range(c.layers)))
    return replace(original, config=c, weights=weights, vectors=vectors)


class Projection:
    def __init__(self, weight, scale):
        self.source, self.shape, self.scale = weight, weight.shape, scale

    def rows(self, start, count):
        return self.source.rows(start, count) * self.scale[start:start + count, None]


class Clipping:
    def __init__(self, steps):
        self.steps, self.lock = steps, Lock()
        self.counts = {part: {"clipped": 0, "total": 0} for part in ("keys", "values")}

    def observe(self, layer, k, v):
        for part, x, step in zip(self.counts, (k, v), self.steps[layer]):
            q = np.rint(x / step)
            count = int(np.count_nonzero((q < -128) | (q > 127)))
            with self.lock:
                self.counts[part]["clipped"] += count
                self.counts[part]["total"] += x.size


class Writes:
    """Compare just before rounding, then check the actual bytes and continue on the same side of each tie.

    A difference of one last digit can round a key to another byte. Passing that
    byte to later layers would measure the rounding of the first layer over and over.
    """
    def __init__(self, size):
        self.size, self.raw, self.ties = size, {}, 0

    def remember(self, layer, k, v):
        for part, x in zip("kv", (k, v)):
            self.raw[f"kv_cache_{part}_{layer}"] = x

    def compare(self, question, op, have, outputs):
        from .check_judge import Dispute
        from .check_logits import ROUNDING, _gap
        from .kv_cache import codes

        p = question.program
        at, n = question.start, getattr(question, "filled", None) or question.count
        first = min(at, self.size)
        for i, out in enumerate(outputs):
            name = p.input_names[op.inputs[3+i]]
            step = p.sub.tensors[op.outputs[i]].quantization.scale[0]
            x = have[op.inputs[i]][0, :, :n]
            original = self.raw[name][:, first:first+n]
            scale = np.abs(original).max()
            gap = _gap(original, x, scale) if scale or not np.isfinite(x).all() else float(np.abs(x).max())
            before = "before_" + name
            question.gaps[before] = gap
            if gap > ROUNDING and np.isfinite(gap):
                question.disputes[before] = Dispute(original.swapaxes(0, 1), x.swapaxes(0, 1).copy(), scale or 1.)
            seen = (out[0].swapaxes(1, 2) if i else out[0])[:, at:at+n]
            # CPU variants may multiply by the reciprocal and break a tie either way.
            units = x / step
            if np.any((seen != codes(x, step)) & (np.abs(units - seen) > .50002)):
                raise ValueError(f"{name} wrote a wrong byte")
            wanted = codes(original, step)
            if not question.wrong:
                self.ties += int(np.count_nonzero(seen != wanted))
            seen[:] = wanted

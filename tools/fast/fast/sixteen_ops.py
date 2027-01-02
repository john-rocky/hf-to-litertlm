"""One row per decode call. Keep only the written rows of caches and the last state of each visit."""
import numpy as np

from . import check_definitions, gated_delta, moe, precision, reference, simulate
from .check_run import look_up
from .errors import Refused
from .old_graph import NUMPY
from .sixteen_product import dot, half, lanes

PRODUCT, LOOKUP = "FULLY_CONNECTED", "EMBEDDING_LOOKUP"
SDPA = "odml.scaled_dot_product_attention"
CACHE = {"odml.cache_update", "DYNAMIC_UPDATE_SLICE"}
DELTA = {gated_delta.UPDATE, "gated_delta_update"}
STATE = DELTA | {"odml.short_conv_step", "odml.gated_delta_block"}
MOVES = {"RESHAPE", "SQUEEZE", "EXPAND_DIMS", "TRANSPOSE", "SLICE"} | CACHE


def cache_scores(ops, slots, mask):
    """Only a mask and its softmax read these scores, and only the value product reads the probabilities."""
    readers, caches, masks = {}, set(), {mask}
    for op in ops:
        if op.kind in ("RESHAPE", "CAST", "CONCATENATION", "NOT_EQUAL") and masks.intersection(op.inputs):
            masks.update(op.outputs)
        if op.kind in CACHE:
            caches.update(op.outputs)
        for t in op.inputs:
            readers[t] = op if t not in readers else None
    products = ("odml.runtime_bmm", "BATCH_MATMUL")
    found = set()
    for op in ops:
        if op.kind not in products or op.inputs[1] not in caches or op.outputs[0].shape[-1] != slots:
            continue
        chain = [op]
        masked = False
        while step := readers.get(chain[-1].outputs[0]):
            if step.kind == "SOFTMAX":
                end = readers.get(step.outputs[0])
                if masked and end and end.kind in products and end.inputs[1] in caches:
                    found.update([*chain, step])
                break
            if step.kind not in ("RESHAPE", "ADD", "SELECT_V2") or step.outputs[0].shape[-1] != slots:
                break
            if step.kind == "SELECT_V2":
                other = step.inputs[2]
                if not other.place or other.values().size != 1 or other.values().item() > -10000:
                    break
            masked |= step.kind != "RESHAPE" and bool(masks.intersection(step.inputs))
            chain.append(step)
    return found


def sigmoid(y, coarse):
    return 1 / half(1 + half(np.exp(-y))) if coarse else 1 / (1 + np.exp(-y))


def softmax(y, split):
    high = y.max(-1, keepdims=True)
    e = np.exp(y - high)
    inv = 1 / e.sum(-1, keepdims=True)
    return half(np.exp(half(y - half(high)))) * half(inv) if split else e * inv


def cache_axis(op, slots):
    axes = [i for i, (new, full) in enumerate(zip(op.inputs[1].shape, op.outputs[0].shape)) if new != full and full == slots]
    return axes[0] if len(axes) == 1 else None


class Kernels:
    wide, ablation = False, ""

    def compute(self, op, x, small):
        """One extra leading axis holds independent calls. Cache tensors hold just the newly written rows."""
        kind, a = op.kind, op.attributes
        shape = (self.n, *op.outputs[0].shape)
        coarse = small and self.coarse
        if op.added:  # the reader's transpose at a port, while we store only new rows
            return [x[0]]
        if kind in ("RESHAPE", "ADD", "SELECT_V2") and op in self.compact:
            shape = (*shape[:-1], self.used)
            x = [v[..., :self.used] if v.shape[-1:] == (self.slots,) else v for v in x]
        if kind == SDPA:
            if len(x) != 4 or set(a) - {"scale"} or op.inputs[1].shape[1] != self.slots or op.inputs[2].shape != op.inputs[1].shape:
                raise Refused("expected masked attention over two time-first caches")
            q = x[0].swapaxes(2, 3) * a.get("scale", 1.)
            return [self.attend(op, half(q) if small and not self.wide else q, *x[1:], small).swapaxes(2, 3)]
        if kind in STATE:
            return self.state(op, x, small)
        if kind == "odml.swiglu" and len(x) == 2:
            gate = x[0] * (half(sigmoid(x[0], coarse)) if small else sigmoid(x[0], False))
            return [(half(gate) if small else gate) * x[1]]
        if kind == "LOGISTIC":
            return [sigmoid(x[0], coarse)]
        if kind == "SOFTMAX":
            if op.option(0, "f", 0.) != 1:
                raise Refused("unknown softmax factor")
            return [softmax(np.clip(x[0], -65504, 65504) if small and op.inputs[0] not in self.visible else x[0], coarse)]
        if kind == "CUMSUM" and small and x[0].dtype.kind == "f":
            if op.option(0, "?") or op.option(1, "?"):
                raise Refused("unexpected sum order")
            axis = int(x[1].item())
            return [np.add.accumulate(x[0], axis=axis + (axis >= 0), dtype="f2")]
        if kind == "TOPK_V2":
            return moe.top(op, *x)
        if kind == "ONE_HOT":
            return [np.stack([moe.one_hot(op, y, *x[1:]) for y in x[0]])]
        if op.body is not None:
            check_definitions.definition(kind, a, len(x))
        if kind == LOOKUP:
            return [look_up(x[1], x[0]).reshape(shape)]
        if kind == "odml.rms_norm":
            unit = reference.norm(x[0], 1., a["epsilon"])
            return [(half(unit) if small else unit) * x[1]]
        if kind == "odml.swiglu":
            return check_definitions.swiglu(a, x[0])
        if kind in precision.ROTATIONS:
            return rotate(kind, a, small, *x)
        if kind == "odml.cache_update":
            if a.get("is_ring_buffer") or not np.array_equal(x[2].reshape(self.n, -1)[:, 0], self.pos):
                raise Refused("nonconsecutive cache")
            if (a["kv_cache_batch_size"], a["cache_size"], a["head_size"]) != (x[0].shape[2], self.slots, x[0].shape[-1]):
                raise Refused("cache dimensions disagree")
            return x[:2]
        if kind == "DYNAMIC_UPDATE_SLICE" and x[0] is None:
            axis = cache_axis(op, self.slots)
            if axis is None:
                raise Refused("DYNAMIC_UPDATE_SLICE does not identify the cache slot axis. Use a model with a known cache layout.")
            if not np.array_equal(x[2][:, axis], self.pos):
                raise Refused("nonconsecutive cache")
            return [np.moveaxis(x[1], axis + 1, 3)]
        if kind == "odml.sdpa_transposed":
            if (a.get("k_ts_idx", 2), a.get("v_ts_idx", 3)) != (2, 3):
                raise Refused("unfamiliar cache layout")
            return [self.attend(op, *x[:4], small)]
        if kind in ("odml.runtime_bmm", "BATCH_MATMUL") and op.inputs[1] in self.cache:
            if not a.get("is_global", True) or op.option(0, "?", False):
                raise Refused("unknown cache product")
            return [self.cache_product(op, x[0], x[1], shape, small)]
        if kind == "BATCH_MATMUL":
            left, right = (v.swapaxes(-1, -2) if op.option(i, "?", False) else v for i, v in enumerate(x))
            return [dot(left, right.swapaxes(-1, -2), 0 if self.wide else small, lanes(right.shape[-1]), fused=not self.coarse)]
        if op.body is not None:
            raise Refused("unknown composite")
        if kind in ("RESHAPE", "SQUEEZE", "EXPAND_DIMS"):
            return [x[0].reshape(shape)]
        if kind == "CAST":
            return [x[0].astype(NUMPY[op.outputs[0].type])]
        if kind == "TRANSPOSE":
            return [x[0].transpose(0, *(x[1] + 1))]
        if kind == "SLICE":
            return [simulate.cut(op, x[0], [0, *x[1]], [-1, *x[2]])]
        if kind in ("MEAN", "SUM", "REDUCE_MAX", "REDUCE_MIN", "REDUCE_ALL", "REDUCE_ANY"):
            x[1] = np.where(x[1] < 0, x[1], x[1] + 1)
            return [simulate.COPIED[kind](op, *x).reshape(shape)]
        if kind in ("PACK", "CONCATENATION"):
            axis = op.option(int(kind == "PACK"))
            if kind == "CONCATENATION":
                simulate.plain(op, 1)
            rows = [np.broadcast_to(y, (self.n, *t.shape)) for t, y in zip(op.inputs, x)]
            return [(np.stack if kind == "PACK" else np.concatenate)(rows, axis + (axis >= 0))]
        if kind in ("SPLIT", "SPLIT_V"):
            axis = int(x[-1 if kind == "SPLIT_V" else 0].item())
            return np.split(x[0] if kind == "SPLIT_V" else x[1], np.cumsum([t.shape[axis] for t in op.outputs[:-1]]), axis + (axis >= 0))
        if kind == "DIV" and x[0].dtype.kind == "f":
            simulate.plain(op)
            return [x[0] / x[1]]
        if kind == "GATHER" and not op.option(1):
            if x[0].shape == op.inputs[0].shape and not op.option(0):
                return [np.take(x[0], x[1], axis=0)]
            if x[1].shape == op.inputs[1].shape:
                axis = op.option(0)
                return [np.take(x[0], x[1], axis=axis + (axis >= 0))]
        if kind in ("PAD", "GATHER", "GATHER_ND", "BROADCAST_TO", "STRIDED_SLICE", "CUMSUM", "TILE", "DEPTHWISE_CONV_2D"):
            rows = (simulate.COPIED[kind](op, *(v[i] if v.shape != t.shape else v for t, v in zip(op.inputs, x))) for i in range(self.n))
            return [np.stack(list(rows))]
        if kind.startswith("custom operator") or kind in ("DYNAMIC_UPDATE_SLICE",):
            raise Refused("unknown state or experts")
        # Keep the token axis out of broadcasting, for example [1, H] added to [1, 1, H].
        if x:
            for i, (t, y) in enumerate(zip(op.inputs, x)):
                if y.shape != t.shape and len(t.shape) < len(shape) - 1:
                    x[i] = y.reshape(self.n, *(1,) * (len(shape) - y.ndim), *t.shape)
        result = simulate.COPIED[kind](op, *x)
        return [result.astype(NUMPY[op.outputs[0].type], copy=False).reshape(shape)]

    def history(self, key, s, new):
        rows = new[s, 0, :, 0]
        if self.pos[s.start]:
            rows = np.concatenate([self.saved.pop(key).astype("f4", copy=False), rows])
        if s.stop == self.n and self.more:
            self.saved[key] = rows.astype("f2" if key[1] else "f4")
        return rows.swapaxes(0, 1)

    def attend(self, op, q, k, v, mask, col):
        heads, width = k.shape[2], k.shape[-1]
        query = q.reshape(self.n, heads, -1, width)
        answer = np.empty_like(query)
        # Flash decode keeps its intermediates wide. The ordinary single-query kernel uses two products.
        mode = col if self.coarse or op.kind == SDPA else 0
        product = 0 if self.wide else mode
        probability = 0 if self.ablation == "softmax" else mode
        for s in self.ranges.values():
            keys, values = (self.history((op, col, i), s, y) for i, y in enumerate((k, v)))
            group = query[s].swapaxes(0, 1)
            size = keys.shape[1]
            scores = dot(group.reshape(heads, -1, width), keys, product, lanes(self.slots), fused=not self.coarse)
            scores = scores.reshape(*group.shape[:-1], size)
            m = mask[s, 0, ..., :size].swapaxes(0, 1)
            scores = np.where(m, scores, -10000. if mode else -1e30) if m.dtype == bool else scores + m
            p = softmax(half(scores) if product else scores, probability and self.coarse)
            rows = (half(p) if probability else p).reshape(heads, -1, size)
            out = dot(rows, values.swapaxes(1, 2), product, lanes(width), fused=not self.coarse)
            answer[s] = out.reshape(group.shape).swapaxes(0, 1)
        return answer.reshape(q.shape)

    def cache_product(self, op, x, cache, shape, col):
        if op.kind == "odml.runtime_bmm":
            is_src = op.attributes.get("is_src")
            if is_src is None:
                raise Refused("The cache product has no is_src flag. Use a model with a known cache layout.")
            keys = not is_src
        else:
            rhs = op.inputs[1]
            producer = self.cache[rhs]
            axis = 2 + producer.outputs.index(rhs) if producer.kind == "odml.cache_update" else cache_axis(producer, self.slots)
            if axis not in (2, 3):
                raise Refused("The cache product does not identify the cache slot axis. Use a model with a known cache layout.")
            keys = axis == (2 if op.option(1, "?", False) else 3)
        out = np.zeros((*shape[:-1], self.used) if op in self.compact else shape, "f4")
        for s in self.ranges.values():
            y = self.history((op, col), s, cache)
            heads, n, width = y.shape
            target = out[s, 0, ..., :n] if keys else out[s, 0]
            source = x[s, 0] if keys else x[s, 0, ..., :n]
            rows = source.swapaxes(0, 1).reshape(heads, -1, source.shape[-1])
            ans = dot(rows, y if keys else y.swapaxes(1, 2), 0 if self.wide else col, lanes(shape[-1]), fused=not self.coarse)
            target[:] = ans.reshape(target.swapaxes(0, 1).shape).swapaxes(0, 1)
            if keys:
                for i, pos in enumerate(self.pos[s]):
                    target[i, ..., pos + 1:] = 0
        return out

    def state(self, op, x, col):
        a, out = op.attributes, []
        key = op, col
        conv = op.kind == "odml.short_conv_step"
        if x[1 if conv else 5] is not None or a.get("mode", 0) != 0:
            raise Refused("unknown state input")
        for s in self.ranges.values():
            old = self.saved.pop(key) if self.pos[s.start] else np.zeros(op.outputs[1].shape, "f4")
            if op.kind in DELTA:
                if not a.items() <= gated_delta.PLAIN.items():
                    raise Refused("unknown delta options")
                # Several internal time steps may belong to one input token.
                rows = []
                for i in range(s.start, s.stop):
                    count = x[6][i] if len(x) > 6 else None
                    y, old = gated_delta.custom_update(op, *(v[i] for v in x[:5]), old, count)
                    rows.append(y.astype("f4"))
                out.extend(rows)
            else:
                joined = x[0][s, 0].swapaxes(0, 1)
                if conv:
                    y, old = convolution(a, col, joined, old, *x[2:])
                else:
                    gates = x[1][s, 0].swapaxes(0, 1)
                    mask = x[6][s] if len(x) == 7 else np.ones(len(joined[0]), "f4")
                    y, old = gated_delta.kernel(a, joined, gates, *x[2:5], old, mask)
                out.append(y[0])
            if not np.isfinite(old).all():
                if not col:
                    self.fail("nonfinite recurrent state in 32 bits", np.nan)
                d = self.reports[col]
                d.setdefault("failure", self.overflow[col] or self.where | dict(reason="nonfinite recurrent state", value="nonfinite"))
                d["invalid"] = True
            if s.stop == self.n and self.more:
                self.saved[key] = old.copy()
        return np.concatenate(out).reshape(self.n, *op.outputs[0].shape), None


def convolution(a, col, joined, old, w, bias=0):
    length = a["conv_L_cache"]
    gated = a.get("is_gated", True)
    if gated:
        left, gate, right = np.split(joined, 3, -1)
        joined = left * right
    # The current tap still sees the unrounded product. Only saved taps cross a call boundary.
    rows = np.concatenate([old, half(joined) if col else joined], 1)
    y = sum((rows[:, j:j+joined.shape[1]] * w[:, j] for j in range(length-1)), bias)
    y += joined * w[:, -1]
    return (y * gate if gated else reference.ACTIVATIONS["silu"](y)), rows[:, 1-length:]


def rotate(kind, a, small, x, positions, *gains):
    if kind == "odml.qkv_norm_rope":
        if a.get("has_v_norm"):
            raise Refused("norm on v")
        h, j, width = a["num_heads"], a["num_kv_heads"], a["head_dim"]
        q, k, v = np.split(x.reshape(len(x), 1, -1, 1, width), [h, h + j], 2)
        rows = [reference.norm(y, gain, a["epsilon"]) for y, gain in zip((q, k), gains)]
    else:
        rows = [x]
    n = x.shape[-1] // 2 if not gains else width // 2
    first = a.get("min_timescale", 1.)
    scale = first * (a["max_timescale"] / first) ** (np.arange(n) / n)
    angles = positions.reshape(len(x), 1, 1, 1, 1).astype("f4") / scale.astype("f4")
    angles[..., int(n * a.get("proportion", 1.)):] = 0
    cos, sin = np.cos(angles), np.sin(angles)
    if small:
        cos, sin = half(cos), half(sin)
        result = []
        for y in rows:
            left, right = np.split(half(y), 2, -1)
            result.append(np.concatenate([half(left*cos) - half(right*sin), half(right*cos) + half(left*sin)], -1))
        return result + ([v] if gains else [])
    return [reference.turn(y, cos, sin) for y in rows] + ([v] if gains else [])


def experts(walk, op, inputs, weight):
    """Expand only selected experts. Routing may choose a different set in each column."""
    from .sixteen_product import project

    h, f, k, n = moe.options(op.attributes)
    x, weights, ids = (np.stack(group) for group in inputs)
    ids = ids.reshape(3, -1)
    if ids.dtype.kind != "i" or ids.min() < 0 or ids.max() >= n or ids.shape[1] != x[0].size // h * k:
        raise Refused("invalid expert indices")
    router = walk.routers[op]
    routed = k - (n - router.n)
    if np.any(ids.reshape(-1, k)[:, :routed] >= router.real):
        raise Refused("invalid routed expert indices")
    factors = op.inputs[9].values().reshape(n).astype("f4")
    tables = []
    bits = int(op.attributes["weight_type"][3:])
    for i, rows, width in [(3, f, h), (5, f, h), (7, h, f)]:
        codes, scales = op.inputs[i:i+2]
        if codes.shape != (rows, n, 1, width) or codes.type != f"INT{bits}":
            raise Refused("invalid expert matrix")
        at, size, _ = codes.place
        raw = np.frombuffer(codes.model.source.read(at, size), "u1")
        tables.append((raw.reshape(rows, n, width*bits//8), scales.values().reshape(rows, n, -1), width))
    results = np.empty((3, ids.shape[1], h), "f4")
    for e in np.unique(ids):
        selected = [np.flatnonzero(row == e) for row in ids]
        tokens = np.zeros((3, max(map(len, selected)), h), "f4")
        for i, indices in enumerate(selected):
            tokens[i, :len(indices)] = x[i].reshape(-1, h)[indices // k]

        def product(at, data):
            codes, scales, width = tables[at]
            matrix = weight.expert(walk, codes[:, e], scales[:, e], width, bits)
            return project(data, matrix, walk.pool, walk.coarse)

        gate, up = product(0, tokens), product(1, tokens)
        act = op.attributes["activation"]
        hidden = reference.ACTIVATIONS[act](gate).astype("f4")
        if act == "silu":
            hidden[1:] = gate[1:] * half(sigmoid(gate[1:], walk.coarse))
        hidden[1:] = half(hidden[1:])
        hidden *= up
        hidden[1:] = half(hidden[1:])
        down = product(2, hidden)
        for i, indices in enumerate(selected):
            results[i, indices] = down[i, :len(indices)]
    gain = np.stack([factors[ids[0]], half(factors[ids[1]]), half(factors[ids[2]])])
    scaled = results * (weights.reshape(ids.shape) * gain)[..., None]
    return scaled.reshape(*x.shape[:-1], k, h).sum(-2)

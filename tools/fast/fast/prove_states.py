"""State memory in a draft proof. A GPU binds only the second result of a state operator."""
import numpy as np

from . import gated_delta, short_conv
from .errors import Differs, Refused


class Memory:
    def __init__(self, caches, looped=False):
        self.values = {}
        for name, x in caches.items():
            if not name.startswith(("kv_cache_k_", "kv_cache_v_")):
                x.fill(np.nan)
        self.kernels = {gated_delta.NAME: self.step, short_conv.NAME: self.step}
        if looped:
            self.kernels["gated_delta_update"] = self.step

    def check(self, signature):
        """Even a read whose result never reaches a score is illegal."""
        states = {x for name, x in signature.inputs.items() if name.startswith("kv_cache_") and not name.startswith(("kv_cache_k_", "kv_cache_v_"))}
        used = set()
        for op in signature.graph.operators:
            for i, x in enumerate(op.inputs):
                if x in states:
                    if op.kind not in self.kernels or i != (1 if op.kind == short_conv.NAME else 5):
                        raise Refused(f"{op.kind} reads the unbound state input {x.name}.")
                    result = op.outputs[1]
                    scratch = any(t is result and name.startswith("w_prime_") for name, t in signature.outputs.items())
                    if result.name in used or not scratch and signature.outputs.get(x.name) is not result:
                        raise Refused(f"The state {x.name} has no unique owner in {signature.name}.")
                    used.add(result.name)

    def step(self, op, inputs):
        i = 1 if op.kind == short_conv.NAME else 5
        result = op.outputs[1]
        if not np.isnan(inputs[i]).all():
            raise Refused(f"The state input of {op.kind} was bound to memory.")
        if result.name not in self.values:
            scratch = result.name.startswith("out_w_prime_")
            self.values[result.name] = np.full(result.shape, 1000.0 if scratch else 0.0, dtype=inputs[i].dtype)
        inputs[i] = self.values[result.name]
        if op.kind == "gated_delta_update":
            y, new = gated_delta.custom_update(op, *inputs)
        elif i == 1:
            kinds, _ = short_conv.sizes(short_conv.attributes(op.attributes), op.inputs, op.outputs)
            y, new = short_conv.kernel(op.attributes, **dict(zip(kinds, inputs)))
        else:
            y, new = gated_delta.kernel(op.attributes, *inputs)
        self.values[result.name] = new
        return y, new


def look_shapes(c):
    from .look_ahead import COLUMNS
    from .read_hf import shapes

    parts = {name[2:]: shape if len(shape) == 2 else (1, *shape) for name, shape in shapes(c).items() if name.startswith("0.")}
    parts.update(dict.fromkeys(("e", "h", "h2", "back"), (c.hidden, c.hidden)))
    parts.update(channel_gate=(c.heads * c.head_dim, c.hidden), small_in=(COLUMNS, c.hidden), small_out=(c.vocab, COLUMNS))
    return {"look." + name: shape for name, shape in parts.items()}


class Pairs:
    """Rebuild the pairs from the plain reply, including the unknown successor at each prompt boundary."""

    def __init__(self, passes):
        self.p = passes
        self.following = []

    def watch(self, graph):
        """Find both score vectors and the indices actually sent to the lookup."""
        from .look_ahead import GROUPS

        watch = {}
        for op in graph.operators:
            if op.kind == "FULLY_CONNECTED" and op.inputs[1].name == "weight:look.small_out":
                watch[op.outputs[0]] = "small scores"
            if op.kind == "EMBEDDING_LOOKUP" and op.inputs[0].shape == (GROUPS,):
                watch[op.inputs[0]] = "candidates"
            if op.kind == "BATCH_MATMUL" and op.outputs[0].shape == (1, 1, 1, GROUPS):
                watch[op.outputs[0]] = "true scores"
        return watch

    def compare(self, name, at, end, given, out):
        from .plain_look import choose, layer, pair
        from .reference import norm

        p = self.p
        c, d, weights = p.c, p.d, p.weights
        if name.startswith("prefill"):
            self.following[at:] = (given[1:] + given[-1:])[:end - at]
        else:
            self.following[at:] = [int(x.argmax()) for x in p.reply.scores[at:end]]
        states = norm(np.stack(p.reply.taps[:end]), weights("norm"), float(np.float32(c.norm_eps)), c.norm_groups, c.mean_by_sum)
        rows = pair(d, weights, weights("embed").take(np.array(self.following)), states)
        state, k, v = layer(d.config, weights, rows, last=True, state=d.state)
        for part, wanted in zip("kv", (k, v.swapaxes(1, 2))):
            made = out[f"kv_cache_{part}_{c.layers}"][0]
            made = made[:, :end] if part == "k" else made[:, :, :end]
            p.same(f"The {part} of the pairs", name, at, made, wanted)
        if name != "verify":
            return
        words = []
        for i in range(p.drafts):
            if i:
                more = pair(d, weights, weights("embed").take(np.array(words[-1:])), state, again=True)
                rows = np.concatenate([rows, more])
                state = layer(d.config, weights, rows, last=True, state=d.state)[0]
            scores, ids, true = choose(d, weights, state)
            for key, expected in (("small scores", scores), ("candidates", ids), ("true scores", true)):
                if len(out.get(key, ())) != p.drafts:
                    raise Refused(f"The graph does not compute the {key} for every draft.")
                made = out[key][i].ravel()
                if key == "candidates" and not np.array_equal(made, ids):
                    raise Differs(f"The candidates of draft {i + 1} at position {at} differ from those of the plain layer.", 1.0)
                p.same(f"The {key}", name, at, made, expected.ravel())
            words.append(ids[true.argmax()])
        p.words(at, out, np.array(words))

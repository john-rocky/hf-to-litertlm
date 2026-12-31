"""Dory with drafts. The position queue gives every visit the same accepted prefix."""
import numpy as np

from . import pass_graph
from .graph import BOOL, INT32, OP, tfl
from .late import LateDrafted, queues


class LoopedDrafted(LateDrafted):
    def build(self):
        self.complete(pass_graph.build(self.g.model, self.c, self.t, self))

    def write_cache(self, k, v, live, ks, vs):
        return pass_graph.cache(self.g, k, v, live, ks, vs, self.input_pos, drafted=True)

    def prepare(self, count, valid):
        """All visits see the same cut. Move today's rows right behind the accepted prefix."""
        g, t, w = self.g, self.t, self.drafts + 1
        self.names = iter(queues(self.c, self.drafter.config.layers))
        n = self.count(w)
        self.checking = self.kind == "verify"
        if self.checking and self.check == "pairs" and t > 2:
            self.masks = self.two_by_two(self.mask)
        self.end = n if self.checking else g.add(n, count if count is not None else g.integers([1]))
        # Convolution advances by the count. The matrix skips each zero in place.
        stop = self.end if valid is None else g.add(n, g.integers([t]))
        self.length = g.multiply(stop, g.integers([3]))
        # The unused tail can repeat the last token. Neither state takes it.
        places = g.integers(range(w + t))
        offset = g.subtract(g.integers([w]), n)
        after = g.op(OP.GREATER_EQUAL, [places, n], [w + t], BOOL)
        move = g.multiply(g.cast(after, INT32), offset)
        self.order = self.whole(OP.MINIMUM, [g.add(places, move), g.integers([w + t - 1])], [w + t])
        self.valid = None
        if valid is not None:
            mask = g.concat([g.constant(np.ones(w), [1, w]), valid], 1)
            self.valid = g.reshape(g.gather(mask, self.order, 1), [1, 1, w + t, 1])
        if self.checking:
            self.current = g.add(g.integers(range(3*t)), self.length)
            # Expand shared heads only for the one batched product. These
            # indices also skip the old rows and put the heads first.
            k = self.c.linear_keys
            rows = np.arange(4*t*k).reshape(t, k, 4).transpose(1, 0, 2)
            repeated = np.repeat(rows, self.c.linear_heads // k, axis=0)
            self.questions = g.add(g.integers(repeated.ravel()), g.multiply(n, g.integers([4*k])))
        else:
            self.reads = g.add(g.integers(range(2, 3*t, 3)), g.multiply(n, g.integers([3])))

    def delayed(self, part):
        g, w = self.g, self.drafts + 1
        old = self.exchange(part if self.checking else None, [1, w, g.shapes[part][-1]])
        return g.gather(g.concat([old, part], 1), self.order, 1)

    def state_layer(self, j, x, fc):
        g, c, p = self.g, self.c, f"{j}."
        cn, sn = c.states(j)
        history = self.port(cn, [1, 3, c.channels])
        matrix = self.port(sn, [1, c.linear_heads, c.linear_width, c.linear_value])
        rows = self.delayed(fc(x, "vkq"))
        u, self.outputs[cn] = pass_graph.convolution(g, rows, history, g.weight(p + "filter", [1, 4, c.channels]), self.end)
        inputs, kq = steps(g, c, p, u, self.delayed(fc(x, "ab")), self.valid)
        y, self.outputs[sn] = pass_graph.delta(g, [*inputs, matrix, self.length])
        if self.checking:
            y = self.ask(j, inputs, kq, matrix, self.outputs[sn])
        else:
            y = g.gather(y, self.reads, 2)
        if self.t > 1:
            y = g.transpose(y, [0, 2, 1, 3])
        return pass_graph.finish(g, c, x, p, fc, y)

    def ask(self, j, inputs, kq, matrix, committed):
        """Read the three keys and the last query together. Only read the *output*
        state. On GPU the input is unbound, also for the separate scratch matrix.
        As in late.py, evolve R = S(t) - cumulative_decay(t) * committed."""
        g, c, t = self.g, self.c, self.t
        h, d, w = c.linear_heads, c.linear_width, c.linear_value
        q, key, v, beta, decay = (g.gather(x, self.current, 2) for x in inputs)
        questions = g.reshape(g.gather(kq, self.questions, 1), [1, h, 4*t, d])
        answers = g.op(OP.BATCH_MATMUL, [questions, committed], [1, h, 4*t, w], options=tfl.BatchMatMulOptionsT())

        # Only the first write of each triple fades. Sum those logs through each token.
        sums = np.zeros((t, 3*t))
        sums[:, ::3] = np.tri(t)
        fade = g.each(OP.EXP, g.linear(decay, g.constant(sums, sums.shape)))
        answers = g.multiply(g.reshape(answers, [1, h, t, 4*w]), g.reshape(fade, [1, h, t, 1]))
        base = g.slice(answers, [0, 0, 0, 3*w], [1, h, t, w])
        change = g.slice(answers, [0]*4, [1, h, t, 3*w])
        adjusted = g.subtract(v, g.reshape(change, g.shapes[v]))

        # exp(-1000) is zero even in the proof. The other steps age R normally.
        reset = g.add(decay, g.constant([-1000] + [0]*(3*t-1), [1, 1, 3*t]))
        y, scratch = pass_graph.delta(g, [q, key, adjusted, beta, reset, matrix])
        self.result(f"w_prime_{j}", scratch)
        return g.add(base, g.gather(y, g.integers(range(2, 3*t, 3)), 2))


def steps(g, c, p, u, ab, valid):
    """Even decode can have several rows. Split and reorder keys with one
    gather per operand. Transpose the four gates together, before splitting."""
    t, h, k, d, w = g.shapes[u][1], c.linear_heads, c.linear_keys, c.linear_width, c.linear_value
    v = g.slice(u, [0, 0, 0], [1, t, 3*h*w])
    v = g.reshape(g.transpose(g.reshape(v, [1, t, h, 3*w]), [0, 2, 1, 3]), [1, h, 3*t, w])
    kq = g.slice(u, [0, 0, 3*h*w], [1, t, 4*k*d])
    kq = pass_graph.unit(g, g.reshape(kq, [1, 4*t*k, d]), d**-0.5, 1e-6/d)
    rows = np.arange(4*t*k).reshape(t, k, 4).transpose(1, 0, 2)
    key, q = [g.reshape(g.gather(kq, g.integers(rows[:, :, i:i+3].ravel()), 1), [1, k, 3*t, d]) for i in (0, 1)]
    ab = g.transpose(g.reshape(ab, [1, t, h, 4]), [0, 2, 1, 3])
    b = g.each(OP.LOGISTIC, g.slice(ab, [0, 0, 0, 1], [1, h, t, 3]))
    a = pass_graph.log_gate(g, g.slice(ab, [0]*4, [1, h, t, 1]))
    a = g.op(OP.MUL, [a, g.weight(p + "fade", [1, h, 1, 3])], [1, h, t, 3])
    if valid is not None:
        a, b = g.multiply(a, valid), g.multiply(b, valid)
    return [q, key, v, g.reshape(b, [1, h, 3*t]), g.reshape(a, [1, h, 3*t])], kq

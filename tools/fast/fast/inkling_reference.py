"""One text at a time. Each visit keeps two attention histories and four convolution histories."""
import numpy as np

from .expert_weights import Bank
from .proof_math import sigmoid
from .reference import norm


def softmax(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def residual(blocks, query, normalize=norm):
    """The learned queries see the completed blocks and the current partial sum."""
    x = normalize(np.stack(blocks, axis=1), 1., 1e-6)
    scores = query.reshape(-1, x.shape[-1]) @ x.transpose(0, 2, 1)
    return softmax(scores / x.shape[-1]**.5) @ x


def clip(x, threshold):
    return x * np.minimum(1., threshold / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6))


def cap(x, bound):
    return bound * np.tanh(x * (1 / bound))


def experts(c, weight, x):
    m = c.mixture
    probs = sigmoid(weight("expert_router").times(x))
    order = np.argsort(-(probs + weight("expert_bias").reshape(-1)), axis=-1, stable=True)[:, :m.chosen]
    share = np.take_along_axis(probs, order, axis=-1)
    share = share / (share.sum(axis=-1, keepdims=True) + 1e-20) * m.total

    def apply(part, rows):
        bank = weight("expert_" + part)
        if hasattr(bank, "project"):
            return bank.project(rows, order.ravel())
        out = np.empty((len(rows), bank.each[0]), rows.dtype)
        for e in np.unique(order):
            which = order.ravel() == e
            out[which] = rows[which] @ bank.expert(e).T
        return out

    rows = np.repeat(x, m.chosen, axis=0)
    gate, up = apply("gate", rows), apply("up", rows)
    hidden = cap(gate, c.gate_cap) * sigmoid(gate) * cap(up, c.up_cap)
    down = apply("down", hidden).reshape(len(x), m.chosen, c.hidden)
    return (share[..., None] * down).sum(axis=1)


class Decoder:
    def __init__(self, c, weight, *, keep_all=False, normalize=norm):
        self.c, self.weight, self.keep_all = c, weight, keep_all
        self.normalize = normalize
        self.position, self.cache = 0, {}

    def convolution(self, j, name, x, w, dynamic=None):
        key = j, name
        prior = self.cache.get(key, np.zeros((3, x.shape[-1]), x.dtype))
        rows = np.concatenate((prior, x))
        self.cache[key] = rows[-3:].copy()
        windows = np.lib.stride_tricks.sliding_window_view(rows, 4, axis=0)
        if dynamic is None:
            taps = w(name + "_filter").reshape(4, -1).T
            return (x + (windows * taps).sum(-1)) * 5**-.5
        # Dynamic taps count backwards. Only the dynamic part is common to a head.
        change = w(name + "_dynamic").times(dynamic).reshape(len(x), self.c.kv_heads, 1, 4)
        taps = w(name + "_static").reshape(4, -1).T.reshape(self.c.kv_heads, -1, 4) + change
        return (x + (windows[..., ::-1] * taps.reshape(windows.shape)).sum(-1)) * (1 / 3)

    def attention(self, j, w, local, x, key, value):
        c, t = self.c, len(x)
        pos = np.arange(self.position, self.position + t)
        q = w("q").times(x).reshape(t, c.heads, c.head_dim)
        rel = w("rel").times(x).reshape(t, c.heads, c.relative)
        q = clip(q * w("q_scale").reshape(q.shape[1:]), c.clip)
        rel = clip(rel * w("rel_scale").reshape(rel.shape[1:]), c.rel_clip)
        if not local:
            scale = 1 + c.alpha * np.log(np.maximum(1., (pos + 1).astype(x.dtype) / c.floor))
            q *= scale[:, None, None]
            rel *= scale[:, None, None]
        histories = []
        for name, states in zip("kv", (key, value)):
            y = self.convolution(j, name, w(name).times(states), w, None if local else states)
            y = y.reshape(t, c.kv_heads, c.head_dim)
            y = clip(y, c.clip) if name == "k" else self.normalize(y, 1., c.norm_eps)
            index = j, name + "_cache"
            if index in self.cache:
                y = np.concatenate([self.cache[index], y])
            self.cache[index] = y[-c.window:].copy() if local and not self.keep_all else y
            histories.append(np.repeat(y, c.heads // c.kv_heads, axis=1).transpose(1, 0, 2))
        keys, values = histories
        scores = (q * c.q_scale).transpose(1, 0, 2) @ keys.transpose(0, 2, 1)
        extent = c.window if local else c.extent
        profile = rel @ w("profile").reshape(c.relative, extent)
        distances = pos[:, None] - np.arange(pos[-1] + 1 - keys.shape[1], pos[-1] + 1)
        bias = np.take_along_axis(profile.transpose(1, 0, 2), distances.clip(0, extent - 1)[None], axis=-1)
        scores += np.where((distances >= 0) & (distances < extent), bias, 0.)
        scores[:, (distances < 0) | (local & (distances >= c.window))] = -np.inf
        sinks = w("sink").times(x).T[..., None]
        result = softmax(np.concatenate([scores, sinks], axis=-1))[..., :-1] @ values
        gated = result.transpose(1, 0, 2).reshape(t, -1) * sigmoid(w("gate_attn").times(x))
        return w("o").times(gated)

    def run(self, tokens, *, logits=True, tap=None):
        c, weight, norm = self.c, self.weight, self.normalize
        h = norm(weight("embed").take(np.asarray(tokens)), weight("embed_norm"), c.norm_eps)
        blocks, previous = [], None
        for j, i in enumerate(c.order):
            if j == c.first:
                base, initial = h, blocks.copy()
            elif i == c.first:
                previous = [*blocks[len(initial)+1:], h]
                h, blocks = base, initial.copy()

            def w(role):
                return weight(f"{i}.{role}")

            messages = None
            if previous is not None and i < c.end:
                query = weight("messages").reshape(-1, 4, c.hidden)[i - c.first]
                messages = residual(previous, query, norm)

            def mixed(name, x, index):
                if messages is None:
                    return x
                message = messages[:, index]
                pair = np.concatenate([norm(v, 1., c.norm_eps) for v in (x, message)], axis=-1)
                gate = w(name + "_down").times(pair)
                forget = np.tanh(w(name + "_forget").times(gate))
                gain = np.tanh(w(name + "_gain").times(gate))
                return (1 - forget) * x + gain * message

            local = i in c.window_layers
            inputs = residual([*blocks, h], w("attn_query"), norm) if i else h[:, None]
            qkv = []
            for index, name in enumerate("qkv"):
                x = mixed(name, inputs[:, 0 if local or not i else index], index)
                qkv.append(norm(x, w("in_norm" if local else name + "_norm"), c.norm_eps))
            out = self.attention(j, w, local, *qkv)
            out = self.convolution(j, "attn", out, w)
            if i % c.block == 0:
                blocks.append(h)
                h = out
            else:
                h = h + out
            x = residual([*blocks, h], w("mlp_query"), norm)[:, 0]
            x = norm(mixed("mlp", x, 3), w("post_norm"), c.norm_eps)
            h = h + self.convolution(j, "mlp", experts(c, w, x), w)
            if tap:
                tap(j, h)
        self.position += len(tokens)
        if logits or tap:
            x = residual([*blocks, h], weight("output_query"), norm)[:, 0]
            x = norm(x, weight("norm"), c.norm_eps)
            if tap:
                tap(len(c.order), x)
            if logits:
                return cap(weight("head").times(x), c.cap)


def original_decoder(original, pool, *, head=None):
    from .check_agreement import Matrix

    class Embedding:
        def take(self, ids):
            return np.concatenate([original.weights["embed"].rows(int(token), 1) for token in ids])

    values = {k: np.frombuffer(v.codes(0, 1), "<f4") for k, v in original.vectors.items()}
    for name, w in original.weights.items():
        values[name] = w if isinstance(w, Bank) else Matrix(name, w, pool, None)
    values["embed"] = Embedding()
    if head is not None:
        values["head"] = head
    return Decoder(original.config, values.__getitem__)


def replies(original, pool, prompts, limits, stops, suppressed):
    answers = []
    for ids, limit in zip(prompts, limits, strict=True):
        decoder = original_decoder(original, pool)
        for start in range(0, len(ids)-1, 32):
            decoder.run(ids[start:min(start+32, len(ids)-1)], logits=False)
        token, answer = ids[-1], []
        while len(answer) < limit:
            scores = decoder.run([token])[0]
            scores[suppressed] = -np.inf
            token = int(scores.argmax())
            answer.append(token)
            if token in stops:
                break
        answers.append((answer, len(answer) == limit))
    return answers

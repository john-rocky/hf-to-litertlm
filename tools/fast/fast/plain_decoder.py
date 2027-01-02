"""The reference decoder reading several independent texts in 32-bit floats."""
import numpy as np

from . import parallel, reference, sinks
from .check_agreement import Matrix
from .errors import Unusable
from .gated_delta import update

# Groups of two or more share this bound on retained keys, values and running states.
CACHE_BYTES = 256 << 20
GROUP = 32
PREFILL = 32  # tokens read at a time before any answer starts, to bound the attention scratch space


def sizes(c, length):
    if getattr(c, "inkling", False):
        k = c.kv_heads * c.head_dim
        rows = sum(min(length, c.window) if i in c.window_layers else length for i in c.order)
        return 4 * (2*k*rows + 3*len(c.order)*(2*k + 2*c.hidden))
    states = len(c.conv_layers)
    if c.linear_heads:
        running = (c.conv_length - 1) * c.channels + c.linear_heads * c.key_width * c.linear_value
    else:
        running = (c.conv_length - 1) * c.hidden
    attention = c.layers - states
    width = 1 if c.kv_scales else 4
    return width * 2 * attention * c.kv_heads * length * c.head_dim + 4 * states * running


def groups(c, lengths):
    """Consecutive ranges, with room for the longest text in each range."""
    free = parallel.available()
    bound = CACHE_BYTES
    if free is not None:
        need = sizes(c, max(lengths, default=0))
        if lengths and need > free:
            raise Unusable(f"The largest question needs {need} bytes for its cache. This machine has {free} bytes free.")
        bound = min(bound, free)
    first, longest = 0, 0
    for index, length in enumerate(lengths):
        if index > first and (index - first == GROUP or (index - first + 1) * sizes(c, max(length, longest)) > bound):
            yield first, index
            first, longest = index, 0
        longest = max(length, longest)
    if lengths:
        yield first, len(lengths)


class Decoder:
    """One reader of the weights across all the groups."""

    def __init__(self, original, pool, suppressed=None):
        self.suppressed = list(suppressed or ())
        self.c, self.embed = original.config, original.weights["embed"]
        if any(type(i) is not int or not 0 <= i < self.c.vocab for i in self.suppressed) or len(set(self.suppressed)) == self.c.vocab:
            raise Unusable("Check the suppressed token ids in generation_config.json against the vocabulary.")
        if getattr(self.c, "inkling", False):
            self.original, self.pool = original, pool
            self.suppressed = [i for i in self.suppressed if i < self.c.output]
            if len(set(self.suppressed)) == self.c.output:
                raise Unusable("Leave at least one output token unsuppressed.")
            return
        self.weights = {name: Matrix(name, weight, pool, None) for name, weight in original.weights.items()}
        self.weights.update({name: np.frombuffer(weight.codes(0, 1), "<f4") for name, weight in original.vectors.items()})
        for layer in self.c.expert_layers:
            from .check_products import expert_answer

            router = self.weights[f"{layer}.expert_router"]
            self.weights[f"{layer}.moe"] = lambda x, i=layer, r=router: expert_answer(original, i, x, r.times(x), pool)[0]

    def replies(self, prompts, limits, stops):
        """Decode greedily from logits. Reaching the budget counts as cut even on a stop token."""
        if getattr(self.c, "inkling", False):
            from .inkling_reference import replies
            return replies(self.original, self.pool, prompts, limits, stops, self.suppressed)
        batch = Batch(self, len(prompts), max(len(text) + limit for text, limit in zip(prompts, limits, strict=True)))
        replies = [[] for _ in prompts]
        cut = [False for _ in prompts]
        active = list(range(len(prompts)))
        pos = 0
        while active:
            before = min(len(prompts[i]) for i in active) - pos - 1
            if before > 0:
                count = min(before, PREFILL)
                batch.step(active, pos, [prompts[i][pos:pos + count] for i in active], [])
                pos += count
                continue
            tokens = [[prompts[i][pos] if pos < len(prompts[i]) else replies[i][-1]] for i in active]
            ready = [j for j, i in enumerate(active) if pos >= len(prompts[i]) - 1]
            scores = batch.step(active, pos, tokens, ready)
            if self.suppressed:
                scores = np.asarray(scores, dtype=np.float32)
                scores[:, self.suppressed] = -np.inf
            ended = set()
            for j, token in zip(ready, scores.argmax(axis=-1), strict=True):
                i = active[j]
                replies[i].append(int(token))
                # Count a stop at the limit like the released runtime counts it.
                cut[i] = len(replies[i]) == limits[i]
                if cut[i] or token in stops:
                    ended.add(i)
            active = [i for i in active if i not in ended]
            pos += 1
        return list(zip(replies, cut, strict=True))


class Batch:
    """Keys, values and states for a group. A step reads real tokens at the same position in every active text."""

    def __init__(self, decoder, count, length):
        self.c, self.decoder, self.count, self.length = decoder.c, decoder, count, length
        self.context, self.history = {}, {}

    def step(self, active, pos, tokens, read):
        self.active = slice(None) if len(active) == self.count else np.asarray(active)
        self.start, self.tokens = pos, len(tokens[0])
        self.end, self.read = pos + self.tokens, np.asarray(read, dtype=int) * self.tokens + self.tokens - 1
        positions = np.tile(np.arange(self.start, self.end), len(active))
        vectors = np.concatenate([self.decoder.embed.rows(token, 1) for row in tokens for token in row])
        steps = reference.decoder(self.c, self.decoder.weights.__getitem__, vectors, positions, None, None, None, None,
                                  attention=np.float32, batch=self)
        with np.errstate(over="ignore"):
            for scores in steps:
                pass
        return scores

    def attend(self, layer, q, k, v):
        c, first, end, tokens = self.c, self.start, self.end, self.tokens
        if c.kv_scales:
            from .kv_cache import codes
            k, v = (codes(x, step) for x, step in zip((k, v), c.kv_scales[layer]))
        if layer not in self.context:
            self.context[layer] = np.empty((self.count, 2, c.kv_heads, self.length, c.head_dim), "i1" if c.kv_scales else "f4")
        cache = self.context[layer]
        found = [y.reshape(c.kv_heads, -1, tokens, c.head_dim).swapaxes(0, 1) for y in (k, v)]
        cache[self.active, :, :, first:end, :] = np.stack(found, axis=1)
        near = layer in c.window_layers
        left = max(0, first - c.window + 1) if near else 0
        keys, values = (cache[self.active, i, :, left:end, :] for i in range(2))
        if c.kv_scales:
            keys, values = (x.astype("f4") * step for x, step in zip((keys, values), c.kv_scales[layer]))
        share = c.heads // c.kv_heads
        q = q.reshape(c.kv_heads, share, -1, tokens, c.head_dim).transpose(2, 0, 1, 3, 4)
        q = q.reshape(len(q), c.kv_heads, share * tokens, c.head_dim)
        places, past = np.arange(first, end)[:, None], np.arange(left, end)
        allowed = past <= places
        if near:
            allowed &= past > places - c.window
        scores = (q @ keys.swapaxes(-1, -2)).reshape(len(q), c.kv_heads, share, tokens, end - left)
        if c.alibi:
            scores += reference.alibi(c, past).reshape(c.kv_heads, share, 1, end - left)
        scores = np.where(allowed, scores, -np.inf)
        if c.sinks:
            scores = sinks.probabilities(scores, self.decoder.weights[f"{layer}.sinks"].reshape(c.kv_heads, share, 1, 1))
        else:
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
        y = scores.reshape(len(q), c.kv_heads, share * tokens, end - left) @ values
        return y.reshape(len(q), c.heads, tokens, c.head_dim).swapaxes(0, 1).reshape(c.heads, -1, c.head_dim)

    def state(self, layer, shape, matrix=()):
        if layer not in self.history:
            self.history[layer] = [np.zeros((self.count, *dims), "f4") for dims in (shape, matrix) if dims]
        return self.history[layer]

    def convolve(self, layer, x, weights):
        n = len(weights) - 1
        previous, = self.state(layer, (n, x.shape[-1]))
        rows = np.concatenate([previous[self.active], x.reshape(-1, self.tokens, x.shape[-1])], axis=-2)
        previous[self.active] = rows[:, -n:]
        y = np.stack([(weights * rows[:, i:i + n + 1]).sum(-2) for i in range(self.tokens)], axis=1)
        return y.reshape(x.shape)

    def linear(self, layer, x, name, epsilon):
        c, weight = self.c, self.decoder.weights.__getitem__
        n = c.conv_length - 1
        previous, matrix = self.state(layer, (n, c.channels), (c.linear_heads, c.key_width, c.linear_value))
        x = x.reshape(-1, self.tokens, x.shape[-1])
        rows, projected, inputs = reference.linear_parts(c, weight, x, name, previous[self.active], epsilon)
        flattened = [a.swapaxes(0, 1).reshape(self.tokens, len(x) * c.linear_heads, *a.shape[3:]) for a in inputs]
        y, end = update(*flattened, matrix[self.active].reshape(-1, c.key_width, c.linear_value))
        previous[self.active] = rows[:, -n:]
        matrix[self.active] = end.reshape(len(x), c.linear_heads, c.key_width, c.linear_value)
        y = y.reshape(self.tokens, len(x), c.linear_heads, c.linear_value).swapaxes(0, 1)
        return None, reference.linear_out(c, weight, name, y, projected, epsilon).reshape(len(x) * self.tokens, -1)


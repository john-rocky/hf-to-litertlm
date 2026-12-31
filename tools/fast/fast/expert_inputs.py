"""Answer all pieces of a text with one pass over a layer's experts. Round each expert by the tokens that chose it and by a sample of the whole text."""
import tempfile
from collections import deque
from copy import copy
from pathlib import Path

import numpy as np

from .errors import Refused, Unusable
from .expert_weights import Table, read_expert
from .grouped_experts import choice
from .quantize import LARGEST_COMMON_SCALE, LEAST_COMMON_SCALE, LEAST_BLOCK_SCALE
from .quantize import LARGEST_BLOCK_SCALE, block_scales, signed_codes
from .reference import ACTIVATIONS
from .squared_relu import SQUARE

DOUBT = 0.2  # fraction of the mean input energy added to the diagonal
PRIOR = 4096  # weight of the common sum, in tokens of the expert
SAMPLE = 2048  # at most this many evenly spaced tokens give the prior for down
LAYERS = 3  # at most this many layers of inputs on disk, including the one being read
PARTS = "gate", "up", "down"
RUN = 4096  # inputs of a popular expert that a worker takes at once


def correction(original, layer):
    if original.config.mixture.bias:
        name = f"{layer}.expert_bias"
        if name in original.vectors:
            return np.frombuffer(original.vectors[name].codes(0, 1), "<f4")
        return original.weights[name].rows(0, 1).ravel()


class Layer:
    """The piece boundaries, choices and inputs at the pause. Only the inputs and the lists of tokens have to wait for the rounding."""

    def __init__(self, original, layer, pieces, scratch):
        c = original.config
        self.mixture, self.activation = c.mixture, c.activation
        self.bias = correction(original, layer)
        parts = PARTS if self.mixture.gate else PARTS[1:]
        self.names = [f"{layer}.expert_{part}" for part in parts]
        self.banks = [original.weights[name] for name in self.names]
        self.ends = np.cumsum([0, *map(len, pieces)])
        shape = (self.ends[-1], self.mixture.chosen)
        self.order, self.shares = np.empty(shape, "i4"), np.empty(shape, "f4")
        self.path = Path(scratch) / f"inputs.{layer}" if scratch else None
        with self.path.open("w+b") if self.path else tempfile.TemporaryFile() as file:
            self.x = np.memmap(file, "f4", "w+", shape=(self.ends[-1], c.hidden))
        self.result = np.zeros(self.x.shape, "f4")

    def ask(self, piece, router, x):
        rows = slice(*self.ends[piece : piece + 2])
        self.x[rows] = x
        self.order[rows], self.shares[rows] = choice(router.times(x), self.mixture, self.bias)
        answer = self.result[rows]
        return lambda: answer

    def answer(self, pool, threads):
        """Read on the calling thread in checkpoint order. Bound the number of matrices waiting even for a pool with an eager map."""
        self.selected = []
        for e in range(self.mixture.experts):
            tokens, places = np.nonzero(self.order == e)
            self.selected.append((tokens, self.shares[tokens, places]))
        self.order = self.shares = None
        up, down = self.banks[-2:]
        active = {}
        act = ACTIVATIONS[self.activation]

        # Keep full tiles together. A short BLAS kernel can round the same dot product differently.
        size = max(24, RUN // 24 * 24)

        def runs(e):
            for start in range(0, len(self.selected[e][0]), size):
                yield slice(start, start + size)

        def front(job):
            e, w, other = job
            count = len(self.selected[e][0])
            if not count:
                return np.empty((0, len(w)), "f4")
            if count > size:
                out = np.empty((count, len(w)), "f4")
            for part in runs(e):
                x = self.x[self.selected[e][0][part]]
                g = act(x @ w.T)
                if other is not None:
                    g *= x @ other.T
                if count <= size:
                    return g
                out[part] = g
            return out

        def second(job):
            e, w, _ = job
            for part in runs(e):
                active[e][part] *= self.x[self.selected[e][0][part]] @ w.T

        def products(bank, work, other=None):
            jobs = ((e, bank.expert(e), other.expert(e) if other else None) for e in bank.order)
            return zip(bank.order, in_turn(pool, work, jobs, threads), strict=True)

        def jobs():
            for e in down.order:
                w = down.expert(e)
                g = active.pop(e)
                for part in runs(e):
                    yield e, part, g[part], w

        def behind(job):
            e, part, g, w = job
            y = g @ w.T
            y *= self.selected[e][1][part, None]
            return e, part.start, y

        # A fused tensor alternates gate and up. Separate banks can even have different orders.
        def location(bank, e):
            w = bank.weights[e]
            return w.path, w.offset

        if self.mixture.gate:
            gate = self.banks[0]
            paired = gate.order == up.order and all(location(gate, e) < location(up, e) < location(gate, following) for e, following in zip(gate.order, gate.order[1:]))
            active.update(products(gate, front, up if paired else None))
            if not paired:
                for _ in products(up, second):
                    pass
        else:
            active.update(products(up, front))
        # Down needs only the activations. Drop the input mapping before filling the answers.
        self.x = None
        # Usually the answers come in number order. A checkpoint in another order must give exactly the same sums.
        answers = in_turn(pool, behind, jobs(), threads)
        if down.order != sorted(down.order):
            answers = in_order(answers, self.path and self.path.parent)
        for e, start, values in answers:
            self.result[self.selected[e][0][start:start + len(values)]] += values
        self.result = None


def in_turn(pool, work, jobs, room):
    """The results in the order of the jobs. At most `room` jobs exist at once, done or not: a job holds the matrices of its expert."""
    waiting = deque()
    for job in jobs:
        waiting.append(pool.map(work, [job]))
        del job
        if len(waiting) == room:
            yield from waiting.popleft()
    while waiting:
        yield from waiting.popleft()


def in_order(answers, folder):
    """A reversed bank could leave all K answers to every token waiting for the first expert."""
    with tempfile.TemporaryFile(dir=folder) as file:
        saved = []
        for e, start, values in answers:
            saved.append((e, start, file.tell(), values.shape))
            values.tofile(file)
        for e, start, at, shape in sorted(saved):
            file.seek(at)
            yield e, start, np.fromfile(file, "f4", shape[0] * shape[1]).reshape(shape)


def mixed(own, common, shares):
    """Reuse the private sum. The common sum can belong to many workers."""
    mass = np.square(shares).sum()
    if not mass:
        return common
    energy = own.trace()
    if not energy:
        return own
    prior = common.trace()
    if not prior:
        return own / mass
    n, c = len(shares), energy / prior
    own *= n
    own /= mass
    own += PRIOR * (c / mass) * common
    own /= n + PRIOR
    return own


def statistics(x, common, gate, up, activation, tokens, shares):
    act = ACTIVATIONS[activation]

    def hidden(rows):
        if gate is None:
            return act(rows @ up.T)
        return act(rows @ gate.T) * (rows @ up.T)

    sample = slice(None) if len(x) <= SAMPLE else np.linspace(0, len(x) - 1, SAMPLE, dtype=np.intp)
    g = hidden(x[sample])
    prior = g.T @ g
    if not len(tokens):
        return common, prior
    same = len(x) <= SAMPLE and len(tokens) == len(x) and np.array_equal(tokens, np.arange(len(x)))
    # Even if every token chose this expert, only a short run has to fit in one worker.
    for start in range(0, len(tokens), RUN):
        part = slice(start, start + RUN)
        rows, scale = x[tokens[part]], shares[part, None]
        if not same or len(tokens) > RUN:
            g = hidden(rows)
        # Even for squared ReLU, use just the share. The derivative 2 relu(u) would need a separate sum for every row.
        rows *= scale
        g *= scale
        if start:
            own += rows.T @ rows
            down += g.T @ g
        else:
            own, down = rows.T @ rows, g.T @ g
    return mixed(own, common, shares), mixed(down, prior, shares)


def read(w):
    numbers = read_expert(w)
    if not np.isfinite(numbers).all():
        raise Unusable(f"{w.name} holds values that are not finite numbers.")
    return numbers


def factor(h, block, dual=False):
    from .by_inputs import Inputs

    return Inputs(h, block, DOUBT, half=True, minimum=LEAST_COMMON_SCALE if dual else LEAST_BLOCK_SCALE) if h.trace() else None


def pack(w, inputs, name, block, dual=False):
    from .by_inputs import round_rows

    if inputs is None:
        scale = block_scales(w, block, "error", LEAST_COMMON_SCALE if dual else LEAST_BLOCK_SCALE, half=True)
        packed = signed_codes(w, scale, 4, block)
    else:
        codes, scale = round_rows(w, inputs)
        packed = (codes[:, 0::2] & 15) | (codes[:, 1::2] << 4)
    if not np.isfinite(scale).all() or scale.max() > (LARGEST_COMMON_SCALE if dual else LARGEST_BLOCK_SCALE):
        raise Refused(f"{name} holds values too large for 16 bit scales. Use --bits 8.")
    return packed, scale.astype("<f2")


def inputs_for(path, common_path, shared, activation, block, gate, up, tokens, shares):
    width = up.shape[1]
    x = np.memmap(path, "f4", "r").reshape(-1, width)
    common = np.memmap(common_path, "f4", "r", shape=(width, width))
    front, behind = statistics(x, common, gate, up, activation, tokens, shares)
    del x
    if len(tokens):
        return factor(front, block, gate is None), behind
    # Workers share the large factor through the file. Each thread needs its own view.
    inputs = copy(shared)
    if inputs is not None:
        inputs.root = np.memmap(inputs.root, "f4", "r", shape=common.shape)
    return inputs, behind


def round_expert(job):
    weights, tokens, shares, path, common_path, shared, activation, block = job
    gate, up = map(read, weights[:2])
    inputs, behind = inputs_for(path, common_path, shared, activation, block, gate, up, tokens, shares)
    first, second = pack(gate, inputs, weights[0].name, block), pack(up, inputs, weights[1].name, block)
    del inputs, gate, up
    return first, second, pack(read(weights[2]), factor(behind, block), weights[2].name, block)


def round_up(job):
    weight, sums, block, tokens, shares, path, common_path, shared = job
    w = read(weight)
    inputs, behind = inputs_for(path, common_path, shared, "relu2", block, None, w, tokens, shares)
    behind.tofile(sums)
    del behind
    return SQUARE.split(*pack(w, inputs, weight.name, block, True))


def round_down(job):
    weight, sums, block = job
    width = weight.shape[1]
    behind = np.memmap(sums, "f4", "r", shape=(width, width))
    inputs = factor(behind, block)
    del behind
    return pack(read(weight), inputs, weight.name, block)


def arrays_for(bank, name, pieces, block, count, dual=False):
    """Leave the first N columns for the routed weights. Down is split only after rounding."""
    rows, width = bank.each
    stride = bank.experts + count
    codes = np.empty((rows * stride, width // 2), "i1")
    scales = np.empty((rows * stride, width // (block or width)), "<f2")
    arrays = {name + "_codes": codes, name + "_scales": scales}
    if dual:
        arrays[name.removesuffix("up") + "gate_scales"] = np.empty_like(scales)
    if count:
        down = name.endswith("_down")
        q, s = pieces[name.replace(".expert_", ".")][:2]
        for array, values in zip(arrays.values(), SQUARE.split(q, s) if dual else (q, s), strict=True):
            for j, piece in enumerate(np.split(values, count, axis=int(down))):
                array[bank.experts + j::stride] = piece
    return arrays, stride


def busiest_first(layer, bank):
    """Keep checkpoint order for equal loads. Each result still goes to its own slot."""
    return sorted(bank.order, key=lambda e: -len(layer.selected[e][0]))


def without_gate(layer, path, shared, block, pool, threads, file, pieces, tell):
    """Finish up before reading down. Only the sums for down have to wait between the two passes."""
    saved = {}
    # Send the locations through the pool. Each worker reads its own weights and sums.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        for name, bank, work in zip(layer.names, layer.banks, (round_up, round_down), strict=True):
            front = work is round_up
            order = busiest_first(layer, bank) if front else bank.order
            arrays, stride = arrays_for(bank, name, pieces, block, layer.mixture.inside, front)

            def jobs():
                for e in order:
                    job = bank.weights[e], Path(folder) / str(e), block
                    if front:
                        job += (*layer.selected[e], layer.path, path, shared)
                    yield job

            for done, (e, result) in enumerate(zip(order, in_turn(pool, work, jobs(), 2 * threads), strict=True), 1):
                tell(f"{'up' if front else 'down'}, {done} of {len(bank.order)} done")
                for data, part in zip(arrays.values(), result, strict=True):
                    data[e::stride] = part
            for index, (key, data) in enumerate(arrays.items()):
                saved[key] = bank, index, file.tell(), data.shape, data.dtype
                data.tofile(file)
            del arrays, data
    return saved


def rounded(layer, total, block, pool, threads, file, pieces=None, tell=lambda place: None):
    """Interleave the workers' results as they come, a bounded number at a time. Save both tables before starting another layer. `tell` hears how far the work is."""
    pieces = pieces or {}
    path = layer.path.with_name(layer.path.name + ".common")
    common = total.whole()
    total.half = None
    common.tofile(path)
    shared = None
    if any(not len(tokens) for tokens, _ in layer.selected):
        shared = factor(common, block, not layer.mixture.gate)
        if shared is not None:
            root = path.with_suffix(".root")
            shared.root.tofile(root)
            shared.root = root
    del common
    work = with_gate if layer.mixture.gate else without_gate
    saved = work(layer, path, shared, block, pool, threads, file, pieces, tell)
    if shared is not None:
        shared.root.unlink()
    path.unlink()
    layer.path.unlink()
    return saved


def with_gate(layer, path, shared, block, pool, threads, file, pieces, tell):
    arrays = []
    for name, bank in zip(layer.names, layer.banks, strict=True):
        pair, stride = arrays_for(bank, name, pieces, block, layer.mixture.inside)
        arrays.append(tuple(pair.values()))
    order = busiest_first(layer, layer.banks[0])
    jobs = (([b.weights[e] for b in layer.banks], *layer.selected[e], layer.path, path, shared, layer.activation, block) for e in order)
    for done, (e, result) in enumerate(zip(order, in_turn(pool, round_expert, jobs, 2 * threads), strict=True), 1):
        tell(f"{done} of {len(order)} done")
        for (codes, scales), (q, s) in zip(arrays, result, strict=True):
            codes[e::stride], scales[e::stride] = q, s
    saved = {}
    for name, bank, pair in zip(layer.names, layer.banks, arrays, strict=True):
        for index, (ending, data) in enumerate(zip(("_codes", "_scales"), pair)):
            saved[name + ending] = bank, index, file.tell(), data.shape, data.dtype
            data.tofile(file)
    return saved


def tables(saved, stored):
    cache = {}
    made = {}
    for name, (bank, index, at, shape, dtype) in saved.items():
        cache.setdefault(bank, [None, None, None])[index] = stored[at : at + shape[0] * shape[1] * dtype.itemsize].view(dtype).reshape(shape)
        bits = 16 if index else 4
        made[name] = Table(cache, bank, bits, shape[1] if index else bank.each[1], index, count=shape[0] // bank.each[0])
    return made

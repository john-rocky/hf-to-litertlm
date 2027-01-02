"""Range of the stored products with a fresh state for each token."""
from concurrent.futures import ThreadPoolExecutor
from heapq import nlargest
from math import isfinite, prod
from types import SimpleNamespace

import numpy as np

from . import sinks, tiles
from .check_model import Numbers
from .check_text import Vocabulary
from .errors import Refused
from .half_products import KIMI
from .precision import LARGEST
from .reference import decoder, linear_out, linear_parts

# Limit the extra work of an exhaustive pass. Always take the extreme tokens to the end.
WORK = 60_000_000_000


class Alone:
    """The attention of a first token reads only its own value. No square mask or cache."""

    def __init__(self, c, weight):
        self.c, self.weight = c, weight

    def attend(self, layer, q, k, v):
        repeat = len(q) // len(k)
        y = np.repeat(v, repeat, axis=0)
        if self.c.sinks:
            score = (q * np.repeat(k, repeat, axis=0)).sum(-1, keepdims=True)
            y *= sinks.probabilities(score, self.weight(f"{layer}.sinks").reshape(-1, 1, 1))
        return y

    def convolve(self, layer, rows, w):
        return rows * w[-1]

    def linear(self, layer, x, p, epsilon):
        _, projected, (q, k, v, take, _) = linear_parts(self.c, self.weight, x, p, None, epsilon)
        y = v * (take * (q * k).sum(-1))[..., None]
        return (), linear_out(self.c, self.weight, p, y, projected, epsilon)


def directions(numbers):
    """Bound the routed write in real arithmetic, irrespective of routing or previous layers.

    The normalized vector before the gain has length at most sqrt(hidden). Apply Cauchy
    to each gain-weighted gate and up row. Both activations have magnitude at most |gate|.
    Bound each output coordinate separately before combining nonnegative shares.
    """
    c = numbers.original.config
    m = c.mixture
    bounds, loud = {}, []
    if c.norms_behind or c.basis:
        return bounds, loud
    for layer, bank in numbers.experts.items():
        name = "in_norm" if c.blocks or c.side_by_side else "post_norm"
        gain = numbers(f"{layer}.{name}").astype("f8")
        # Account for the rounded reciprocal in models that take a sum first.
        group = c.hidden // c.norm_groups
        divisor = min(1., group * float(np.float32(1 / group))) if c.mean_by_sum else 1.
        unit = np.sqrt(c.hidden / divisor) * gain
        routed, dense = 0., 0.
        for e in range(m.experts + m.inside):
            norms = []
            for part in ("gate", "up"):
                matrix = bank[part].floats(e)
                norms.append(np.sqrt(np.einsum("ij,ij,j->i", matrix, matrix, unit**2, dtype="f8")))
                del matrix
            product = norms[0] * norms[1]
            down = np.abs(bank["down"].floats(e))
            peak = float((down @ product).max())
            if not isfinite(peak):
                peak = np.inf
            if not m.gate:
                peak *= m.square.weight
            if e < m.experts:
                routed = max(routed, peak)
            else:
                dense += peak
            # Find real embeddings aligned with the strongest returning channel.
            contribution = down.max(0) * product
            j = int(contribution.argmax())
            del down
            strength = float(contribution[j])
            if strength and (len(loud) < 8 or strength > loud[-1][0]):
                row = bank["gate"].floats(e, j, j + 1)[0] * gain
                loud.append((strength, layer, row / (np.linalg.norm(row) or 1.)))
                loud = nlargest(8, loud, key=lambda a: a[0])
        total = (m.total or m.chosen * m.share_scale) if m.shares == "sigmoid" else m.share_scale
        # Leave room for summation error in the double precision bound itself.
        margin = 1 + 8 * np.finfo(float).eps * (c.hidden + m.width + m.inside)
        bounds[layer] = (max(total, float(np.float32(total))) * routed + dense) * margin
        for table in bank.values():
            table.release(numbers.file)
    return bounds, [(layer, row) for _, layer, row in loud]


def stress(numbers, rows, bounds):
    """Try legal norm directions at unbounded layers. These need not be reachable."""
    c = numbers.original.config
    peaks = {}
    for layer in sorted({i for i, _ in rows if bounds[i] > LARGEST}):
        name = "in_norm" if c.blocks or c.side_by_side else "post_norm"
        gain = numbers(f"{layer}.{name}")
        inputs = np.stack([row for i, row in rows if i == layer])
        x = np.concatenate((inputs, -inputs)) * gain * np.sqrt(c.hidden)
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                peak = np.abs(numbers(f"{layer}.moe")(x.astype("f4"))).max()
        except Refused:
            # A synthetic input can fall outside the domain of the stored router.
            peak = np.inf
        peaks[layer] = float(peak) if np.isfinite(peak) else None
    return peaks


def candidates(read, n, width, vocabulary, rows):
    """Keep the largest norms, isolated coordinates and both signs of each direction."""
    step = tiles.current.get().rows(width)
    top = [[] for _ in range(2 + 2 * len(rows))]
    directions = np.asarray([row for _, row in rows], "f4")
    for start in range(0, n, step):
        x = read(start, min(n - start, step))
        norm = np.linalg.norm(x.astype("f8"), axis=1)
        values = [norm, np.abs(x).max(1) / np.maximum(norm, 1e-100)]
        if rows:
            scores = (x @ directions.T) / np.maximum(norm[:, None], 1e-100)
            values.extend(scores.T)
            values.extend(-scores.T)
        for i, v in enumerate(values):
            k = 32 if i < 2 else 2
            take = np.argsort(-v, kind="stable")[:k]
            top[i] = nlargest(k, top[i] + [(float(v[j]), -int(j + start)) for j in take])
    longest = nlargest(32, vocabulary.numbers, key=len)
    selected = dict(norm=[-j for _, j in top[0]], coordinate=[-j for _, j in top[1]],
                    aligned=[-j for part in top[2:] for _, j in part],
                    special=[*vocabulary.beginning, *sorted(set(vocabulary.special.values()))[:1024]],
                    longest=[vocabulary.numbers[word] for word in longest])
    return {key: sorted({i for i in ids if 0 <= i < n}) for key, ids in selected.items()}


def depth(original):
    """Number of complete layers within the vocabulary budget, excluding the head."""
    c = original.config
    costs = [0] * c.layers
    for name, w in original.weights.items():
        layer, _, role = name.rpartition(".")
        if layer.isdecimal() and int(layer) < c.layers:
            size = prod(w.shape)
            if role in ("expert_gate", "expert_up", "expert_down"):
                size = size // c.mixture.experts * c.mixture.chosen
            costs[int(layer)] += size
    work = 0
    for layer, cost in enumerate(costs):
        work += cost * c.vocab
        if work > WORK:
            return layer
    return c.layers


class Probe:
    def __init__(self, numbers, roles):
        self.numbers, self.roles = numbers, roles
        self.config = numbers.original.config
        self.peaks, self.worst = {}, None

    def record(self, name, values):
        rows = np.abs(values.reshape(len(self.ids), -1)).max(1)
        rows[~np.isfinite(rows)] = np.inf
        index = int(rows.argmax())
        value = float(rows[index])
        np.maximum(self.batch, rows, out=self.batch)
        self.peaks[name] = max(self.peaks.get(name, 0.), value)
        if self.worst is None or value > self.worst[0]:
            self.worst = value, name, int(self.ids[index])

    def __call__(self, name):
        part = self.numbers(name)
        layer, _, role = name.rpartition(".")
        if role == "moe" and self.roles != KIMI:
            def mixture(x):
                self.record(f"expert input of layer {layer}", x)
                result = part(x)
                self.record(f"sum of the experts of layer {layer}", result)
                return result
            return mixture
        if not layer or role not in self.roles:
            return part

        def times(x):
            self.record(name + " input", x)
            y = part.times(x)
            self.record(name, y)
            return y

        return SimpleNamespace(times=times)

    def run(self, ids, layers):
        self.ids = ids
        self.batch = np.zeros(len(ids))
        positions = np.zeros(len(ids), int)
        with np.errstate(over="ignore", invalid="ignore"):
            steps = decoder(self.config, self, self.numbers.vectors(ids), positions, None, None, None, None,
                            batch=Alone(self.config, self), history=lambda layer: None, layers=range(layers),
                            in_32_bits=True, attention=np.float32)
            for _ in steps:
                pass
        self.numbers.input, self.numbers.products = None, {}
        return self.batch


def examine(file, original, roles, threads):
    c = original.config
    with ThreadPoolExecutor(threads) as pool:
        numbers = Numbers(file, original, pool, None, cpu=False)
        bounds, rows = directions(numbers) if roles != KIMI else ({}, [])
        synthetic = stress(numbers, rows, bounds)
        vocabulary = Vocabulary(file)
        groups = candidates(original.weights["embed"].rows, c.vocab, c.hidden, vocabulary, rows)
        ids = np.array(sorted(set().union(*groups.values())), int)
        probe = Probe(numbers, roles)
        width = max(c.hidden, c.ffn, c.mixture.width if c.mixture else 0, getattr(c, "channels", 0))
        batch = max(1, min(2048, tiles.current.get().bytes // (4 * width)))
        through = depth(original)
        if len(ids) == c.vocab:
            through = c.layers
        observed = {}
        for start in range(0, len(ids), batch):
            part = ids[start:start + batch]
            observed.update(zip(part, probe.run(part, c.layers)))
        if through:
            for start in range(0, c.vocab, batch):
                part = np.arange(start, min(start + batch, c.vocab))
                part = part[~np.isin(part, ids)]
                if len(part):
                    probe.run(part, through)
        top, name, token = probe.worst
        finite = lambda x: float(x) if isfinite(x) else None
        return dict(vocabulary=c.vocab, all_through=through, layers=c.layers,
                    full=c.vocab if through == c.layers else len(ids),
                    special_total=len(set(vocabulary.special.values())), synthetic=synthetic,
                    bounds={i: finite(x) for i, x in bounds.items()},
                    below=sum(int(v <= LARGEST) for v in bounds.values()),
                    groups={key: dict(count=len(group), over=sum(int(observed[i] > LARGEST) for i in group))
                            for key, group in groups.items()},
                    token=token, product=name, largest=finite(top))

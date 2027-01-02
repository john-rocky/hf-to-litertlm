"""All experts of a layer in a few products on a device. The tokens of one expert stand together, so that 256 experts cost little more than one matrix."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from .optional_torch import torch

from .reference import ACTIVATIONS

RUN, THREADS = 4096, 8  # tokens in one set of products, and experts read from the disk at a time


def route(scores, mixture, bias):
    """Stable ties and the same normalization as grouped_experts.choice."""
    if mixture.experts != mixture.padded:
        scores = scores[:, :mixture.experts]
        scores = torch.where(torch.isfinite(scores), scores, -65504.)
    if mixture.minimum:
        probabilities = scores.softmax(1)
        order = torch.argsort(probabilities + bias.reshape(-1), descending=True, stable=True)[:, :mixture.chosen]
        top = probabilities.gather(1, order)
        return order, top / top.sum(1, keepdim=True).clamp_min(mixture.minimum)
    ranked = scores
    if mixture.shares == "sigmoid":
        scores = torch.sigmoid(scores)
        if mixture.bias:
            ranked = scores + bias
        elif not mixture.gate or mixture.total:
            ranked = scores
    order = torch.argsort(ranked, descending=True, stable=True)[:, :mixture.chosen]
    top = scores.gather(1, order)
    if mixture.shares == "sigmoid":
        if mixture.total:
            top = top / (top.sum(1, keepdim=True) + mixture.epsilon) * mixture.total
        elif mixture.share_scale != 1:
            top = top * mixture.share_scale
    elif mixture.shares == "all":
        top = scores.softmax(1).gather(1, order) * mixture.share_scale
    else:
        top = top.softmax(1)
    return order, top


def room(config, tokens):
    """The bytes of one run in 32 bits. No more than three times the pairs of a token and an expert have a place."""
    m = config.mixture
    return 4 * 3 * min(RUN, tokens) * m.chosen * 2 * (config.hidden + m.width) if m else 0


class Places:
    """Where each pair of a token and its expert stands: `run` places for every expert, then parts of `run` more for the popular ones."""

    def __init__(self, order, experts):
        flat = order.flatten()
        pairs, count = flat.argsort(stable=True), flat.bincount(minlength=experts)
        self.run = run = -(-len(flat) // (4 * experts)) * 8  # twice the average
        parts = (count - run).clamp_min(0).add(run - 1).div(run, rounding_mode="floor")
        self.who = torch.repeat_interleave(parts)  # the expert of each further part
        which = flat[pairs]
        rank = torch.arange(len(flat), device=flat.device) - (count.cumsum(0) - count)[which]
        self.at = torch.where(rank < run, which * run, (experts + (parts.cumsum(0) - parts)[which] - 1) * run) + rank
        self.token, self.place = pairs.div(order.shape[1], rounding_mode="floor"), pairs % order.shape[1]
        self.parts = experts + len(self.who)

    def spread(self, rows):
        return rows.new_zeros(self.parts * self.run, rows.shape[1]).index_copy(0, self.at, rows[self.token]).view(self.parts, self.run, -1)

    def product(self, x, weight):
        """[parts, run, width] times the matrix of each part's expert."""
        y = torch.bmm(x[: len(weight)], weight.mT)
        return torch.cat((y, torch.bmm(x[len(weight) :], weight[self.who].mT))) if len(self.who) else y

    def by_expert(self, x):
        """One row of numbers for every expert, laid beside its parts."""
        return torch.cat((x, x[self.who]))[:, None]


class Whole:
    """The author's experts in the number type of the products."""

    def __init__(self, numbers):
        self.numbers = numbers

    def times(self, x, places):
        return places.product(x, self.numbers)


class Packed:
    """A file's experts: one or two whole numbers a byte, and a scale for a row or a block. The whole numbers rest. A learned factor belongs to all scales of a row."""

    def __init__(self, codes, scales, bits=4):
        self.codes, self.scales, self.bits = codes, scales, bits  # [experts, rows, bytes], [experts, rows, blocks]
        self.gain = torch.zeros(scales.shape[:2], device=scales.device)

    def times(self, x, places):
        codes = self.codes.view(torch.int8)
        if self.bits == 4:
            codes = torch.stack(((self.codes << 4).view(torch.int8) >> 4, codes >> 4), -1)
        numbers = codes.view(*self.scales.shape, -1).to(x.dtype).mul_(self.scales[..., None].to(x.dtype)).flatten(2)
        del codes
        return places.product(x, numbers) * places.by_expert(self.gain.exp().to(x.dtype))


def answer(rows, order, shares, banks, experts, act, dtype=None):
    """The sum of what the chosen experts say to each row. `dtype`: the number type of the products."""
    done = []
    for x, o, share in zip(rows.split(RUN), order.split(RUN), shares.split(RUN)):
        places = Places(o, experts)
        y = places.spread(x.to(dtype or x.dtype))
        *gate, up, down = banks
        hidden = up.times(y, places)
        hidden = act(gate[0].times(y, places)) * hidden if gate else act(hidden)
        said = down.times(hidden, places).flatten(0, 1)[places.at].to(x.dtype) * share[places.token, places.place, None]
        done.append(torch.zeros_like(x).index_add(0, places.token, said))
    return torch.cat(done)


class Experts:
    """What the plain decoder asks for under the name `moe`. `banks`: gate where there is one, up, down."""

    def __init__(self, config, router, bias, banks, model):
        self.mixture, self.act = config.mixture, ACTIVATIONS[config.activation]
        self.router, self.bias, self.banks, self.model = router, bias, banks, model

    def __call__(self, x):
        rows = x.flatten(0, -2)
        order, shares = route(self.router.times(rows), self.mixture, self.bias)
        return answer(rows, order, shares, self.banks, self.mixture.experts, self.act, self.model.dtype).view(x.shape)


def numbers_of(bank, dtype, device):
    """The author's weights of all experts, [experts, rows, width]."""
    x = torch.empty((bank.experts, *bank.each), dtype=dtype, device=device)

    def read(e):
        x[e].copy_(torch.from_numpy(np.ascontiguousarray(bank.expert(e))))

    with torch.no_grad(), ThreadPoolExecutor(THREADS) as pool:
        for _ in pool.map(read, bank.order):
            pass
    return x


def tables_of(codes, scales, device, real):
    """The two constants of a file, [rows, experts, 1, width] and [rows, experts, 1, blocks], with the experts in front."""
    rows, experts = codes.tensor.shape[:2]
    raw = torch.from_numpy(np.frombuffer(codes.codes(0, codes.shape[0]), "u1").copy())
    scale = torch.from_numpy(np.asarray(scales.tensor.values(), "f4").copy())
    return Packed(*(x.view(rows, experts, -1)[:, :real].to(device).transpose(0, 1).contiguous() for x in (raw, scale)), codes.bits)

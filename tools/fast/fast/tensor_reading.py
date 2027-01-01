"""One layer of weights and sums on the device. Texts wait on the host between visits."""
import time
from dataclasses import replace

import numpy as np
from .optional_torch import torch

from . import expert_inputs, tensor_moe, text_inputs
from .errors import Unusable
from .reference import ACTIVATIONS, before_a_text, decoder
from .text_inputs import FIRST, LARGE


def median(size):
    """Average the two middle entries, omitting zeros only when the median vanishes."""
    n = size.shape[1]
    ordered = size.sort(1).values
    middle = (ordered[:, n // 2] + ordered[:, (n - 1) // 2]) * .5
    zeros = (size == 0).sum(1, keepdim=True)
    at = (zeros + n).clamp_max(2 * n - 1)
    other = (ordered.gather(1, at // 2) + ordered.gather(1, (at - 1) // 2)) * .5
    return torch.where(middle > 0, middle, other[:, 0])


class Sum:
    """Clipping is local to each piece. Only the products join their token axes."""

    def __init__(self, width, device):
        self.half = torch.zeros((width, width), device=device, dtype=torch.float32)
        self.first = []

    def add(self, x):
        size = x.square().mean(-1).sqrt()
        typical = median(size)
        present = size[:, 0] > 0
        unit = x[:, 0] / torch.where(present, size[:, 0], 1)[:, None]
        self.first.append((unit, present, typical))
        bound = LARGE * typical[:, None]
        factor = bound / torch.maximum(size[:, 1:], torch.where(bound > 0, bound, 1))
        rows = (x[:, 1:] * factor[..., None]).flatten(0, 1)
        self.half.addmm_(rows.T, rows)

    def finish(self):
        units, take, sizes = (torch.cat(parts) for parts in zip(*self.first))
        self.first.clear()
        if take.any():
            u = units[take]
            if (u - u[0]).abs().amax() > .05:
                raise Unusable("The first token has different input directions in two pieces of the text.")
            weight = float(np.square(sizes[take].cpu().numpy().astype("f8")).sum()) * FIRST
            self.half.addmm_(u[0, :, None], u[0, None, :], alpha=weight)
        return self

    def save(self, file, at):
        file.seek(at)
        for start in range(0, len(self.half), text_inputs.RUN):
            self.half[start:start+text_inputs.RUN, start:].contiguous().cpu().numpy().tofile(file)

    def whole(self):
        return self.half

    def diagonal(self):
        return self.half.diagonal()


class Product:
    def __init__(self, numbers, total, capture=None):
        self.capture = capture
        self.numbers, self.total = numbers, total

    def times(self, x):
        if self.capture:
            self.capture(x[0].detach())
        if self.total is not None:
            self.total.add(x.detach())
        return x @ self.numbers.T if self.numbers is not None else x[..., :0]


class Experts:
    """Keep the routed inputs until all pieces have chosen: on the device when it has room for so many tokens (`near`), else on the host."""

    def __init__(self, layer, weights):
        self.weights, self.layer = weights, layer
        self.mixture = weights.original.config.mixture
        self.names = [f"{layer}.expert_{p}" for p in expert_inputs.PARTS if p != "gate" or self.mixture.gate]
        self.banks = [weights.original.weights[name] for name in self.names]
        self.seen, self.x, self.end = [], None, 0

    def matrix(self, name, e):
        return self.weights.bank(name)[e]

    def __call__(self, x):
        m, p = self.mixture, f"{self.layer}."
        router = self.weights(p + "expert_router")
        bias = self.weights.vector(p + "expert_bias") if m.bias else None
        rows = x.flatten(0, 1)
        order, shares = tensor_moe.route(router.times(x).flatten(0, 1), m, bias)
        if self.weights.experts and self.weights.near:
            if self.x is None:
                self.x = rows.new_empty(self.weights.near, rows.shape[1])
            self.x[self.end : self.end + len(rows)] = rows
            self.end += len(rows)
            self.seen.append((order, shares))
        elif self.weights.experts:
            self.seen.append((order.cpu(), shares.cpu(), rows.cpu()))
        banks = [tensor_moe.Whole(self.weights.bank(name)) for name in self.names]
        return tensor_moe.answer(rows, order, shares, banks, m.experts, ACTIVATIONS[self.weights.original.config.activation]).view(x.shape)

    def finish(self):
        order, shares, *rows = (torch.cat(parts) for parts in zip(*self.seen))
        self.seen.clear()
        if rows:
            self.x, = rows
        flat = order.flatten()
        pairs, counts = flat.argsort(stable=True), flat.bincount(minlength=self.mixture.experts).tolist()
        tokens = pairs.div(order.shape[1], rounding_mode="floor")
        self.selected = list(zip(tokens.split(counts), shares.flatten()[pairs].split(counts)))


class Weights:
    def __init__(self, original, device, watch=False, experts=False, near=0):
        self.original, self.device, self.watch, self.experts, self.near = original, device, watch, experts, near
        self.groups, self.first = text_inputs.projection_groups(original)
        self.cache, self.sums = {}, {}

    def vector(self, name):
        if name not in self.cache:
            if name in self.original.vectors:
                x = np.frombuffer(self.original.vectors[name].codes(0, 1), "<f4").copy()
                self.cache[name] = torch.from_numpy(x).to(self.device)
            else:
                self.cache[name] = self.numbers(name).flatten()
        return self.cache[name]

    def numbers(self, name):
        if name not in self.cache:
            w = self.original.weights[name]
            self.cache[name] = torch.from_numpy(np.ascontiguousarray(w.rows(0, w.shape[0]))).to(self.device)
        return self.cache[name]

    def bank(self, name):
        """The matrices of all experts, [experts, rows, width]."""
        if name not in self.cache:
            self.cache[name] = tensor_moe.numbers_of(self.original.weights[name], torch.float32, self.device)
        return self.cache[name]

    def __call__(self, name):
        layer, _, role = name.rpartition(".")
        if role == "moe":
            if name not in self.cache:
                self.cache[name] = Experts(int(layer), self)
            return self.cache[name]
        if name in self.original.vectors:
            return self.vector(name)
        total = None
        if self.watch:
            if role in self.first or role == "up" and layer + ".gate" not in self.original.weights:
                total = self.groups[role]
            elif role == "expert_router" and self.experts:
                total = "experts"
        numbers = None if role == "head" and self.watch else self.numbers(name)
        if total:
            if total not in self.sums:
                self.sums[total] = Sum(self.original.weights[name].shape[1], self.device)
            total = self.sums[total]
        return Product(numbers, total, getattr(self, "capture", None) if role == "head" else None)


def forward(weights, h, layers=None, carry=None, behind=None, observe=None):
    """Full independent pieces, [pieces, tokens, hidden]. Return logits or the hidden state after the requested visits."""
    original, t = weights.original, h.shape[1]
    c = original.config
    if c.mixture and c.mixture.inside:
        c = replace(c, mixture=replace(c.mixture, inside=0))

    def history(layer):
        initial = before_a_text(c)(layer)
        zeros = lambda x: h.new_zeros((len(h), *x.shape))
        return tuple(map(zeros, initial)) if isinstance(initial, tuple) else zeros(initial)

    places = np.arange(t)
    for result in decoder(c, weights, h, places, places, np.tri(t, dtype="?"), None, None, history=history, layers=layers, carry=carry, behind=behind,
                          between_norm="between_norm" if "between_norm" in original.vectors else "norm", stored=False, observe=observe):
        pass
    return result


class Reading(text_inputs.Reading):
    """The same stream as Reading, with an optional callback at a completed visit."""

    def __init__(self, *args, device, start=0, state=None, completed=None, behind=None, near=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.device, self.start, self.state = device, start, state
        self.completed, self.behind, self.near = completed, behind, near

    def initial(self):
        table = self.original.weights["embed"]
        ids, inverse = np.unique(np.concatenate(self.pieces), return_inverse=True)
        rows = torch.empty((len(ids), table.shape[1]))
        for at in range(0, len(ids), 1024):
            part = ids[at:at+1024]
            rows[at:at+len(part)] = torch.from_numpy(table.rows(int(part[0]), int(part[-1]-part[0]+1))[part-part[0]])
        offsets = np.cumsum([0, *map(len, self.pieces)])
        return [{"h": rows[inverse[a:b]]} for a, b in zip(offsets, offsets[1:])]

    def advance(self, layer, indices, last):
        batch = [self.state[i] for i in indices]
        carry = {key: torch.stack([x[key] for x in batch]).to(self.device) for key in batch[0]}
        h = carry.pop("h")
        self.weights.capture = self.capture if last and indices[0] == 0 else None
        out = forward(self.weights, h, range(layer, layer + int(not last)), carry, observe=self.observe)
        if not last:
            if self.behind:
                self.behind(layer, indices, out)
            carry["h"] = out
            for key, x in carry.items():
                for state, row in zip(batch, x.cpu().unbind()):
                    state[key] = row

    def __iter__(self):
        c = self.original.config
        if self.state is None:
            self.state = self.initial()
        batches = {}
        for i, piece in enumerate(self.pieces):
            batches.setdefault(len(piece), []).append(i)
        for layer in range(self.start, c.layers + int(self.head)):
            last = layer == c.layers
            self.tell("reading the output matrix" if last else f"the original reads the text, layer {layer + 1} of {c.layers}")
            self.weights = Weights(self.original, self.device, watch=last or not self.head_only, experts=bool(self.scratch), near=self.near)
            began = time.monotonic()
            for group in batches.values():
                for i in range(0, len(group), self.together):
                    if self.unwanted.is_set():
                        return
                    self.advance(layer, group[i:i+self.together], last)
            self.forward_seconds += time.monotonic() - began
            for key, total in self.weights.sums.items():
                total.finish()
                if key == "experts":
                    experts = self.weights.cache[f"{layer}.moe"]
                    experts.finish()
                    self.counts.extend(len(tokens) for tokens, _ in experts.selected)
                    yield layer, key, (experts, total)
                    del experts
                else:
                    yield None if last else layer, key, total
                del total
            if self.completed:
                self.completed(layer, self)
            self.weights.cache.clear()
            self.weights.sums.clear()
        self.ended = time.monotonic()

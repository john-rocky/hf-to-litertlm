"""Run the stored router with known columns, including the last operation on each moe input."""
from dataclasses import replace

import numpy as np

from .check_file import TYPE, Refused
from .gate import Edges
from .grouped_experts import choice, with_dense
from .record import Mixture
from .simulate import random


def trial_scores(router, m):
    """Every expert at every rank, with a different distribution on each row."""
    n, k = m.experts, m.chosen
    if getattr(m, "groups", 1) > 1:
        from .expert_groups import trials
        scores, bias, _ = next(trials(m, n))
        return scores, bias[None, None]
    order = random(router + " choices", n).argsort()
    rows = np.arange(n)[:, None]
    chosen = order[(rows + np.arange(k)) % n]
    spread = 1 + rows / n
    if m.minimum:
        # Set the corrected order first. Subtract the same total correction from every row.
        correction = np.linspace(0., 1., n)
        p = np.full((n, n), 1.1)
        p[rows, chosen] = np.linspace(2.5, 1.5, k)
        p -= correction
        return np.log(p), correction[None, None] / p[0].sum()
    if m.bias:
        # Set the corrected probabilities first. Without the correction a
        # runner-up sometimes displaces the last of the chosen experts.
        correction = np.empty(n)
        correction[order] = np.arange(n) % 2 * .15
        prob = np.full((n, n), .35)
        prob[rows, chosen] = .45 + np.linspace(.4, 0., k) / spread
        prob -= correction
        return np.log(prob / (1 - prob)), correction[None, None]
    scores = np.full((n, n), -4.)
    scores[rows, chosen] = np.linspace(2., -2., k) * spread
    return scores, None


class Trial:
    """A single depth for check_run, from the shared norm to both inputs of moe."""

    def __init__(self, graph, sub, made, op, product):
        self.graph, self.sub = graph, sub
        self.source = Edges(made, graph, sub).source(op.inputs[0])
        self.ends = [*op.inputs[1:3], product.outputs[0]]
        wanted, steps = set(self.ends), []
        for step in reversed(sub.operators):
            if any(i != self.source and i in wanted for i in step.outputs):
                steps.append(step)
                wanted.update(step.inputs)
        self.operators = [steps[::-1]]
        self.weights = {}

    def needs(self, depth):
        return [self.source]

    def gives(self, depth):
        return self.ends

    def constant(self, sub, i):
        if i in self.weights:
            return self.weights[i].view("u1").ravel()
        return self.graph.stored(sub.tensors[i])

    @staticmethod
    def resized(shape):
        return list(shape)

    def runner(self):
        from .check_run import Interpreter, _Copy

        model = _Copy(self, 0)
        for tensor in model.model.subgraphs[0].tensors:
            if int(tensor.name[1:]) in self.weights:
                tensor.type, tensor.quantization = TYPE.FLOAT32, None
        # Every invocation has the same shape. Allocate the arena just once for decode.
        interpreter = Interpreter(model_content=model.serialize(), num_threads=1)
        interpreter.allocate_tensors()
        graph = model.model.subgraphs[0]
        source, = map(int, graph.inputs)
        shares, ids, scores = map(int, graph.outputs)

        def run(x):
            interpreter.set_tensor(source, x)
            interpreter.invoke()
            return interpreter.get_tensor(shares)[0], interpreter.get_tensor(ids)[0], interpreter.get_tensor(scores)

        return run


def prove(graph, sub, made, op, product, selection, attrs, up, mixture, layer):
    """Only the projection weights and optional ranking correction are stand-ins."""
    if product is None or selection.scores is None:
        raise Refused("the projection or selection is unknown")
    before = made.get(selection.uncorrected)
    n = int(selection.real)
    k = int(attrs["num_active_experts"] - up.inside)
    if mixture is None:
        how = "all" if selection.kind(before) == "SOFTMAX" else "chosen"
        if n != selection.n:
            shares = made[op.inputs[1]]
            if up.inside:
                shares = made[shares.inputs[0]]
            how = "chosen" if graph.name(shares) in ("DIV", "SOFTMAX") else "all"
        mixture = Mixture(n, k, int(attrs["hidden_dim"]), shares=how)
    m = replace(mixture, inside=up.inside)
    if (m.experts, m.chosen) != (n, k):
        raise Refused("the numbers of experts or choices differ from the reference")
    trial = Trial(graph, sub, made, op, product)
    h = int(attrs["model_dim"])
    tokens = int(np.prod(sub.tensors[trial.source].shape) // h)
    scores, bias = trial_scores(f"{layer}.expert_router", m)
    if m.epsilon == 1e-6:
        # A tiny sum distinguishes the extra term from ordinary normalization.
        # Separate the corrected ranks even when every sigmoid rounds to zero.
        bias = bias + np.arange(n) * (0.01 / n)
        scores = np.vstack((scores, np.full(n, -14.), np.full(n, -20.)))
    if m.direct:
        # In float32 a reciprocal can still pass every numerical check here.
        if any(graph.name(step) == "DIV" for step in trial.operators[0]):
            raise Refused("Use softmax for the direct shares to avoid overflow in half precision.")
        # Descending scores keep the same order if a small difference rounds to a tie.
        low = np.linspace(-12., -30., n)
        tiny = np.linspace(-72., -80., n)
        lowest = np.linspace(-78., -80., n)
        mixed = np.full(n, -16.)
        mixed[0] = 12.
        scores = np.vstack((scores, low, low - (low + 30.) / 2, tiny, lowest, mixed, np.roll(mixed, 1)))
    if bias is not None and (selection.correction is None or up.bias is None):
        raise Refused("the ranking correction is missing")

    def batches():
        for start in range(0, len(scores), h):
            yield scores[start:start + h], bias
        if m.minimum and k < n:
            # Give a losing expert almost all the mass. Only the denominator sees the floor.
            low = np.linspace(0., -1., n)
            low[-1] = max(4., np.log(k / m.minimum) + 1.)
            yield low[None], np.linspace(2., 1.5, n)[None, None] * (np.arange(n) != n - 1)
        # A tie must survive both the group cutoff and the final expert choice.
        yield np.zeros((1, n)), None if bias is None else np.zeros_like(bias)

    matrix = product.inputs[1]
    projections = [o.inputs[1] for o in trial.operators[0] if graph.name(o) == "FULLY_CONNECTED"]
    for i in projections:
        trial.weights[i] = np.zeros(sub.tensors[i].shape, "f4")
    for batch, correction in batches():
        if correction is not None:
            trial.weights[selection.correction] = correction.astype("f4").reshape(up.bias.shape)
        count = len(batch)
        trial.weights[matrix][:n, :count] = batch.T
        gate = np.linspace(-2., 2., count, dtype="f4")
        if selection.cut:
            trial.weights[matrix][m.padded, :count] = gate
        for i in projections:
            if i != matrix:
                trial.weights[i][0, :count] = gate
        run = trial.runner()
        for at in range(0, count, tokens):
            rows = np.arange(at, at + tokens) % count
            # Even a prompt longer than the matrix width must distinguish repeated columns.
            scale = 1 + (np.arange(tokens) // count) * (.05 / (1 + tokens // count))
            x = np.zeros((tokens, h), "f4")
            x[np.arange(tokens), rows] = scale
            shares, ids, projected = run(x.reshape(sub.tensors[trial.source].shape))
            raw = batch[rows] * scale[:, None]
            expected, wanted = choice(raw, m, correction, stored=True)
            if m.inside:
                expected, wanted = with_dense(expected, wanted, m, gate[rows] * scale if up.gated else None, physical=True)
            for what, different in (("numbers", ids != expected),
                                    ("shares", ~np.isclose(shares, wanted, rtol=2e-5, atol=1e-8))):
                if different.any():
                    expert = expected[tuple(np.argwhere(different)[0])]
                    raise Refused(f"the {what} differ for expert {expert}")
            # A common projection bias cancels in the softmax but changes the product.
            wrong = ~np.isclose(projected.reshape(tokens, -1)[:, :n], raw, rtol=2e-6, atol=1e-7)
            if wrong.any():
                raise Refused(f"the projected numbers differ for expert {np.argwhere(wrong)[0, 1]}")
    return m

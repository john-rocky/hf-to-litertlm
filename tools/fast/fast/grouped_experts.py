"""Evaluate the routed feed-forward part from one matrix at a time."""
from threading import local

import numpy as np

from .errors import Refused
from .reference import ACTIVATIONS


_kernel = local()


def _runtime(rows, correction, k):
    """Reuse the router operators across batch sizes on this thread."""
    if getattr(_kernel, "shape", None) != (rows.shape[1], k):
        from ai_edge_litert.interpreter import Interpreter

        from .graph import INT32, OP, Model, tfl

        model = Model()
        graph = model.graph("router")
        x = graph.tensor(list(rows.shape))
        bias = graph.tensor(list(correction.shape))
        scores = graph.each(OP.LOGISTIC, x)
        ranked = graph.add(scores, bias)
        count = graph.constant([k], [], INT32)
        graph.op(OP.TOPK_V2, [ranked, count], [len(rows), k], options=tfl.TopKV2OptionsT())
        ids = graph.tensor([len(rows), k], INT32)
        graph.sub.operators[-1].outputs.append(ids)
        model.signature(graph, {"x": x, "bias": bias}, {"scores": scores, "ids": ids})
        _kernel.run = Interpreter(model_content=model.serialize(), num_threads=1).get_signature_runner("router")
        _kernel.shape = rows.shape[1], k
    result = _kernel.run(x=rows, bias=correction)
    return result["scores"], result["ids"]


def _agree(scores, correction, ranked, order, actual):
    changed = (order != actual).any(axis=1)
    if changed.any():
        # Check both the experts taken and the ones displaced. Cancellation can
        # leave the sum many orders smaller than either term.
        values = ranked[changed].astype("f4", copy=False)
        rows = np.arange(len(values))[:, None]
        cutoff = order[changed, -1:]
        scale = np.maximum(np.maximum(abs(scores[changed]), abs(correction)), abs(values))
        swapped = np.zeros_like(values, dtype=bool)
        swapped[rows, order[changed]] = True
        swapped[rows, actual[changed]] ^= True
        error = 4 * (np.spacing(scale) + np.spacing(scale[rows, cutoff]))
        if not (abs(values - values[rows, cutoff])[swapped] <= error[swapped]).all():
            raise Refused("The router choices differ beyond rounding at the cutoff. Check the scores and corrections.")
    return changed


def choice(scores, mixture, bias=None, stored=False, *, exact=False):
    """The experts of each token, the best first, and their shares, both [tokens, chosen]."""
    logits = ranked = scores
    if mixture.shares == "sigmoid":
        with np.errstate(over="ignore"):
            scores = 1 / (1 + np.exp(-scores))
        if mixture.bias and bias is None:
            raise Refused("Give the router a correction for each expert.")
        if mixture.bias:
            ranked = scores + np.reshape(bias, -1)
        elif not mixture.gate or mixture.total:
            ranked = scores
    k = mixture.chosen
    order = np.argsort(-ranked, axis=-1, kind="stable")[:, :k]
    if stored and ranked is not logits and logits.dtype == np.float32 and k < logits.shape[1]:
        correction = np.asarray(bias, "f4").reshape(1, -1) if mixture.bias else np.zeros((1, logits.shape[1]), "f4")
        runtime, actual = _runtime(logits, correction, k)
        changed = _agree(scores, correction, ranked, order, actual)
        scores[changed], order[changed] = runtime[changed], actual[changed]
    return order, fractions(scores, order, mixture, stored, exact)


def fixed_shares(logits, order, mixture, bias, exact):
    """Use the same router arithmetic in both readings. Only the first reading decides the indices."""
    if exact:
        picked, shares = choice(logits, mixture, bias, stored=True, exact=True)
    else:
        picked, shares = choice(logits, mixture, bias, stored=True)
    changed = (picked != order).any(axis=1)
    if changed.any():
        scores = logits[changed]
        if mixture.shares == "sigmoid":
            with np.errstate(over="ignore"):
                scores = 1 / (1 + np.exp(-scores))
        shares[changed] = fractions(scores, order[changed], mixture, True, exact)
    return shares


def fractions(scores, order, mixture, stored, exact):
    """Shares for fixed expert indices. Sigmoid scores already include the sigmoid."""
    top = np.take_along_axis(scores, order, axis=-1)
    if mixture.shares == "sigmoid":
        shares = top
        if mixture.total:
            if stored and not exact and not mixture.gate:
                top = np.maximum(top, 2**-14)
            total = float(np.float32(mixture.total)) if stored else mixture.total
            shares = top / (top.sum(axis=-1, keepdims=True) + 1e-20) * total
    else:
        whole = scores if mixture.shares == "all" else top
        largest = whole.max(axis=-1, keepdims=True)
        shares = np.exp(top - largest) / np.exp(whole - largest).sum(axis=-1, keepdims=True)
    return shares


def with_dense(order, shares, mixture, gate):
    """All pieces have the same share, independent of how many pieces there are."""
    shape = len(order), mixture.inside
    ids = np.broadcast_to(mixture.experts + np.arange(mixture.inside), shape)
    extra = np.ones(shape, shares.dtype)
    if gate is not None:
        extra /= 1 + np.exp(-np.reshape(gate, (-1, 1)))
    return np.concatenate((order, ids), axis=1), np.concatenate((shares, extra), axis=1)


def grouped(x, scores, mixture, activation, matrix, pool, bias=None, stored=False, shared_gate=None, *, exact=False, remember=None):
    """matrix(part, expert) gives one expert's matrix in output-row order."""
    order, shares = choice(scores, mixture, bias, stored, exact=True) if exact else choice(scores, mixture, bias, stored)
    if remember is not None:
        remember(order)
    if mixture.inside:
        order, shares = with_dense(order, shares, mixture, shared_gate)

    def selected(expert):
        tokens, places = np.nonzero(order == expert)
        inputs = x[tokens]
        up = inputs @ matrix("up", expert).T
        if mixture.gate:
            hidden = activation(inputs @ matrix("gate", expert).T) * up
        elif stored:
            # A file approximates squared ReLU with the two scales of up. The original has only one projection.
            hidden = ACTIVATIONS["gelu_tanh"](inputs @ matrix("gate", expert).T) * up * mixture.square.weight
        else:
            hidden = activation(up)
        return tokens, (hidden @ matrix("down", expert).T) * shares[tokens, places, None]

    result = np.zeros_like(x)
    for tokens, values in pool.map(selected, np.unique(order)):
        result[tokens] += values
    return result

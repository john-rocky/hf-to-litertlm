"""Reuse the language model's expert banks and its choice of router."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from . import grouped_experts, moe_layer
from .errors import Differs
from .moe import MOE, unpack
from .reading import numbers_of
from .record import Mixture
from .reference import ACTIVATIONS


def mixture(part, routing):
    """Recover the rule from decode. The correction affects only the ranking."""
    attrs = part.moe.attributes
    if routing and routing.minimum:
        return replace(routing, bits=int(attrs["weight_type"][3:]), block=part.block, inside=part.inside)
    last, factor = part.scale()
    before = part.makers.get(part.choice.uncorrected)
    bias = "bias" in part.weights
    gate = "gate_codes" in part.weights
    sigmoid = bias or any(op and op.kind == "LOGISTIC" for op in (before, last))
    shares = "sigmoid" if sigmoid else "all" if before and before.kind == "SOFTMAX" else "chosen"
    epsilon = routing.epsilon if routing else 1e-20 if bias else 0.
    if part.choice.real != part.n:
        shares = "chosen" if last.kind in ("DIV", "SOFTMAX") else "all"
    return Mixture(part.choice.real, attrs["num_active_experts"] - part.inside, attrs["hidden_dim"], shares,
                   int(attrs["weight_type"][3:]), part.block, gate, bias, factor or 0., part.inside, epsilon=epsilon)


def routed(call, layer, x):
    """Build the same router at the width of this call. Keep the original row scales."""
    experts = call.banks
    part = experts.parts["decode"][layer]
    c = call.c
    try:
        m = c.mixture if c.blocks else mixture(part, experts.routing)
        call.c = c if c.blocks else replace(c, mixture=m, shared_layers=c.expert_layers if m.inside else c.shared_layers,
                         shared_width=m.width * m.inside if m.inside else c.shared_width)
        if part.weights["router"].type == "INT8":
            return part.short(experts.tables, call, layer, x)
        return moe_layer.write(call, layer, x)
    finally:
        call.c = c


def table(t):
    """A view of the packed codes or scales. Never expand an entire bank."""
    at, size, _ = t.place
    dtype = {"INT4": "i1", "INT8": "i1", "FLOAT16": "<f2", "FLOAT32": "<f4"}[t.type]
    return np.frombuffer(t.model.source.read(at, size), dtype).reshape(*t.shape[:-1], -1)


def reader(old, weight, pool=None):
    """The plain decoder reads only the experts selected for the sample."""
    if not getattr(old, "experts", None):
        return weight
    parts = old.experts.parts["decode"]
    each = pool or SimpleNamespace(map=map)

    def answer(layer, x):
        part = parts[layer]
        m = mixture(part, old.experts.routing)
        matrix = old.matrices[f"{layer}.expert_router"]
        scores = x @ numbers_of(matrix, 0, m.experts).T
        bias = part.weights["bias"].values() if m.bias else None
        gate = read(f"{layer}.shared_gate").times(x) if part.inside and layer in old.config.gated_shared else None
        banks = list(map(table, part.moe.inputs[3:9]))

        def rows(role, i):
            start = 2 * ("gate", "up", "down").index(role)
            if i >= m.experts:
                i += m.padded - m.experts
            return unpack(*banks[start:start + 2], i, np.empty(m.width, x.dtype) if start == 4 else x)

        return grouped_experts.grouped(x, scores, m, ACTIVATIONS[old.config.activation], rows, each,
                                       bias=bias, stored=True, shared_gate=gate)

    def read(name):
        layer, _, role = name.partition(".")
        if role == "moe":
            return lambda x: answer(int(layer), x)
        if role == "shared_gate":
            part = parts[int(layer)]
            matrix = old.matrices[layer + (".expert_router" if part.with_gate else ".shared_gate")]
            gate = numbers_of(matrix, part.n if part.with_gate else 0, 1)
            return SimpleNamespace(times=lambda x: x @ gate.T)
        return weight(name)

    return read


def choices(model, config, weights):
    """Give each verifier row different winners. Compare the inputs of moe with single calls.

    Return the fixed widths to keep when shortening the cache.
    The factor on all shares may stand in front of moe in one graph and in its last input in the other, so the products are compared."""
    from .check_choice import routed as selection
    from .graph import WEIGHT
    from .plain_experts import Columns, trials
    from .prove_new import stand_in_by_name
    from .simulate import run

    def routers(name):
        graph = model.signature(name).graph
        makers = {t: op for op in graph.operators for t in op.outputs}
        for at, op in enumerate(graph.operators):
            if op.kind != MOE or op.inputs[3].name.startswith(WEIGHT + "look."):
                continue
            x, shares, ids = op.inputs[:3]
            if x.type == "FLOAT16":
                x = makers[x].inputs[0]
            needed, steps = {shares, ids}, []
            for step in reversed(graph.operators[:at]):
                if needed.intersection(step.outputs):
                    steps.append(step)
                    needed.update(t for t in step.inputs if t is not x)
            top = next((step for step in steps if step.kind == "TOPK_V2"), None)
            factors = op.inputs[-1].values().reshape(-1).astype("f8")
            choice = selection(makers, op)
            widths.update((choice.real, choice.n, len(factors), op.attributes["hidden_dim"], ids.shape[-1]))
            yield SimpleNamespace(top=top, real=choice.real, inputs=[x], outputs=[shares, ids],
                                  operators=steps[::-1], model=model, made=graph.made, factors=factors)

    stand_in = stand_in_by_name(weights)
    widths = set()
    layers = config.expert_layers
    single, batch = list(routers("decode")), list(routers("verify"))
    if len(single) != len(layers) or len(batch) != len(layers):
        raise Differs("The number of expert layers differs between decode and verify.", 1.)
    for layer, one, many in zip(layers, single, batch):
        prefix = WEIGHT + f"{layer}.expert_"
        matrix = next((t for op in many.operators for t in op.inputs if t and t.name == prefix + "router"), None)
        if matrix is None or many.top is None:
            raise Differs(f"The expert choice of layer {layer} is missing in verify.", 1.)
        _, w, slots = many.top.inputs[0].shape
        n = many.real
        if n != one.real or config.mixture and n != config.mixture.experts:
            raise Differs(f"The expert counts of layer {layer} disagree.", 1.)
        k, h = many.top.outputs[1].shape[-1], matrix.shape[1]
        widths.update((slots, matrix.shape[0], k))
        bias = any(t and t.name == prefix + "bias" for op in many.operators for t in op.inputs)
        corrected = bias and any(op.kind == "SOFTMAX" and op.at < many.top.at for op in many.operators)
        scores, correction, expected = next(trials(prefix, n, k, bias, w, softmax=corrected))
        if matrix.shape[0] != n:
            scores = np.pad(scores, ((0, 0), (0, matrix.shape[0] - n)))
        x = np.eye(w, h)[None]
        rows = x[0].argmax(-1) % len(scores)
        columns = Columns(scores[rows], h)

        def probe(t):
            if t.name == prefix + "router":
                return columns
            if t.name == prefix + "bias":
                return correction.reshape(t.shape)
            return stand_in(t)

        shares, ids = run(many, [x], probe)
        singles = [run(one, [x[:, i:i+1]], probe) for i in range(w)]
        wanted, chosen = (np.concatenate(values, 1) for values in zip(*singles))
        winners = expected[rows][None]
        if any(not np.array_equal(actual[..., :k], winners) for actual in (ids, chosen)):
            raise Differs(f"The routed expert choices of layer {layer} differ from the expected winners.", 1.)
        shares, wanted = shares * many.factors[ids], wanted * one.factors[chosen]
        if not np.array_equal(ids, chosen) or not np.allclose(shares, wanted, rtol=1e-10, atol=1e-12):
            raise Differs(f"The expert choices or shares of layer {layer} in verify differ from decode.", 1.)
    return widths


def memory(old, new):
    """Additional state and output storage in bytes, at the declared port widths."""
    from .check_file import BITS

    g = new.decoder
    ports, outputs = g.ports("verify")
    before = old.decoder.ports("decode")[0]
    sub = g.subgraph("verify")

    def size(i):
        tensor = sub.tensors[i]
        return int(np.prod(tensor.shape)) * BITS[tensor.type] // 8

    caches = sum(size(i) for name, i in ports.items() if name.startswith("kv_cache_") and name not in before)
    scratch = sum(size(i) for name, i in outputs.items() if name.startswith("w_prime_"))
    w = sub.tensors[ports["tokens"]].shape[-1]
    logits = size(outputs["logits"])
    return dict(added_file_bytes=len(new.bytes) - len(old.bytes), added_state_bytes=caches,
                verify_scratch_bytes=scratch, extra_output_bytes=logits - logits // int(w) + size(outputs["activations"]))

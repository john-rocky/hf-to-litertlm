"""Compute the routed feed-forward part from its weights and prepare weights for the graph proof."""
from copy import copy
from math import prod

import numpy as np

from .errors import Differs, Refused
from .experts import branches, router_stand_in
from .graph import WEIGHT
from .grouped_experts import choice, with_dense
from .moe import Projection, mixture, product
from .record import scheduled_layers
from .reference import ACTIVATIONS
from .simulate import gain, number_type, random, run


def plain(c, weight, p, x, stored=True):
    """One expert at a time, from file tables, the original matrices or stand-ins."""
    m, prefix = c.mixture, p + "expert_"
    exact = bool(getattr(c, "blocks", ()))
    router = weight(prefix + "router")
    bias = weight(prefix + "bias") if m.bias else None
    gate = weight(p + "shared_gate") if m.inside and int(p[:-1]) in c.gated_shared else None
    # Compare a file to its kernel down to the last digits. Only the original uses exact squared ReLU.
    approximate = stored and not m.gate
    act = ACTIVATIONS["gelu_tanh" if approximate else c.activation]

    def project(part, row, expert):
        name = prefix + part
        if stored:
            codes = weight(prefix + "up_codes" if part == "gate" and approximate else name + "_codes")
            if isinstance(router, Columns):
                return product(codes, weight(name + "_scales"), row, expert)
            return product(codes, weight(name + "_scales"), row[None], [expert])[0]
        bank = weight(name)
        return (bank.expert(expert) if hasattr(bank, "expert") else bank[expert]) @ row

    result = np.zeros_like(x)
    if isinstance(router, Columns):
        # One rank at a time for the unit vectors of the branch proof.
        chosen, shares = choice(router.times(x), m, bias, stored, exact=exact)
        if m.inside:
            chosen, shares = with_dense(chosen, shares, m, gate.times(x) if gate else None)
        for ids, share in zip(chosen.T, shares.T):
            hidden = act(project("gate", x, ids)) * project("up", x, ids)
            result += (share[:, None] * (m.square.weight if approximate else 1.)) * project("down", hidden, ids)
        return result
    for i, row in enumerate(x):
        scores = router.times(row) if hasattr(router, "times") else router @ row
        chosen, shares = choice(scores[None], m, bias, stored, exact=exact)
        if m.inside:
            score = None if gate is None else gate.times(row) if hasattr(gate, "times") else gate @ row
            chosen, shares = with_dense(chosen, shares, m, score)
        for expert, share in zip(chosen[0], shares[0]):
            up = project("up", row, expert)
            hidden = act(project("gate", row, expert)) * up if m.gate or approximate else act(up)
            result[i] += (share * m.square.weight if approximate else share) * project("down", hidden, expert)
    return result


def stand_ins(c, weights):
    """Give the graph and the plain decoder the same stand-ins, by weight name."""
    m = c.mixture
    if m is None:
        return
    n, h, f = m.experts, c.hidden, m.width
    count = n + m.inside
    for layer in c.expert_layers:
        p = f"{layer}."
        prefix = p + "expert_"
        name = prefix + "router"
        router = router_stand_in(name, (n, h), m.chosen)
        shapes, made = {name: (n, h)}, {name: router}
        if m.bias:
            shapes[prefix + "bias"] = (1, 1, n)
            made[prefix + "bias"] = correction(name, n)[None, None]
        # A common part carries the signal through the sum even if the other features cancel.
        shared = min(f // 2, h)
        for part, rows, width in (("gate", f, h), ("up", f, h), ("down", h, f)):
            if part == "gate" and not m.gate:
                continue
            blocks = width // (m.block or width)
            codes, scales = prefix + part + "_codes", prefix + part + "_scales"
            shapes[codes], shapes[scales] = (rows, count, 1, width), (rows, count, 1, blocks)
            made[codes] = Projection(codes, shapes[codes], shared)
            made[scales] = gain(scales, (count, blocks))
        # Align the varying part of the gates with the router, compensating for the block scales.
        # As the router changes sign and swaps its chosen group, those gate features go through zero.
        first = prefix + ("gate" if m.gate else "up")
        scales = made[first + "_scales"]
        profile = gain(prefix + "blocks", scales.shape[1])
        scales[:] = scales.mean(axis=1, keepdims=True) * profile
        made[first + "_codes"].base.columns = router.columns / np.repeat(profile, h // len(profile))[:, None]
        if not m.gate:
            shapes[prefix + "gate_scales"] = shapes[prefix + "up_scales"]
            made[prefix + "gate_scales"] = scales * m.square.gate
            scales *= m.square.up
        weight_size = weights.low.get(p + "down", 1.)
        down = made[prefix + "down_codes"]
        down.base.rows *= weight_size
        if down.average is not None:
            down.average *= weight_size
        weights.shapes.update(shapes)
        weights.made.update(made)
        weights.made[p + "moe"] = lambda x, p=p: plain(c, weights, p, x)


class Columns:
    """Only multiply by unit vectors. Each takes a single column of this router."""

    def __init__(self, scores, h):
        self.scores, self.shape = scores, (scores.shape[1], h)

    def times(self, x):
        return self.scores[x.argmax(-1)]


def correction(name, n):
    """Alternate the advantage along the order used by the choice trials."""
    bias = np.empty(n)
    bias[random(name + " choices", n).argsort()] = np.arange(n) % 2 * .15
    return bias


def trials(name, n, k, corrected, batch):
    """Rotate the first expert one place per row. Every expert visits every rank."""
    order = random(name + " choices", n).argsort()
    ranks = np.arange(k)
    if corrected:
        bias = correction(name, n)
        best = np.linspace(.85 if k > 1 else .45, .45, k)
    for start in range(0, n, batch):
        count = min(batch, n - start)
        rows = np.arange(count)[:, None]
        chosen = order[(start + rows + ranks) % n]
        if corrected:
            # Prescribe the corrected probabilities. Without the correction a
            # runner-up sometimes displaces the last of the chosen experts.
            offsets = bias if start // batch % 2 == 0 else bias * .8
            prob = np.full((count, n), .35)
            prob[rows, chosen] = best
            prob -= offsets
            yield np.log(prob / (1 - prob)), offsets, chosen
        else:
            scores = np.full((count, n), -1.)
            scores[rows, chosen] = np.linspace(2., 0., k)
            yield scores, None, chosen


def check_router(part, layer, config, scale):
    """Trace both routed inputs of the old moe back to the same plain probabilities."""
    top, source, made = part.top, part.source, part.makers
    n = part.weights["router"].shape[0]
    shares, ids = part.routed
    tokens, k = ids.shape[-2:]

    def refuse(kind):
        raise Refused(f"Check {kind} in the router of layer {layer} in {part.name}.")

    def need(t, *kinds):
        op = made.get(source(t))
        if not op or op.kind not in kinds:
            refuse(op.kind if op else kinds[0])
        return op

    def same(t, expected, kind):
        if source(t) is not source(expected):
            op = made.get(source(t))
            refuse(op.kind if op else kind)

    def number(t, value, kind):
        if not t.place or t in made or prod(t.shape) != 1 or t.values().item() != value:
            refuse(kind)

    def summed(op):
        x, axis = op.inputs
        if not axis.place or axis in made or prod(axis.shape) != 1 or axis.values().item() not in (-1, len(x.shape) - 1):
            refuse("SUM")
        return x

    def first(t):
        if width == k:
            return t
        x, start, size = need(t, "SLICE").inputs
        if (not start.place or not size.place or start in made or size in made or np.any(start.values()) or x.shape != (1, tokens, width)
                or not np.array_equal(size.values(), [1, tokens, k])):
            refuse("SLICE")
        return x

    if any(part.router.inputs[2:]) or part.router.option(0, "b") or part.router.option(1, "b"):
        refuse("FULLY_CONNECTED")
    ranked, count = top.inputs
    width = top.outputs[1].shape[-1]
    if width != k and not (config.blocks and part.name == "decode" and width == k + (-k % 4)):
        refuse("TOPK_V2")
    if count.type != "INT32" or ranked.shape[-1] != n:
        refuse("TOPK_V2")
    number(count, width, "TOPK_V2")
    same(first(ids), top.outputs[1], "TOPK_V2")
    scores, bias = part.operands(need(ranked, "ADD"))
    if not bias.place or bias in made or prod(bias.shape) != n or bias.type != "FLOAT32" or not np.isfinite(bias.values()).all():
        refuse(made[bias].kind if bias in made else "ADD")
    sigmoid = need(scores, "LOGISTIC")
    same(sigmoid.inputs[0], part.router.outputs[0], "LOGISTIC")

    product, factor = part.scale()
    if not product:
        refuse("DIV")
    if product.kind == "DIV":
        selected, denominator = product.inputs
        total = source(denominator)
        if made.get(total) and made[total].kind == "ADD":
            total, epsilon = part.operands(made[total])
            number(epsilon, float(np.float32(1e-20)), "ADD")
        elif config.blocks or factor is not None:
            refuse(made[total].kind if total in made else "ADD")
        same(summed(need(total, "SUM")), selected, "SUM")
    elif product.kind == "SOFTMAX" and not config.blocks:
        log = need(product.inputs[0], "LOG")
        selected, floor = need(log.inputs[0], "MAXIMUM").inputs
        number(floor, 2**-14, "MAXIMUM")
    elif not config.blocks and factor is None and not config.channel_gates:
        selected = shares
    else:
        refuse(product.kind)
    normalized = product.kind in ("DIV", "SOFTMAX")
    if not config.blocks:
        if scale is not None and scale != (normalized, factor):
            refuse("MUL")
        scale = normalized, factor

    pick = need(first(selected), "GATHER", "GATHER_ND", "SUM")
    if pick.kind == "SUM":
        # The writer makes a one-hot mask with relu(1 - abs(id - expert)).
        mask, plain = need(summed(pick), "MUL").inputs
        if source(mask) is scores:
            mask, plain = plain, mask
        mask = need(mask, "RELU", "ONE_HOT")
        if mask.kind == "ONE_HOT":
            indices, depth, on, off = mask.inputs
            number(depth, n, "ONE_HOT")
            number(on, 1, "ONE_HOT")
            number(off, 0, "ONE_HOT")
        else:
            one, distance = need(mask.inputs[0], "SUB").inputs
            number(one, 1, "SUB")
            index, experts = need(need(distance, "ABS").inputs[0], "SUB").inputs
            if not experts.place or experts in made or not np.array_equal(experts.values().ravel(), np.arange(n)):
                refuse("SUB")
            indices = need(index, "CAST").inputs[0]
    else:
        plain, indices = pick.inputs
        if tokens > 1 or source(indices) is not top.outputs[1]:
            indices, offsets = part.operands(need(indices, "ADD"))
            if (not offsets.place or offsets in made or offsets.type != "INT32" or prod(offsets.shape) not in (tokens, tokens * k)
                    or not np.all(offsets.values().reshape(tokens, -1) == np.arange(tokens)[:, None] * n)):
                refuse("ADD")
    same(plain, scores, pick.kind)
    same(indices, top.outputs[1], pick.kind)
    try_router(part, layer, bias, n, k, tokens, factor, normalized)
    return scale


def try_router(part, layer, bias, n, k, tokens, factor, normalized):
    """Run only the old router, from its projection to its local indices and shares."""
    branch = copy(part)
    branch.inputs, branch.outputs = part.router.outputs, part.routed
    wanted, operators = set(part.routed), []
    for op in reversed(part.operators):
        if op is not part.router and wanted.intersection(op.outputs):
            operators.append(op)
            wanted.update(op.inputs)
    branch.operators = operators[::-1]
    constants = {t: t.values().astype(number_type(t)) for t in wanted
                 if t is not None and t is not bias and t not in part.makers and t.place}
    # Prepare the answers for many single-token calls together.
    batch = max(1, n // (2 * tokens)) * tokens
    for scores, offsets, chosen in trials(f"{layer}.expert_router", n, k, True, batch):
        constants[bias] = offsets.reshape(bias.shape)
        expected = 1 / (1 + np.exp(-np.take_along_axis(scores, chosen, axis=1)))
        if normalized:
            expected /= expected.sum(-1, keepdims=True) + 1e-20
        expected *= factor or 1.
        rows = np.arange(len(scores) + (-len(scores) % tokens)) % len(scores)
        try:
            calls = scores[rows].reshape(-1, *branch.inputs[0].shape)
            results = [run(branch, [x], constants.get) for x in calls]
        except Refused as e:
            raise Refused(f"{e} Check the router of layer {layer} in {part.name}.") from None
        shares, ids = (np.concatenate(values, axis=1)[0] for values in zip(*results))
        if not np.array_equal(ids, chosen[rows]) or not np.allclose(shares, expected[rows], rtol=1e-12, atol=0):
            raise Refused(f"Check TOPK_V2 and the shares in layer {layer} of {part.name}.")


def prove_choices(model, c, weights, stand_in, limit):
    """Try every expert in every rank, including in signatures that read just one token."""
    if c.mixture is None:
        return
    from .prove import difference

    m = c.mixture
    n, k, h = m.experts, m.chosen, c.hidden
    parts = {}
    for name in model.signature_names:
        call = model.signature(name)
        layers = [i for i in c.expert_layers if i < c.layers - 1 or "logits" in call.outputs]
        found = branches(call)
        if c.blocks:
            layers = scheduled_layers(c.blocks, "logits" in call.outputs)
        elif len(found) == len(c.expert_layers):
            layers = c.expert_layers
        if len(found) != len(layers):
            raise Differs(f"Use the configured expert layers in {name}.", np.inf)
        parts[name] = dict(zip(layers, found))
        for part in found:
            part.operators = part.operators[:-1]
            part.outputs = part.moe.inputs[1:3]

    for layer in c.expert_layers:
        p = f"{layer}."
        router, bias = p + "expert_router", p + "expert_bias"

        def weight(key):
            return probes[key] if key in probes else weights(key)

        def substitute(t):
            key = t.name.removeprefix(WEIGHT)
            return probes[key] if key in probes else stand_in(t)

        for scores, offsets, _ in trials(router, n, k, m.bias, h):
            count = len(scores)
            x = np.eye(count, h)
            probes = {router: Columns(scores, h)}
            if m.bias:
                probes[bias] = offsets[None, None]
            ids_wanted, wanted = choice(scores, m, probes.get(bias), stored=True, exact=bool(c.blocks))
            if m.inside:
                gate = weight(p + "shared_gate").times(x) if layer in c.gated_shared else None
                ids_wanted, wanted = with_dense(ids_wanted, wanted, m, gate)
            expected = plain(c, weight, p, x)
            earlier = None
            for name, layers in parts.items():
                if layer not in layers:
                    continue
                part = layers[layer]
                size = part.inputs[0].shape[1]
                results = [run(part, [x[np.arange(at, at + size) % count][None]], substitute) for at in range(0, count, size)]
                shares, ids = (np.concatenate(values, axis=1)[0] for values in zip(*results))
                op = part.moe
                factors = op.inputs[-1].values()
                rows = np.arange(len(ids)) % count
                actual = shares
                if c.blocks and np.array_equal(ids, ids_wanted[rows]):
                    actual = shares * (factors.ravel()[ids] / m.square.weight)
                if not np.array_equal(ids, ids_wanted[rows]) or not difference(actual, wanted[rows]) <= limit:
                    raise Differs(f"Check the expert choices and shares of layer {layer} in {name}.", np.inf)
                moved = (c.blocks and name == "decode" and np.all(factors.ravel()[:n] == np.float32(m.total) * m.square.weight)
                         and np.all(factors.ravel()[n:] == m.square.weight))
                if not moved and not np.all(factors == (1. if m.gate else m.square.weight)):
                    raise Differs(f"Check the expert factors of layer {layer} in {name}.", np.inf)
                # The custom operator acts separately on each token. Identical
                # arguments in the other signatures need no second multiplication.
                tables = [stand_in(t) for t in op.inputs[3:9]]
                key = op.attributes, list(map(id, tables)), factors.tobytes(), shares[:count].tobytes()
                if earlier != key:
                    for at in range(0, count, 16):
                        batch = slice(at, min(at + 16, count))
                        result = mixture(op, x[batch], shares[batch], ids[batch], *tables, factors)
                        gap = difference(result, expected[batch])
                        if not gap <= limit:
                            raise Differs(f"The expert result of layer {layer} in {name} differs from the plain decoder by {gap:.1e}.", gap)
                    earlier = key

"""Which matrix of the original stands at which product of a graph. The products are counted from the front, so no name in the file is trusted."""
from collections import defaultdict

from . import check_expert_weights, check_nemotron
from .check_file import _in_order, layers, matrices

BACK = "the correction of the last norm"  # of a file with a spread hidden state, see spread.py


def first_product(layer, between):
    # A correction after the preceding layer is an extra product before q, k and v.
    return (layer, 4 + (layer - 1 in between)) if layer else (0, 1)


def model_places(config):
    packed = config.expert_layers if config.mixture and config.mixture.inside else ()
    return product_places(config.layers, config.back_at_head, config.blocks, config.norms_between if config.back_between else (), packed)


def product_rows(graph, original, config):
    """The stored stack, offset and length of each named product, including joined matrices."""
    if config.parts:
        from .pass_checks import parts
        yield from parts(graph, original)
        return
    stored = stored_by_place(graph, "decode")
    for layer, parts, place in model_places(config):
        first = 0
        for part in parts:
            name = part if layer is None else f"{layer}.{part}"
            if name in original.weights:
                rows = original.weights[name].shape[0]
                yield name, stored[place], first, rows
                first += rows


def product_places(count, back=False, blocks=(), between=(), packed=()):
    """Yields (layer, the parts that lie below each other there, place) for every product of a decoder with so many layers. `back`: see spread.py."""
    if blocks:
        yield from check_nemotron.places(blocks, back, packed)
        return
    for i in range(count):
        first = "q", "k", "v", "channel_gate", "head_gate", "abc", "channels", "z", "b", "a"  # of these a layer has the ones that its kind needs
        yield i, first, first_product(i, between)
        yield i, ("o",), (i + 1, 1)
        if i in packed:
            yield i, ("expert_router", "shared_gate"), (i + 1, 2)
        else:
            yield i, ("gate", "up", "shared_gate", "expert_router"), (i + 1, 2)
            yield i, ("down",), (i + 1, 3)
        if i in between:
            yield None, ("back",), (i + 1, 4)
    if back:
        yield None, ("back",), (count, 4)
    yield None, ("head",), (count, 4 + back)


def by_place(original, count, own, blocks, back, between):
    """({place: [(words, Tensor, bias or None)] in the order of the rows}, {(place, position there): (words, Tensor)} for the gains).
    A model that runs its `own` layers several times has the last norm behind every pass."""
    wanted, gains = defaultdict(list), {}
    packed = {i for i in range(count) if getattr(original.get((i % own, "expert weights")), "inside", 0)}
    for i, parts, place in product_places(count, back, blocks, between, packed):
        joined = ("gate up",) if "gate" in parts else ("q k v" if "q" in parts else " ".join(parts),)
        for part in dict.fromkeys([*joined, *parts] if "gate" in parts else [*parts, *joined]):  # some originals have them in one matrix
            part = {"head_gate": "head gate", "abc": "a b c"}.get(part, part)
            n = i if i is None else i % own
            if (n, part) in original:
                words = f"{part} of layer {n}" if n is not None else "the matrix that gives the scores" if part == "head" else BACK
                wanted[place].append((words, original[n, part], original.get((n, f"{part} bias"))))
    if blocks:
        return dict(wanted), check_nemotron.gains(original, blocks)
    for i in range(count):
        n, first = i % own, first_product(i, between)
        if i and n == 0:
            gains[len(gains)] = (i, 3), "the gain of the last norm", original[None, "last norm"]
        inner = [(part, (i + 1, 0)) for part in ("filter", "a_log", "a_bias", "norm in front of z")]
        places = (("first norm", (i, first[1] - 1)), ("qn", first), ("kn", first), *inner,
                  ("norm behind the first part", (i + 1, 1)), ("second norm", (i + 1, 1)), ("third norm", (i + 1, 3)))
        for part, place in places:
            if (n, part) in original:
                gains[len(gains)] = place, f"the gain {part} of layer {n}", original[n, part]
    gains[len(gains)] = (count, 3), "the gain of the last norm", original[None, "last norm"]
    return dict(wanted), gains


def stored_by_place(graph, signature):
    places = defaultdict(list)
    products, at = _in_order(graph, signature)
    # Without a dense branch there is no down product between the router and the next layer.
    # Keep the usual places for that layer and the head.
    short, seen = set(), set()
    for op in graph.subgraph(signature).operators:
        if not graph.file.blocks and check_expert_weights.is_moe(graph, op):
            layer = at[op.outputs[0]][0]
            if (layer, 3) not in seen:
                short.add(layer)
        elif graph.name(op) == "FULLY_CONNECTED":
            seen.add(at[op.outputs[0]])
    for place, matrix in products:
        if place[0] in short and place[1] >= 3:
            place = place[0], place[1] + 1
        if place != ("table", 0):
            places[place].append(matrix)
    return places


def matrix_in_the_middle(file):
    """(layer, key) of the matrix behind the attention of a layer in the middle: it stands alone in every form of the graph."""
    if file.passes:
        from .pass_checks import middle as output
        return output(file.decoder)
    middle = max(1, layers(file.decoder) // 2)
    if file.blocks:
        middle = min((i + 1 for i, kind in enumerate(file.blocks) if kind in "M*"), key=lambda n: abs(n - middle))
    return middle - 1, next(m.identity for place, m in matrices(file.decoder, "decode") if place == (middle, 1))

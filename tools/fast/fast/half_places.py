"""products.fp16 for a decoder that stays as it is: a CAST in front of each large matrix product and one behind it.

The file goes on asking a GPU for 32-bit numbers. A GPU computes a matrix product in the type of its input, so only these products run in 16 bits.
Two numbers decide for each matrix, and both are read from the file, whatever model it holds:

    the largest value that goes into the product or comes out of it, read by running the decoder (largest.py). ROOM times as much has to fit
    the smallest scale of a row: a GPU raises one below 2^-14 to that number, and the row would come out too large

A text shows only some of the values that a model can reach. So where one matrix is over the line, all matrices of its shape stay in 32 bits.
"""
import copy
from collections import Counter, defaultdict
from typing import NamedTuple

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import largest, lift, precision
from .check_inplace import Claim
from .errors import Refused, Unusable
from .fields import open_graph
from .folded import Enter, Half, Leave
from .graph import OP, filled
from .regraph import read_tables

FORM, ROOM = "products.fp16", 2.5  # the room covers this too: another number of threads moved 39 of 252 values of Gemma 3 270M, by 3.2 % at most
LINE = precision.LARGEST / ROOM
HEADER = {"products": "fp16", "product_casts": "in_place", "backend_constraint": "gpu"}
FLOAT, HALF = tfl.TensorType.FLOAT32, tfl.TensorType.FLOAT16


class Choice(NamedTuple):
    """What was read, and what follows from it."""

    chosen: frozenset  # the matrices whose products run in 16 bits
    large: tuple  # (largest value, shape, matrices) of every shape that stays in 32 bits for its values
    small: int  # matrices that stay in 32 bits for their scales
    top: float  # the largest value around a chosen product
    tokens: int  # that the decoder read
    what: str

    def facts(self):
        yield f"{self.tokens:,} tokens were read on a CPU. Around the products in 16 bits the largest value to expect is {self.top:,.0f}, and {precision.LARGEST:,.0f} is the largest number in 16 bits."
        for value, shape, count in self.large:
            yield f"{count} matrices of {shape[0]} x {shape[1]} stay in 32 bits: a value of {value:,.0f} around their products leaves less than {ROOM} times as much room."
        if self.small:
            yield f"{self.small} matrices stay in 32 bits because a row has a scale below 2^-14."


def over_the_line(found, peaks):
    """{shape: the largest value} for every shape with a matrix whose values leave too little room. Exporters name the matrices of a layer as they
    like, and the shape is a safe guess at which of them do the same in every layer."""
    out = {}
    for key, values in peaks.items():
        if not all(v < LINE for v in values):  # also where one is no number, which max() would lose
            out[found[key].shape] = max(out.get(found[key].shape, 0.), *(v if v == v else float("inf") for v in values))
    return out


def small_scales(container, section, found):
    """The matrices in which a row that is not empty has a scale below 2^-14, or whose scales this tool can not read. Each graph has scales of its own."""
    graph, out, seen = open_graph(container, section), set(), set()
    model = read_tables(graph)
    for s in model.signatureDefs:
        name, sub = s.signatureKey.decode(), model.subgraphs[s.subgraphIndex]
        for key, i in ((key, i) for key, m in found.items() for i in m.places.get(name, ()) if key not in out):
            matrix = sub.tensors[sub.operators[i].inputs[1]]
            q = matrix.quantization
            if q is None:
                out.add(key)
                continue
            if q.scale is not None and len(q.scale) and not q.detailsType:  # most graphs have the same scales
                if (same := (key, np.asarray(q.scale).tobytes(), np.any(q.zeroPoint), q.quantizedDimension)) in seen:
                    continue
                seen.add(same)
            try:
                scales, _ = lift.scales(graph, sub, matrix)
                low = (scales > 0) & (scales < lift.LINE)
                rows = np.flatnonzero(low.any(1))
                if len(rows) and (low[rows] & (lift.peaks(graph, matrix, scales.shape, rows) != 0)).any():
                    out.add(key)
            except lift.Unsafe:
                out.add(key)
    return out


def masked(skim):
    """Whether the decoder takes a mask, whose width says how long the context is."""
    return "decode" in skim.signatures and any(port == "mask" for port, _ in skim.signatures["decode"].inputs)


def possible(skim, container=None, section=None):
    """Whether the form can be offered. The products themselves are only measured once somebody asks for it."""
    if any(str(op.name).endswith("gated_delta_update") for call in skim.signatures.values() for op in call.graph.operators):
        return False  # the library that reads the largest values has no kernel for these layers
    if not masked(skim):
        return False
    found = largest.products(skim)
    if container is None or not hasattr(container.source, "stat"):  # the scales of a file behind an address are not fetched for this
        return bool(found)
    return any(not small_scales(container, section, {key: m}) for key, m in found.items())


def broken(container, section, skim):
    """The rule that a finished file breaks, or None. These need no run of the decoder, so they hold for a file of anybody."""
    found, scored = largest._products(skim, HALF)
    if scored:
        return "A product that scores tokens or experts runs in 16 bits, and two close scores can become one number there."
    if small_scales(container, section, found):
        return "A matrix whose product runs in 16 bits has a row with a scale below 2^-14, which a GPU makes too large, or it has no scale for each row."


def choose(container, section, skim, threads):
    """Reads the file and decides. Raises Refused where nothing can run in 16 bits."""
    found = largest.products(skim)
    if not found:
        raise Refused(f"{FORM} needs matrix products of 32-bit numbers with 4-bit or 8-bit weights, and this decoder has none.")
    if not hasattr(container.source, "stat"):
        raise Unusable(f"{FORM} runs the decoder to read its largest values, so the file has to lie on this machine.")
    if not masked(skim):
        raise Refused(f"{FORM} reads the largest values at places all over the context, and this decoder has no mask that says how long it is.")
    peaks, tokens, hidden = largest.read(container.source.name, threads, opened=container.source.stat)
    large = over_the_line(found, peaks)
    small = small_scales(container, section, found)
    chosen = frozenset(key for key in found if key not in hidden and max(peaks.get(key, (0., 0.))) > 0 and found[key].shape not in large and key not in small)
    if not chosen:
        raise Refused("No matrix product of this decoder can run in 16 bits: the values around them are too large, or their scales too small.")
    top = max(max(peaks[key]) for key in chosen)
    weights = lambda keys: sum(int(np.prod(found[key].shape)) for key in keys)
    what = (f"Products with {len(chosen):,} of {len(found):,} matrices, {weights(chosen) / weights(found):.0%} of their weights, run in 16 bits on a GPU. "
            "The matrix that scores the tokens and all other numbers stay in 32 bits.")
    count = Counter(m.shape for m in found.values())
    large_first = tuple(sorted(((value, shape, count[shape]) for shape, value in large.items()), reverse=True))
    return Choice(chosen, large_first, len([key for key in small if found[key].shape not in large]), top, tokens, what)


def chosen_in(old, new, gone):
    """The matrices whose products run in 16 bits in `new` and not in `old`, for a pair of files. Both are Skims. `gone`: {signature: the
    operators that other edits took away}; the others still stand in their old order."""
    out = set()
    for name in old.signatures.keys() & new.signatures.keys():
        a, b = (s.signatures[name].graph for s in (old, new))
        x = [op for i, op in enumerate(a.operators) if op.code == largest.PRODUCT and i not in gone.get(name, ())]
        y = [op for op in b.operators if op.code == largest.PRODUCT]
        called = defaultdict(set)  # an edit that joins operators leaves its own products in `new`, so the names tell more than the order
        for p in x:
            called[a._tensors[p.inputs[1]].text(3)].add((largest.key_of(old, a._tensors[p.inputs[1]]), a.kind(p.inputs[0])))
        half = [q for q in y if b.kind(q.inputs[0]) == HALF]
        if all(len(keys) == 1 for keys in called.values()):
            out.update(key for q in half for key, kind in called.get(b._tensors[q.inputs[1]].text(3), ()) if kind == FLOAT)
        else:
            out.update(largest.key_of(old, a._tensors[p.inputs[1]]) for p, q in zip(x, y) if (a.kind(p.inputs[0]), b.kind(q.inputs[0])) == (FLOAT, HALF))
    return frozenset(out)


# The edit


def find(skim, covered={}, chosen=None):
    """{signature: Claim}. `chosen`: the matrices, all of them if nothing was read yet. `covered`: operators that another edit takes."""
    at = defaultdict(set)
    for key, m in largest.products(skim).items():
        if chosen is None or key in chosen:
            for name, places in m.places.items():
                at[name].update(places)
    claims = {}
    for name, places in at.items():
        graph, number, entered, proofs = skim.signatures[name].graph, 0, set(), []
        gone = places - covered.get(name, frozenset())
        for i, op in enumerate(graph.operators):
            if i not in gone:
                number += 1
                continue
            x, y = op.inputs[0], op.outputs[0]
            if x not in entered:
                entered.add(x)
                proofs.append(Enter(number, x))
                number += 1
            proofs += [Half(number, (i,)), Leave(number + 1, y)]
            number += 2
        if proofs:
            claims[name] = Claim(frozenset(gone), frozenset(p.new for p in proofs), proofs=tuple(proofs))
    return claims


def only_products(old, claims):
    """This edit closes nothing, and every operator that it adds comes with its proof."""
    for name, claim in claims.items():
        if claim.closed or {type(p) for p in claim.proofs} != {Enter, Half, Leave}:
            raise Refused(f"The products of {name} can not be edited in this way.")


def change(model, claims):
    cast = next((i for i, c in enumerate(model.operatorCodes) if c.builtinCode == OP.CAST), None)
    if cast is None:
        cast = len(model.operatorCodes)
        model.operatorCodes.append(filled(tfl.OperatorCodeT(), builtinCode=OP.CAST, deprecatedBuiltinCode=OP.CAST, version=1))

    def cast_of(source, target, before, after):
        options = filled(tfl.CastOptionsT(), inDataType=before, outDataType=after)
        return filled(tfl.OperatorT(), opcodeIndex=cast, inputs=np.array([source], "<i4"), outputs=np.array([target], "<i4"),
                      builtinOptionsType=tfl.BuiltinOptions.CastOptions, builtinOptions=options)

    for s in model.signatureDefs:
        if not (claim := claims.get(s.signatureKey.decode())):
            continue
        g, new, halves = model.subgraphs[s.subgraphIndex], {}, {}

        def half(t, end):  # a result that the next product reads has one for each end, because every tensor has one maker
            if (t, end) not in halves:
                g.tensors.append(filled(copy.copy(g.tensors[t]), type=HALF, buffer=0, name=(g.tensors[t].name or b"") + b".half"))
                halves[t, end] = len(g.tensors) - 1
            return halves[t, end]

        for p in claim.proofs:
            if isinstance(p, Enter):
                new[p.new] = cast_of(p.of, half(p.of, "in"), FLOAT, HALF)
            elif isinstance(p, Leave):
                new[p.new] = cast_of(half(p.of, "out"), p.of, HALF, FLOAT)
            else:
                op = copy.copy(g.operators[p.old[0]])
                op.inputs, op.outputs = np.array(op.inputs, "<i4"), np.array(op.outputs, "<i4")
                op.inputs[0], op.outputs[0] = half(int(op.inputs[0]), "in"), half(int(op.outputs[0]), "out")
                new[p.new] = op
        stay = iter([op for i, op in enumerate(g.operators) if i not in claim.gone])
        g.operators = [new[n] if n in new else next(stay) for n in range(len(g.operators) - len(claim.gone) + len(new))]

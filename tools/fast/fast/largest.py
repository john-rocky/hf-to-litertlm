"""The largest value that goes into and comes out of each matrix product, read by running the decoder of a file on a CPU.

    products(skim)                              the matrix products with 4-bit or 8-bit weights, and where each matrix is used
    read(container, skim, found, threads)       {matrix: (largest value into it, largest value out of it)}, and what was read

A copy of the decoder gets one more output for each graph, with the largest absolute value of every input and result. The released kernels
compute it, with the weights and every operator of the file, so nothing has to be known about the layers.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .errors import Refused, Unusable
from .graph import OP, filled

PRODUCT, OUTPUT, CHOICES, ENDS = "FULLY_CONNECTED", "largest_values", ("TOPK_V2", "ARG_MAX", "SIGN"), ("BATCH_MATMUL", "CONV_2D", "DEPTHWISE_CONV_2D", "CUSTOM")
ATTENTION = {"odml.runtime_bmm", "odml.sdpa", "odml.sdpa_transposed", "odml.sparse_sdpa_transposed",
             "odml.scaled_dot_product_attention", "odml.fused_sdpa_cache_update"}
FLOAT, WEIGHTS = tfl.TensorType.FLOAT32, (tfl.TensorType.INT4, tfl.TensorType.INT8)
TOKENS, AT_ONCE, HEAD = 4096, 1024, 16  # tokens of running text and of the places that are read, tokens in one text, and tokens of a beginning
PLAIN = {FLOAT: "<f4", tfl.TensorType.FLOAT16: "<f2", tfl.TensorType.BOOL: "u1", tfl.TensorType.INT32: "<i4", tfl.TensorType.INT64: "<i8"}
MASKED = -45824.0  # what the runtime puts into a mask of 32-bit floats
# The first words of a text can decide the largest value: "Question: What is the capital of Italy?" took Falcon-H1R-7B to 37,004, 1,024 tokens of other text to 18,943.
BEGINNINGS = (
    "Question: What is the capital of Italy?", "Q: Which planet is the largest?", "Answer: The answer is 27.", "Problem: Find all real numbers x.",
    "User: Hello, how are you today?", "System: You are a helpful assistant.", "Title: A short history of the bicycle", "Summary: The meeting began at nine.",
    "The quick brown fox jumps over the lazy dog.", "In 1969 two people walked on the Moon.", "Once upon a time there was a king.", "Dear Ms. Smith, thank you for your letter.",
    "def add(a, b):\n    return a + b", "import numpy as np\n\nx = np.zeros(3)", "#include <stdio.h>\nint main(void) {", '<!DOCTYPE html>\n<html lang="en">',
    '{"name": "item 7", "price": 3.75}', "SELECT name, price FROM items;", "| id | name | price |\n|---|---|---|", "# Heading\n\nSome text under it.",
    "1. First step\n2. Second step", "https://example.com/index.html", "12 + 30 = 42", "\n\nA text after two empty lines.",
    "\u65e5\u672c\u306e\u9996\u90fd\u306f\u6771\u4eac\u3067\u3059\u3002", "\u4e2d\u56fd\u7684\u9996\u90fd\u662f\u5317\u4eac\u3002", "La capitale de la France est Paris.", "\u0421\u0442\u043e\u043b\u0438\u0446\u0430 \u0420\u043e\u0441\u0441\u0438\u0438 \u2014 \u041c\u043e\u0441\u043a\u0432\u0430.",
)


class Matrix(NamedTuple):
    """The weights of a product. Its places are the numbers of the operators that read it, by signature."""

    name: str
    shape: tuple
    type: int
    places: dict


def key_of(skim, table):
    """Where the numbers of a tensor lie, None for one that is computed. A matrix is the same one in every graph of a file if this is the same:
    some files give each graph numbers of its own for its weights."""
    if outside := table.number(10, "I"):
        return skim.model.outside_at(outside)
    buffer = skim.buffers[table.number(2, "I")]
    if (at := buffer.number(1, "Q")) > 1:
        return "", at, buffer.number(2, "Q")
    return ("", -table.number(2, "I"), 0) if buffer.vector(0)[1] else None


def choosers(skim, call):
    """The products whose results are scores: of the next token, or of the experts that a router chooses among. Two close scores can become one
    number in 16 bits. All ways back from the choice are followed, each to the first product on it."""
    g = call.graph
    made = {t: i for i, op in enumerate(g.operators) for t in op.outputs}
    read = {t for op in g.operators for t in op.inputs} | {t for _, t in call.outputs}
    look = [t for port, t in call.outputs if port == "logits"] + [op.inputs[0] for op in g.operators if op.name in CHOICES and not read.isdisjoint(op.outputs)]
    out, seen = set(), set()
    while look:
        t = look.pop()
        if t in seen or t not in made:
            continue
        seen.add(t)
        op = g.operators[made[t]]
        if op.code == PRODUCT:
            out.add(made[t])
        elif op.name not in (ENDS if op.body is None else ATTENTION):
            look.extend(op.inputs)
    return out


def products(skim):
    """The result of `_products`, which takes seconds for a large file, once for a Skim."""
    if not hasattr(skim, "products"):
        skim.products = _products(skim)[0]
    return skim.products


def _products(skim, kind=FLOAT):
    """({matrix: Matrix} for every product of 32-bit floats with a stored 4-bit or 8-bit matrix, in the graphs that can be called; the matrices
    among the others whose products give scores (choosers)). A matrix that is read in two shapes or types is in neither."""
    found, out, scored, vocab = {}, set(), set(), None
    for port, t in skim.signatures["decode"].outputs:
        if kind == FLOAT and port == "logits":
            vocab = skim.signatures["decode"].graph.shape(t)[-1]
    for name, call in skim.signatures.items():
        g, scores = call.graph, choosers(skim, call)
        for i, op in enumerate(g.operators):
            if op.code != PRODUCT:
                continue
            x, w, y = op.inputs[0], op.inputs[1], op.outputs[0]
            table = g._tensors[w]
            if g.kind(w) not in WEIGHTS or (key := key_of(skim, table)) is None or (g.kind(x), g.kind(y)) != (kind, kind):
                continue
            m = found.setdefault(key, Matrix(table.text(3) or "", tuple(g.shape(w)), g.kind(w), {}))
            m.places.setdefault(name, []).append(i)
            if i in scores or g.shape(w)[0] == vocab or (m.shape, m.type) != (tuple(g.shape(w)), g.kind(w)):
                out.add(key)
            if i in scores:
                scored.add(key)
    return {key: m for key, m in found.items() if key not in out}, scored


# The copy with one more output


def used_graphs(skim, found):
    """(a graph for whole texts, a graph for beginnings, {signature: tokens} of all that can run, the matrices in a graph that can not).

    Only graphs with such a product count. Whole texts go through the largest prompt graph of at most AT_ONCE tokens (the smallest one if all are
    larger), beginnings through the smallest of HEAD to 4 * HEAD tokens (`decode` if there is none), or through another one of HEAD to 256 tokens that does its work. `readers` adds
    the graphs that other matrices need. Each graph may cut, scale or connect the same matrices in its own way, so all that differ in that run (without_repeats), `decode` last, and read one text in common (together)."""
    places = {name for m in found.values() for name in m.places}
    sizes = {name: call.tokens for name, call in skim.signatures.items() if name in places and name.startswith("prefill") and call.tokens}
    whole = max((n for n in sizes if sizes[n] <= AT_ONCE), key=sizes.get, default=min(sizes, key=sizes.get, default="decode"))
    short = min((n for n in sizes if HEAD <= sizes[n] <= 4 * HEAD), key=sizes.get, default="decode" if "decode" in places else whole)
    used = {n: sizes.get(n, 1) for n in (whole, *sorted(sizes, key=sizes.get, reverse=True), "decode") if n in places}
    return whole, short, used, {key for key, m in found.items() if not m.places.keys() <= used.keys()}


def readers(found, sizes):
    """(graphs that read every text, graphs that read the BEGINNINGS whole). For each matrix the longest prompt graph of at most AT_ONCE tokens that computes it reads the texts (the shortest if all are longer).
    The BEGINNINGS are short, so every prompt graph of HEAD to 256 tokens reads them, and for a matrix in none of these `decode`, else its longest one of fewer tokens, else its shortest.
    A matrix in `decode` alone gets what `decode` reads: one long text, the ends of prompts, and the first words of the BEGINNINGS. To read more costs a call for each token, so `decode` reads
    everything only where it shares no matrix with a prompt graph."""
    shares = any("decode" in m.places and len(m.places.keys() & sizes.keys()) > 1 for m in found.values())
    every, starts = ({"decode"} if "decode" in sizes and not shares else set() for _ in range(2))
    for m in found.values():
        if prompts := sorted((n for n in m.places if n in sizes and n != "decode"), key=lambda n: (sizes[n], n)):
            every.add(next((n for n in reversed(prompts) if sizes[n] <= AT_ONCE), prompts[0]))
            few = [n for n in prompts if sizes[n] <= 256]
            starts.update([n for n in few if sizes[n] >= HEAD] or ["decode" if "decode" in m.places else (few or prompts[:1])[-1]])
    return every, starts


def together(peaks, common, found):
    """({matrix: [largest value into it, out of it]}, the matrices of which too little is known). `peaks`: what each graph gave for all that it read,
    `common`: for the one text that every graph read from its first token. Both are {signature: {matrix: [into, out of]}}.

    That text tells how one graph's values compare with another's. So what a text gave in the graph that read it is expected in every other graph,
    too, as many times as large as the common text was there. Exporters leave out of a prompt graph what it does not need, which is most of the
    last layer: those matrices stand in `decode` alone. What the texts that `decode` did not read can add to them is taken from the matrices of
    their shape in the other layers: the rise of the largest value of them all."""
    out, unknown = {}, set()
    for key in dict.fromkeys(key for part in peaks.values() for key in part):
        graphs = [name for name, part in peaks.items() if key in part]
        out[key] = []
        for side in (0, 1):
            if any(common[name][key][side] == 0 != peaks[name][key][side] for name in graphs):
                unknown.add(key)
            rise = np.max([1.] + [peaks[name][key][side] / common[name][key][side] for name in graphs if common[name][key][side] != 0])
            out[key].append(np.max([np.max([common[name][key][side] for name in graphs]) * rise] + [peaks[name][key][side] for name in graphs]))
    shared = {key for key in out if sum(key in part for part in peaks.values()) > 1}
    for key in {key for part in peaks.values() if part.keys() & shared for key in part} - shared:
        graph = next(name for name, part in peaks.items() if key in part)
        both = shared & peaks[graph].keys()
        both = [k for k in both if found[k].shape == found[key].shape] or both
        for side in (0, 1):
            one, every = (np.max([values[k][side] for k in both]) for values in (peaks[graph], out))
            if one == 0 != every:
                unknown.add(key)
            elif every != 0:
                out[key][side] = out[key][side] * np.maximum(every / one, 1.)
    return {key: [float(v) for v in pair] for key, pair in out.items()}, unknown


def covers(model, places, one, two, ports, products=()):
    """Whether the first graph does for its tokens all that the second does for its own. `one` and `two` are (number of the graph, tokens), `ports` the pairs of their inputs and of their outputs.

    From the results of the second graph back, the operators are connected in the same way in both, and have the same options, matrices, scales and other numbers. Only what follows the number of
    tokens may differ: the shapes of results, whole numbers that grow or fall with the tokens, also by blocks of a fixed size, and a table of which the second graph has the first or the last rows, or that holds one value all over.
    `products`: operators of the second graph that must be among those."""
    (a, n), (b, m) = one, two
    a, b = model.subgraphs[a], model.subgraphs[b]
    made, making = ({int(t): i for i, op in enumerate(g.operators or ()) for t in op.outputs} for g in (a, b))
    plain = lambda v: v.tolist() if isinstance(v, np.ndarray) else v
    size = lambda t: [] if t.shape is None else plain(t.shape)  # some writers leave it out for a scalar
    moved = lambda x, y: x == y or abs(x - y) == abs(n - m) or any((x - k) * m == (y - k) * n for k in (0, 1))
    kind = lambda op: (model.operatorCodes[op.opcodeIndex].builtinCode, model.operatorCodes[op.opcodeIndex].customCode, plain(op.customOptions), len(op.inputs), len(op.outputs))

    def stored(t):
        """The numbers of a tensor, or the place of a matrix, which is not in memory. None for a tensor that is computed."""
        data = model.buffers[t.buffer].data
        return b"" if 0 in size(t) else np.asarray(data, "u1").tobytes() if data is not None and len(data) else places[t.buffer]

    def form(g, t):
        """What is the same for two tensors of any number of tokens: type, number of axes, and the scales."""
        q, out = t.quantization, (t.type, len(size(t)), bool(t.isVariable))
        if q is None:
            return *out, None, None, 0, None, 0, []
        blocks = [(size(x), x.type, stored(x)) for f in ("scales", "zeroPoints") if (i := getattr(q.details, f, -1)) >= 0 for x in [g.tensors[i]]]
        few = lambda v: None if v is None or not len(v) else plain(np.asarray(v))
        return *out, few(q.scale), few(q.zeroPoint), q.quantizedDimension, type(q.details), getattr(q.details, "blockSize", 0), blocks

    def same_numbers(s, t, shapes):
        x, y = stored(s), stored(t)
        if x is None or y is None:
            return False
        if x == y and size(s) == size(t):
            return True
        if not (isinstance(x, bytes) and isinstance(y, bytes) and s.type in PLAIN):
            return False
        x, y = (np.frombuffer(v, PLAIN[s.type]).reshape(size(u)) for v, u in ((x, s), (y, t)))
        if x.dtype.kind == "i":
            whole = [x.ravel().tolist(), y.ravel().tolist()]
            if whole in shapes or x.shape == y.shape and all(map(moved, *whole)):
                return True
        if x.size and y.size and (x == x.flat[0]).all() and (y == x.flat[0]).all():  # one value for every token, as the zeros that fill up a block
            return True
        parts = [tuple(slice(k) for k in y.shape), tuple(slice(-k, None) for k in y.shape)]
        return all(p >= q for p, q in zip(x.shape, y.shape, strict=True)) and any(np.array_equal(x[part], y, equal_nan=x.dtype.kind == "f") for part in parts)

    def same_options(p, q):
        for o, r in ((p.builtinOptions, q.builtinOptions), (p.builtinOptions2, q.builtinOptions2)):
            if type(o) is not type(r):
                return False
            for field, v in (vars(o) if o is not None else {}).items():
                v, w = plain(v), plain(getattr(r, field))
                if "ubgraphInd" in field or field in ("subgraph", "calledComputations"):  # it names graphs
                    v, w = (x if isinstance(x, list) else [x] if x is not None else [] for x in (v, w))
                    if len(v) != len(w) or not all(i == j or min(i, j) >= 0 and inside(i, j) for i, j in zip(v, w, strict=True)):
                        return False
                elif field != "newShape" and v != w:  # newShape stands in the shape of the result, too
                    return False
        return True

    def inside(i, j):
        x, y = model.subgraphs[i], model.subgraphs[j]
        sides = (x.inputs, y.inputs), (x.outputs, y.outputs)
        return all(len(u) == len(v) for u, v in sides) and covers(model, places, (i, n), (j, m), [[(int(s), int(t)) for s, t in zip(u, v, strict=True)] for u, v in sides])

    at, seen, look = {j: i for i, j in ports[0]}, set(), []  # at: {computed tensor of the second graph, or its input: the one of the first}

    def meet(i, j, shapes=()):
        if j in at:
            return at[j] == i
        if j in making and i in made:
            at[j] = i
            look.append((i, j))
            return True
        if min(i, j) < 0:  # an input that an operator does without
            return i == j
        return j not in making and i not in made and form(a, a.tensors[i]) == form(b, b.tensors[j]) and same_numbers(a.tensors[i], b.tensors[j], shapes)

    if not all(meet(i, j) for i, j in ports[1]):
        return False
    while look:
        i, j = look.pop()
        if making[j] in seen:
            continue
        seen.add(making[j])
        p, q = a.operators[made[i]], b.operators[making[j]]
        if kind(p) != kind(q) or not same_options(p, q):
            return False
        results = [(int(s), int(t)) for s, t in zip(p.outputs, q.outputs, strict=True)]
        if any(s != t if min(s, t) < 0 else at.setdefault(t, s) != s or form(a, a.tensors[s]) != form(b, b.tensors[t]) for s, t in results):
            return False
        shapes = [[size(g.tensors[x]) for g, x in ((a, s), (b, t))] for s, t in results if s >= 0]
        if not all(meet(int(s), int(t), shapes) for s, t in zip(p.inputs, q.inputs, strict=True)):
            return False
    return seen.issuperset(products)


def without_repeats(model, places, sizes, first, found):
    """The graphs of `sizes` without those whose work another one of them does, too, for another number of tokens (covers). Some files have twelve graphs, and most of the time went into the small
    ones. `decode` stays and the graphs in `first`. Of others that do the same work the largest stays."""
    sides = {s.signatureKey.decode(): (s.subgraphIndex, [{t.name: int(t.tensorIndex) for t in side} for side in (s.inputs, s.outputs)]) for s in model.signatureDefs}
    out = [n for n in dict.fromkeys((*first, "decode")) if n in sizes]
    for name in (n for n in sizes if n not in tuple(out)):
        (j, theirs), products = sides[name], {i for m in found.values() for i in m.places.get(name, ())}
        for other in out:
            i, ours = sides[other]
            if HEAD <= sizes[name] <= 256 and not HEAD <= sizes[other] <= 256:  # then nobody reads the BEGINNINGS in this way (readers)
                continue
            if any(name in m.places and other not in m.places for m in found.values()):  # a copy of its own of a matrix would get no value
                continue
            if all(y.keys() <= x.keys() for x, y in zip(ours, theirs, strict=True)) and ours[0].keys() == theirs[0].keys():
                if covers(model, places, (i, sizes[other]), (j, sizes[name]), [[(x[n], y[n]) for n in y] for x, y in zip(ours, theirs, strict=True)], products):
                    break
        else:
            out.append(name)
    return {name: size for name, size in sizes.items() if name in out}


def probe(model, places, used):
    """Adds the output to each graph. Returns {signature: [matrix for every pair of numbers in it]}."""
    codes = {}

    def code(kind):
        if kind not in codes:
            codes[kind] = next((i for i, c in enumerate(model.operatorCodes) if c.builtinCode == kind), len(model.operatorCodes))
            if codes[kind] == len(model.operatorCodes):
                model.operatorCodes.append(filled(tfl.OperatorCodeT(), builtinCode=kind, deprecatedBuiltinCode=min(kind, 127), version=1))
        return codes[kind]

    def numbers(g, values):
        model.buffers.append(filled(tfl.BufferT(), data=np.array(values, "<i4").view("u1")))
        return tensor(g, [len(values)], tfl.TensorType.INT32, len(model.buffers) - 1)

    def tensor(g, shape, kind=FLOAT, buffer=0):
        g.tensors.append(filled(tfl.TensorT(), shape=np.array(shape, "<i4"), type=kind, buffer=buffer, name=f"{OUTPUT}_{len(g.tensors)}".encode(), hasRank=True))
        return len(g.tensors) - 1

    def largest(ops, g, t, one, zero):
        """The largest size in a tensor. REDUCE_MAX passes over what is no number, and 0 times it is no number either, which a sum keeps."""
        shape = [int(n) for n in g.tensors[t].shape]
        axes, single = numbers(g, list(range(len(shape)))), [1] * len(shape)
        keep = lambda: filled(tfl.ReducerOptionsT(), keepDims=True)
        size = add(ops, OP.ABS, [t], tensor(g, shape), tfl.AbsOptionsT())
        top = add(ops, OP.REDUCE_MAX, [size, axes], tensor(g, single), keep())
        odd = add(ops, OP.SUM, [add(ops, OP.MUL, [t, zero], tensor(g, shape), tfl.MulOptionsT()), axes], tensor(g, single), keep())
        top = add(ops, OP.ADD, [top, odd], tensor(g, single), tfl.AddOptionsT())
        return add(ops, OP.RESHAPE, [top, one], tensor(g, [1]), filled(tfl.ReshapeOptionsT(), newShape=[1]))

    def add(ops, kind, inputs, output, options=None):
        op = filled(tfl.OperatorT(), opcodeIndex=code(kind), inputs=np.array(inputs, "<i4"), outputs=np.array([output], "<i4"))
        if options is not None:
            op.builtinOptionsType, op.builtinOptions = getattr(tfl.BuiltinOptions, type(options).__name__[:-1]), options
        ops.append(op)
        return output

    order = {}
    for s in model.signatureDefs:
        name = s.signatureKey.decode()
        if name not in used:  # an empty graph costs nothing
            g = model.subgraphs[s.subgraphIndex]
            g.operators, g.outputs, s.outputs = [], np.zeros(0, "<i4"), []
            continue
        at = {i: key for key, found in places.items() for i in found.get(name, ())}
        if not at:
            continue
        g, ops, ends, seen = model.subgraphs[s.subgraphIndex], [], [], {}
        one = numbers(g, [1])
        model.buffers.append(filled(tfl.BufferT(), data=np.zeros(4, "u1")))
        zero = tensor(g, [1], FLOAT, len(model.buffers) - 1)
        for i, op in enumerate(g.operators):
            ops.append(op)
            if i not in at:
                continue
            for t in (int(op.inputs[0]), int(op.outputs[0])):
                if t not in seen:
                    seen[t] = largest(ops, g, t, one, zero)
                ends.append(seen[t])
            order.setdefault(name, []).append(at[i])
        last = add(ops, OP.CONCATENATION, ends, tensor(g, [len(ends)]), filled(tfl.ConcatenationOptionsT(), axis=0))
        g.operators, g.outputs = ops, np.append(g.outputs, np.array([last], "<i4"))
        s.outputs.append(filled(tfl.TensorMapT(), name=OUTPUT.encode(), tensorIndex=last))
    return order


def bodies(op, turned=int):
    """The numbers of the graphs that an operator calls (the body of a composite operator or a loop, the branches of a condition), each replaced by turned(number)."""
    out = []
    for options in (op.builtinOptions, op.builtinOptions2):
        for field, value in (vars(options) if options is not None else {}).items():
            if (field.endswith("ubgraphIndex") or field == "subgraph") and value >= 0:
                out.append(turned(value))
                setattr(options, field, out[-1])
            elif (field.endswith("ubgraphIndices") or field == "calledComputations") and value is not None:
                out += (many := [turned(int(i)) for i in value])
                setattr(options, field, np.array(many, "<i4"))
    return out


def put_first(model, name):
    """Makes the graph of a signature the first one of the file, because LiteRT 2.5.0 computed it several times as fast there."""
    at = next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey.decode() == name)
    now = {0: at, at: 0}
    model.subgraphs[0], model.subgraphs[at] = model.subgraphs[at], model.subgraphs[0]
    for s in model.signatureDefs:
        s.subgraphIndex = now.get(s.subgraphIndex, s.subgraphIndex)
    for g in model.subgraphs:
        for op in g.operators or ():
            bodies(op, lambda i: now.get(i, i))


def texts(container, slots):
    """(two finished chats and running text in several languages, the BEGINNINGS), as the numbers of the tokens."""
    from .sixteen_read import samples, vocabulary

    pieces = samples(container, slots)
    vocab, cut, _ = vocabulary(container)
    pairs = json.loads(Path(__file__).with_name("sample_text.json").read_text("utf8"))
    out, room = [ids for name, ids in pieces.items() if name.startswith("chat")], min(slots, AT_ONCE)
    ids = cut("\n\n".join("\n".join(pair) for pair in pairs))[:TOKENS]
    step = max(1, room - len(vocab.beginning))
    return out + [vocab.beginning + ids[i:i + step] for i in range(0, len(ids), step)], [vocab.beginning + cut(text) for text in BEGINNINGS]


def identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns]


def run(interpreter, into, inputs):
    """One call of the first graph. The states stand in its inputs already."""
    for name, value in inputs.items():
        interpreter.tensor(into[name])()[...] = value
    interpreter.invoke()


def written_at(call, size, slots):
    """{state: axis} for the states to which a graph does one thing: it writes one part of a fixed size into them, as many places of the context as it reads tokens."""
    into, out, made = dict(call.inputs), {}, {t: op for op in call.graph.operators for t in op.outputs}
    for port, t in call.outputs:
        g, op, outside = call.graph, made.get(t), lambda x: x
        if op is not None and op.body is not None:  # as the cache update of an export: look at the operators it stands for
            g = g.skim.graph(op.body)
            t, outside = g.outputs[op.outputs.index(t)], dict(zip(g.table.numbers(1).tolist(), op.inputs, strict=False)).get
            op = next((x for x in g.operators if t in x.outputs), None)
        if port in into and op is not None and op.code == "DYNAMIC_UPDATE_SLICE" and outside(op.inputs[0]) == into[port]:
            pairs = [(int(a), int(b)) for a, b in zip(*(g.shape(x) for x in op.inputs[:2]), strict=True)]
            fixed = all((g._tensors[x].numbers(7) >= 0).all() for x in op.inputs[:2])  # shape_signature: -1 for a size that is known only in a run
            if fixed and [(a, b) for a, b in pairs if a != b] == [(slots, size)]:
                out[port] = pairs.index((slots, size))
    return out


def carry(old, new, start, size, axis):
    """Makes the new state the old one. With an `axis` (written_at) the graph wrote `size` places in one piece: where each place of this call's tokens has changed, no other place has, and only these are copied.
    What was no number before does not count as changed."""
    here = None if axis is None else (slice(None),) * axis + (slice(start, start + size),)
    if here is None or not ((old[here] != new[here]) & (old[here] == old[here])).any(axis=tuple(d for d in range(old.ndim) if d != axis)).all():
        here = ...
    old[here] = new[here]


def kept(state):
    """(shape, place, the part of a state that is not zero): a cache with room for 32,768 tokens took 1.6 GB for every text that another graph goes on with."""
    full = [np.flatnonzero(state.any(axis=tuple(d for d in range(state.ndim) if d != axis))) for axis in range(state.ndim)]
    place = tuple(slice(int(at[0]), int(at[-1]) + 1) if len(at) else slice(0) for at in full)
    return state.shape, place, state[place].copy()


def measure(path, threads, folder, tell):
    """Runs in a process of its own: a crash of the library is an answer too. `folder`: for the copy, and the caller removes it."""
    from types import SimpleNamespace

    from ai_edge_litert.interpreter import Interpreter

    from . import embedder
    from .check_run import look_up
    from .container import Container
    from .inplace import find_decoder
    from .old_graph import Model
    from .regraph import written
    from .run_inplace import given, whole_graph
    from .sixteen import Weight
    from .skim import Skim

    container = Container(path)
    skim = Skim(Model(container.source, find_decoder(container).begin))
    found, decode = products(skim), skim.signatures["decode"]
    whole, short, sizes, hidden = used_graphs(skim, found)
    ready = whole_graph(container)
    shape_of = {name: [int(n) for n in decode.graph.shape(t)] for name, t in (*decode.inputs, *decode.outputs)}
    vocab, slots = shape_of["logits"][-1], max(shape_of["mask"])
    size = sizes[whole]
    rest = slots - size * min(-(-TOKENS // size), slots // size)  # the last places of the context, where no whole call of the longest graph fits
    last = max((n for n in sizes if sizes[n] <= min(rest, size)), key=sizes.get, default=whole)
    sizes = without_repeats(*ready, sizes, (whole, last), found)
    every, starts = (graphs | {n} & sizes.keys() for graphs, n in zip(readers(found, sizes), (whole, short), strict=True))  # `short` goes only if another one that reads the BEGINNINGS does its work
    wide = [int(call.graph.shape(t)[-1]) for name, call in skim.signatures.items() if name in sizes for port, t in call.inputs if port == "embeddings"]
    table = Weight(embedder.table_of(container, SimpleNamespace(vocab=vocab, hidden=wide[0])), None, False) if wide else None
    long, beginnings = texts(container, slots)
    deep = long[max(range(len(long)), key=lambda i: len(long[i]))]  # the text that goes farthest into the context
    peaks, common, count, made_up, behind = {}, {}, 0, set(), []  # behind: texts that other graphs go on with, and the states there
    near = lambda size, tokens: size * max(1, min(-(-tokens // size), slots // size))  # the tokens of whole calls
    reach = near(sizes[whole], len(deep))  # as far as every graph reads that text
    file = Path(folder) / "graph.tflite"
    for name, size in sizes.items():  # one after the other: the library unpacks the weights anew for every graph
        (model, places), ready = ready or whole_graph(container), None
        order = probe(model, {key: m.places for key, m in found.items()}, {name: size}).get(name)
        if not order:
            continue
        put_first(model, name)
        signature = next(s for s in model.signatureDefs if s.signatureKey.decode() == name)
        into, out_of = ({t.name.decode(): t.tensorIndex for t in side} for side in (signature.inputs, signature.outputs))
        places += [None] * (len(model.buffers) - len(places))
        with open(file, "wb") as f:
            f.writelines(written(model, places))
        del model, places, signature
        interpreter = Interpreter(model_path=str(file), num_threads=threads)
        interpreter.allocate_tensors()
        here = lambda tensor: interpreter.tensor(tensor)()  # the library's own memory: nobody may hold it while the graph runs
        by_number = {d["index"]: d for d in interpreter.get_input_details()}
        own = [n for n in into if n in out_of]
        forms = {n: (tuple(by_number[into[n]]["shape"]), np.dtype(by_number[into[n]]["dtype"])) for n in own}
        axes, details = written_at(skim.signatures[name], size, slots), {n: by_number[i] for n, i in into.items() if n not in out_of}
        crossed = {n for n in own if out_of[n] != into[n] and out_of[n] in into.values()}  # such an output is the input of another state, which is written, too
        fits = lambda x: all(n in x[3] and (x[3][n][0], x[3][n][2].dtype) == forms[n] for n in own)
        on = next((x for x in behind if x[0] is deep and fits(x) and x[1] + size <= slots), None)
        mine, same = ({key: [0., 0.] for key in order} for _ in range(2))
        peaks[name], common[name] = mine, same
        runs = [(deep, 0, near(size, TOKENS if name == whole else len(deep)) if name in every else near(size, reach), None)]
        if name in every:
            runs += [(ids, 0, near(size, len(ids)), None) for ids in long if ids is not deep]
        if name in (*starts, "decode"):  # `decode` the first words only, unless nobody else reads them
            runs += [(ids, 0, near(size, len(ids)) if size > 1 else min(slots, max(HEAD, len(ids) if name in starts else 0)), None) for ids in beginnings]
        if name == "decode":  # a state of another shape can not be handed on: then the text is read again
            runs += [x if fits(x) else (x[0], 0, x[2], None) for x in behind]
        elif on:
            runs.append((deep, on[1], on[1] + size, on[3]))
        for text, (given_ids, first, end, states) in enumerate(runs):
            ids = (given_ids * ((end + HEAD) // len(given_ids) + 1))[:end + HEAD]  # a text that does not fill its graph starts again
            for n in own:
                here(into[n])[...] = 0
                if states:
                    _, place, part = states[n]
                    here(into[n])[place] = part
            # Others go on with the states of a prompt: where its calls do not reach the end of a text, as a reply to a chat, and deep in the longest text
            rest, known = name == whole and (end < len(given_ids) or given_ids is long[0]), any(x[0] is deep for x in behind)
            goes_on = name != "decode" and (rest or given_ids is deep and not known)
            stops = [n for n in range(first + size, end + 1, size) if n < slots and (n + HEAD <= slots or n < len(given_ids))] if goes_on else []
            for start in range(first, end - size + 1, size):
                inputs, _ = given(details, {}, start, vocab, made_up)
                now = np.array(ids[start:start + size], "i4")
                for port in ("tokens", "token_ids"):
                    if port in inputs:
                        inputs[port] = now.reshape(inputs[port].shape).astype(inputs[port].dtype)
                if "embeddings" in inputs:
                    inputs["embeddings"] = look_up(table, now).reshape(inputs["embeddings"].shape).astype("f4")
                    made_up.discard("embeddings")
                if "mask" in inputs and inputs["mask"].dtype.kind == "f":
                    inputs["mask"] = np.maximum(inputs["mask"], inputs["mask"].dtype.type(MASKED))
                run(interpreter, into, inputs)
                for key, (x, y) in zip(order, here(out_of[OUTPUT]).reshape(-1, 2).tolist(), strict=True):
                    mine[key] = np.maximum(mine[key], (x, y)).tolist()  # unlike max() this keeps what is no number
                    if text == 0 and start < reach:
                        same[key] = np.maximum(same[key], (x, y)).tolist()
                before = {n: here(out_of[n]).copy() for n in crossed}
                for n in own:
                    state = before[n] if n in before else here(out_of[n])
                    if (state.shape, state.dtype) != forms[n]:  # the call can settle the shape
                        raise ValueError(f"{name} gives the state {n} in another form than it takes it.")
                    carry(here(into[n]), state, start, size, axes.get(n))
                    del state
                count, last = count + size, start + size
                if stops and last == stops[-1]:
                    behind.append((given_ids, last, min(slots, max(last + HEAD, len(given_ids))), {n: kept(here(into[n])) for n in own}))
            tell({"read": end})
        del interpreter
    values, unknown = together(peaks, common, found)
    tell({"tokens": count, "made_up": sorted(made_up), "hidden": [[*key] for key in hidden | unknown],
          "peaks": [[*key, *pair] for key, pair in values.items()], "file_identity": identity(container.source.stat)})


def read(path, threads, *, opened=None):
    """({matrix: (into, out of)}, tokens read, the matrices that were not seen in every use). Raises Refused where the decoder does not run here, because nothing is decided without the numbers."""
    from .check_stopped import run_checked
    from .run_inplace import LOG
    from .sixteen_read import same_file

    with tempfile.TemporaryDirectory(prefix="fast-largest-") as folder:  # here, so that it also goes when the other process is killed
        call = [sys.executable, "-m", __name__, str(Path(path).absolute()), str(threads), folder]
        done = run_checked(subprocess.run, call, capture_output=True, cwd=Path(__file__).resolve().parents[1])
    lines = [json.loads(x) for x in done.stdout.splitlines() if x.startswith("{")]
    if done.returncode or not lines or "peaks" not in lines[-1]:
        errors = [x for x in done.stderr.splitlines() if x.strip() and not LOG.match(x)] or ["no message"]
        raise Unusable(f"The largest values could not be read, because the decoder does not run on this CPU: {errors[-1][:300]}")
    last = lines[-1]
    if opened is not None:
        if last["file_identity"] != identity(opened):
            raise Refused("The model file changed during the check. Run it again on a file that stays in place and unchanged.")
        same_file(path, opened)
    if last["made_up"]:
        raise Refused(f"The largest values could not be read, because this tool does not know the input {last['made_up'][0]}.")
    return {tuple(key): (x, y) for *key, x, y in last["peaks"]}, last["tokens"], {tuple(key) for key in last["hidden"]}


if __name__ == "__main__":
    measure(sys.argv[1], int(sys.argv[2]), sys.argv[3], lambda line: print(json.dumps(line), flush=True))

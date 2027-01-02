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
    """(the graph for whole texts, the graph for beginnings, {signature: tokens} of all that run, the matrices in a graph that does not run).

    Only graphs with such a product count. Whole texts go through the largest prompt graph of at most AT_ONCE tokens (the smallest one if all are
    larger), beginnings through the smallest of HEAD to 4 * HEAD tokens (`decode` if there is none). Each graph may cut, scale or connect the same
    matrices in its own way, so all of them run, `decode` last, and read one text in common (together)."""
    places = {name for m in found.values() for name in m.places}
    sizes = {name: call.tokens for name, call in skim.signatures.items() if name in places and name.startswith("prefill") and call.tokens}
    whole = max((n for n in sizes if sizes[n] <= AT_ONCE), key=sizes.get, default=min(sizes, key=sizes.get, default="decode"))
    short = min((n for n in sizes if HEAD <= sizes[n] <= 4 * HEAD), key=sizes.get, default="decode" if "decode" in places else whole)
    used = {n: sizes.get(n, 1) for n in (whole, *sorted(sizes, key=sizes.get, reverse=True), "decode") if n in places}
    return whole, short, used, {key for key, m in found.items() if not m.places.keys() <= used.keys()}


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
    shape_of = {name: [int(n) for n in decode.graph.shape(t)] for name, t in (*decode.inputs, *decode.outputs)}
    vocab, slots = shape_of["logits"][-1], max(shape_of["mask"])
    wide = [int(call.graph.shape(t)[-1]) for name, call in skim.signatures.items() if name in sizes for port, t in call.inputs if port == "embeddings"]
    table = Weight(embedder.table_of(container, SimpleNamespace(vocab=vocab, hidden=wide[0])), None, False) if wide else None
    long, beginnings = texts(container, slots)
    deep = long[max(range(len(long)), key=lambda i: len(long[i]))]  # the text that goes farthest into the context
    peaks, common, count, made_up, behind = {}, {}, 0, set(), []  # behind: texts that other graphs go on with, and the states there
    near = lambda size, tokens: size * max(1, min(-(-tokens // size), slots // size))  # the tokens of whole calls
    reach = near(sizes[whole], len(deep))  # as far as every graph reads that text
    file = Path(folder) / "graph.tflite"
    for name, size in sizes.items():  # one after the other: the library unpacks the weights anew for every graph
        model, places = whole_graph(container)
        order = probe(model, {key: m.places for key, m in found.items()}, {name: size}).get(name)
        if not order:
            continue
        put_first(model, name)
        places += [None] * (len(model.buffers) - len(places))
        with open(file, "wb") as f:
            f.writelines(written(model, places))
        del model, places
        interpreter = Interpreter(model_path=str(file), num_threads=threads)
        call, ports = interpreter.get_signature_runner(name), interpreter.get_signature_list()[name]
        details = call.get_input_details()
        own = [n for n in ports["inputs"] if n in ports["outputs"]]
        fits = lambda x: all(n in x[3] and x[3][n].shape == tuple(details[n]["shape"]) for n in own)
        on = next((x for x in behind if x[0] is deep and fits(x) and x[1] + size <= slots), None)
        mine, same = ({key: [0., 0.] for key in order} for _ in range(2))
        peaks[name], common[name] = mine, same
        runs = [(deep, 0, near(size, TOKENS if name == whole else reach), None)]
        alone = not any(name in m.places and len(m.places.keys() & sizes.keys()) > 1 for m in found.values())  # it shares no matrix: nothing tells of it but itself
        if name == whole or alone:
            runs += [(ids, 0, near(size, len(ids)), None) for ids in long if ids is not deep]
        if name in (short, "decode") or alone:  # `decode` the first words only, unless nobody else reads them
            runs += [(ids, 0, near(size, len(ids)) if size > 1 else min(slots, max(HEAD, len(ids) if name == short or alone else 0)), None) for ids in beginnings]
        if name == "decode":  # a state of another shape can not be handed on: then the text is read again
            runs += [x if fits(x) else (x[0], 0, x[2], None) for x in behind]
        elif on:
            runs.append((deep, on[1], on[1] + size, on[3]))
        for text, (given_ids, first, end, states) in enumerate(runs):
            left, ids = None, (given_ids * ((end + HEAD) // len(given_ids) + 1))[:end + HEAD]  # a text that does not fill its graph starts again
            states = {n: states[n] for n in own} if states else {n: np.zeros(details[n]["shape"], details[n]["dtype"]) for n in own}
            for start in range(first, end - size + 1, size):
                inputs, _ = given(details, states, start, vocab, made_up)
                now = np.array(ids[start:start + size], "i4")
                for port in ("tokens", "token_ids"):
                    if port in inputs:
                        inputs[port] = now.reshape(inputs[port].shape).astype(inputs[port].dtype)
                if "embeddings" in inputs:
                    inputs["embeddings"] = look_up(table, now).reshape(inputs["embeddings"].shape).astype("f4")
                    made_up.discard("embeddings")
                if "mask" in inputs and inputs["mask"].dtype.kind == "f":
                    inputs["mask"] = np.maximum(inputs["mask"], inputs["mask"].dtype.type(MASKED))
                outputs = call(**inputs)
                for key, (x, y) in zip(order, outputs[OUTPUT].reshape(-1, 2).tolist(), strict=True):
                    mine[key] = np.maximum(mine[key], (x, y)).tolist()  # unlike max() this keeps what is no number
                    if text == 0 and start < reach:
                        same[key] = np.maximum(same[key], (x, y)).tolist()
                states, count, last = {n: outputs[n] for n in own}, count + size, start + size
                if last < slots and (last + HEAD <= slots or last < len(given_ids)):
                    left = given_ids, last, min(slots, max(last + HEAD, len(given_ids))), states
            # Others go on with the states of a prompt: where its calls do not reach the end of a text, as a reply to a chat, and deep in the longest text
            rest, known = name == whole and (end < len(given_ids) or given_ids is long[0]), any(x[0] is deep for x in behind)
            if left and name != "decode" and (rest or given_ids is deep and not known):
                behind.append(left)
            tell({"read": end})
        del interpreter, call
    values, unknown = together(peaks, common, found)
    tell({"tokens": count, "made_up": sorted(made_up), "hidden": [[*key] for key in hidden | unknown], "peaks": [[*key, *pair] for key, pair in values.items()]})


def read(path, threads):
    """({matrix: (into, out of)}, tokens read, the matrices that were not seen in every use). Raises Refused where the decoder does not run here, because nothing is decided without the numbers."""
    from .check_stopped import run_checked
    from .run_inplace import LOG

    with tempfile.TemporaryDirectory(prefix="fast-largest-") as folder:  # here, so that it also goes when the other process is killed
        call = [sys.executable, "-m", __name__, str(Path(path).absolute()), str(threads), folder]
        done = run_checked(subprocess.run, call, capture_output=True, cwd=Path(__file__).resolve().parents[1])
    lines = [json.loads(x) for x in done.stdout.splitlines() if x.startswith("{")]
    if done.returncode or not lines or "peaks" not in lines[-1]:
        errors = [x for x in done.stderr.splitlines() if x.strip() and not LOG.match(x)] or ["no message"]
        raise Unusable(f"The largest values could not be read, because the decoder does not run on this CPU: {errors[-1][:300]}")
    last = lines[-1]
    if last["made_up"]:
        raise Refused(f"The largest values could not be read, because this tool does not know the input {last['made_up'][0]}.")
    return {tuple(key): (x, y) for *key, x, y in last["peaks"]}, last["tokens"], {tuple(key) for key in last["hidden"]}


if __name__ == "__main__":
    measure(sys.argv[1], int(sys.argv[2]), sys.argv[3], lambda line: print(json.dumps(line), flush=True))

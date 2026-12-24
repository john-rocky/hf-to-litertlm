"""Compares two TFLite graphs operator by operator: python same_graph.py [--run-bodies] ONE TWO [ONE TWO ...]

Equal means: the same signatures with the same ports, and in each the same operators with the same versions, options, attributes, inputs
and constants, down into the bodies of the composites. Every field of the schema that is set counts, also one that this program does not
know: scales, a rank, an open axis, a shape that is not written, an input that a body does not read, and whatever nothing uses: a tensor, an
operator code, a graph. A runtime may refuse a file for each of them.
Weights are compared by name, and by their numbers where the file holds them; numbers outside of the graph are compared by their place.

What does not count, because it does not change what is computed:
    names and numbers of tensors, graphs and buffers, a table of quantization without entries, a field that spells out 0
    the order of the signatures, and of operators that do not depend on each other, in a body as well: the report says "in another order"
    the description and the metadata of the model: the report names them where they differ

With --run-bodies the two graphs may come from different programs. Outside of the bodies the same operators must stand in both, but
    a weight may have two names: it goes by the place where it is first read, and one table of names has to fit all layers
    options and attributes that only spell out their defaults may be missing, and so may the empty shape of a scalar
    bodies that are not the same operator by operator are run on a CPU with the same random inputs, and must give the same bits

A file may be packed with gzip. Exit code 0: every pair is equal. The numbers are not looked at here, see same_answers.py.
"""
import gzip
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

CODES = {v: k for k, v in vars(tfl.BuiltinOperator).items() if isinstance(v, int)}
KINDS = {v: k.lower() for k, v in vars(flexbuffers.Type).items() if isinstance(v, int)}  # how an attribute is stored: int, uint, bool ...
FLOAT32, INT32, INT64, BOOL = (getattr(tfl.TensorType, k) for k in ("FLOAT32", "INT32", "INT64", "BOOL"))
NUMPY = {FLOAT32: "<f4", INT32: "<i4", INT64: "<i8", BOOL: "?"}
DEFAULTS = {("odml.cache_update", "is_ring_buffer"): False}
WEIGHT = "weight:"
# Fields that only name or number something, and those that the code below compares by itself. All others count wherever they are set.
LEFT_OUT = {
    "ModelT": "description operatorCodes subgraphs buffers signatureDefs metadata metadataBuffer externalBuffers externalBufferGroups",
    "SubGraphT": "tensors inputs outputs operators name debugMetadataIndex",
    "OperatorCodeT": "builtinCode deprecatedBuiltinCode",
    "OperatorT": "opcodeIndex inputs outputs builtinOptions builtinOptionsType builtinOptions2 builtinOptions2Type debugMetadataIndex",
    "StableHLOCompositeOptionsT": "name decompositionSubgraphIndex compositeAttributes",
    "TensorT": "name shape type hasRank buffer externalBuffer",
    "BlockwiseQuantizationT": "scales zeroPoints",
    "ExternalBufferT": "id group",
}


def plain(x):
    """A value of the schema as something that can be compared and printed."""
    if isinstance(x, bytes):
        return x.decode()
    if isinstance(x, np.ndarray):
        return tuple(x.tolist())
    if isinstance(x, (list, tuple)):
        return tuple(map(plain, x))
    if hasattr(x, "__dict__"):
        return x.__class__.__name__, tuple(sorted((k, plain(v)) for k, v in vars(x).items()))
    return x


def stated(x):
    """The fields of an object that say something, without those in LEFT_OUT. A field that is missing, 0 or empty says nothing."""
    if hasattr(x, "__dict__"):
        left_out = LEFT_OUT.get(type(x).__name__, "").split()
        return tuple((k, v) for k, y in sorted(vars(x).items()) if k not in left_out and (v := stated(y)))
    if isinstance(x, (list, tuple, np.ndarray)):
        return tuple(map(stated, x)) if len(x) else ()
    return x.item() if isinstance(x, np.generic) else x


def key(x):
    return hashlib.sha256(x if isinstance(x, bytes) else repr(x).encode()).hexdigest()[:20]


def composite(o):
    """The name of a composite, and an empty one for any other operator."""
    return o.builtinOptions2.name.decode() if isinstance(o.builtinOptions2, tfl.StableHLOCompositeOptionsT) else ""


class Operator:
    """One operator. Its key stands for everything it computes: its own settings and, through the keys of its inputs, all before it."""

    def __init__(self, name, settings, inputs, outputs, body, source, loose):
        self.name, self.settings, self.inputs, self.outputs, self.body, self.source = name, settings, inputs, outputs, body, source
        self.key = key((name, settings, inputs, outputs, body.key if body and not loose else None))


class Listing:
    """The operators of a graph. `key` does not depend on their order, `order` does, down into the bodies unless they are only run."""

    def __init__(self, operators, inputs, outputs, unused, graph, loose):
        self.operators, self.inputs, self.outputs, self.unused, self.graph = operators, inputs, outputs, unused, graph
        self.key = key((sorted(o.key for o in operators), inputs, outputs, unused, stated(graph)))
        self.order = key([(o.key, o.body.order if o.body and not loose else "") for o in operators])


class Reader:
    def __init__(self, path, loose=False):
        data = Path(path).read_bytes()
        self.file = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        self.m = tfl.ModelT.InitFromPackedBuf(self.file, 0)
        self.loose, self.bodies, self.codes = loose, {}, set()
        self.weights = {}  # {name: (its number, its data)} in the order in which they are read, for --run-bodies

    # Tensors

    def data(self, t):
        """The bytes behind a tensor. They may lie in the file behind the graph, as those of large files do."""
        b = self.m.buffers[t.buffer]
        if b.offset > 1:
            if b.offset + b.size > len(self.file):
                raise SystemExit(f"{t.name.decode()}: its numbers should lie at {b.offset}, behind the end of the file")
            return self.file[b.offset : b.offset + b.size]
        return b"" if b.data is None else bytes(b.data)

    def shape(self, t):
        """None for a scalar whose empty shape is not written: some runtimes refuse such a graph, others do not mind."""
        return (() if self.loose else None) if t.shape is None else tuple(map(int, t.shape))

    def kind(self, g, t):
        """What a tensor is, apart from its numbers: shape, type, and whatever else is stated, such as scales or an open axis."""
        details = t.quantization and t.quantization.details
        more = stated(t) if t.hasRank else (*stated(t), "no rank")
        if hasattr(details, "scales"):  # numbers of tensors
            more += tuple(self.source(g.tensors[i]) for i in (details.scales, details.zeroPoints) if i >= 0)
        return self.shape(t), t.type, *more

    def outside(self, t):
        """The place of numbers that lie outside of the graph."""
        x = next(x for x in self.m.externalBuffers if x.id == t.externalBuffer)
        return f"{stated(x)} of {self.m.externalBufferGroups[x.group].name.decode()}"

    def source(self, t):
        """What stands for a tensor that no operator makes: a weight, or the numbers of a constant."""
        name, data = t.name.decode(), self.data(t)
        name = name if name.startswith(WEIGHT) else ""
        if self.loose:
            if name := name or (f"outside {t.externalBuffer}" if t.externalBuffer else f"buffer {t.buffer}" if len(data) > 4096 else ""):
                return f"weight {self.weights.setdefault(name, (len(self.weights), key(data) if data else None))[0]}"
        elif name or t.externalBuffer:
            return ", ".join(filter(None, (name, t.externalBuffer and self.outside(t), data and f"numbers {key(data)}")))
        if not t.buffer:
            return "no data"
        numbers = np.frombuffer(data, NUMPY.get(t.type, "u1"))
        return f"constant {numbers.tolist() if numbers.size <= 8 else key(data)}"

    # Operators

    def body(self, index):
        if index not in self.bodies:
            g, loose, self.loose = self.m.subgraphs[index], self.loose, False
            self.bodies[index] = self.listing(g, {int(x): f"input {i}" for i, x in enumerate(g.inputs)})
            self.loose = loose
        return self.bodies[index]

    def attributes(self, o):
        """(name, how it is stored, value) for each attribute of a composite."""
        root = flexbuffers.GetRoot(bytes(bytearray(o.builtinOptions2.compositeAttributes)))
        found = tuple((k, KINDS[root.AsMap[k]._type], v) for k, v in sorted(root.Value.items()))
        return tuple(x for x in found if DEFAULTS.get((composite(o), x[0])) is not x[2]) if self.loose else found

    def settings(self, name, o, code, made):
        options = plain(o.builtinOptions)
        if self.loose and options is not None:
            shape = getattr(o.builtinOptions, "newShape", None)  # a RESHAPE may say its shape a second time there
            if options == plain(type(o.builtinOptions)()) or name == "RESHAPE" and plain(shape) == made[0][0]:
                options = None
        return stated(code), options, self.attributes(o) if composite(o) else (), stated(o.builtinOptions2), stated(o)

    def listing(self, g, names):
        """`names` gives the inputs of the graph; every other value is named by the operator that makes it."""
        fixed = set()

        def value(x):
            t = g.tensors[x]
            if x not in names:
                names[x] = self.source(t)
                fixed.add(x)
            over = "" if x in fixed or not self.data(t) else ", over numbers of the file"
            return names[x] + over, *self.kind(g, t)

        inputs = tuple((names.get(int(x), "no port"), *self.kind(g, g.tensors[x])) for x in g.inputs)
        operators = []
        for o in g.operators:
            self.codes.add(o.opcodeIndex)
            code, reads = self.m.operatorCodes[o.opcodeIndex], [int(x) for x in o.inputs]
            name = CODES[max(code.builtinCode, code.deprecatedBuiltinCode)]
            if composite(o):
                name = composite(o) if name == "STABLEHLO_COMPOSITE" else f"{composite(o)} as {name}"
            made = tuple(self.kind(g, g.tensors[x]) for x in o.outputs)
            settings = self.settings(name, o, code, made)
            body = self.body(o.builtinOptions2.decompositionSubgraphIndex) if composite(o) else None
            operator = Operator(name, settings, tuple(value(x) if x >= 0 else None for x in reads), made, body, (g, o), self.loose)
            for i, x in enumerate(o.outputs):
                names[int(x)] = f"{operator.key}.{i}"
            operators.append(operator)
        outputs = tuple(value(int(x)) for x in g.outputs)
        unused = () if self.loose else tuple(sorted(str((self.source(t), *self.kind(g, t))) for i, t in enumerate(g.tensors) if i not in names))
        return Listing(operators, inputs, outputs, unused, g, self.loose)

    def signatures(self):
        """{name: (ports, listing, {output port: what makes it})}"""
        out = {}
        for s in sorted(self.m.signatureDefs, key=lambda s: s.signatureKey != b"decode"):  # decode reads every weight
            g, name = self.m.subgraphs[s.subgraphIndex], s.signatureKey.decode()
            ports = Counter((side, p.name.decode(), *self.kind(g, g.tensors[p.tensorIndex])) for side in ("inputs", "outputs") for p in getattr(s, side))
            names = {int(p.tensorIndex): "port " + p.name.decode() for p in s.inputs}
            listing = self.listing(g, names)
            while name in out:
                name += " again"
            out[name] = ports, listing, {p.name.decode(): names[int(p.tensorIndex)] for p in s.outputs}
        return out

    def beside(self):
        """What the model holds beside the graphs that its signatures reach. To be asked after `signatures`."""
        reached = {s.subgraphIndex for s in self.m.signatureDefs} | set(self.bodies)
        others = sorted(self.body(i).key for i in range(len(self.m.subgraphs)) if i not in reached)
        codes = sorted(str((CODES[max(c.builtinCode, c.deprecatedBuiltinCode)], *stated(c))) for i, c in enumerate(self.m.operatorCodes) if i not in self.codes)
        return {"the model": stated(self.m), "graphs that no signature reaches": others, "operator codes that no operator uses": codes}

    def notes(self):
        """What is written about the model and does not change it."""
        metadata = {f"metadata {x.name.decode()}": key(self.data(x)) for x in self.m.metadata or []}
        return {"description": (self.m.description or b"").decode()} | metadata


def first_difference(a, b, where):
    """The first operator of `a` that `b` does not have although it has everything in front of it."""
    known = {o.key for o in b.operators}
    ours = {o.key for o in a.operators}
    for i, x in enumerate(a.operators):
        if x.key in known or any(v and v[0][:20] in ours - known for v in x.inputs):
            continue
        place = f"{where}, operator {i} of {len(a.operators)}, {x.name}"
        near = [y for y in b.operators if y.name == x.name and y.key not in ours]
        if not near:
            return f"{place}: nothing like it"
        y = max(near, key=lambda y: (y.inputs == x.inputs) + (y.settings == x.settings) + (y.outputs == x.outputs))
        if x.body and (x.settings, x.inputs, x.outputs) == (y.settings, y.inputs, y.outputs):
            return first_difference(x.body, y.body, place + ", body")
        for what in ("settings", "inputs", "outputs"):
            p, q = getattr(x, what), getattr(y, what)
            if p != q:
                return f"{place}: {what} {apart(p, q)}"
    if more := Counter(o.name for o in b.operators if o.key not in ours):
        return f"{where}: {len(a.operators)} and {len(b.operators)} operators; only in the second: {dict(more)}"
    for what, name in (("inputs", "inputs of the graph"), ("outputs", "outputs of the graph"), ("unused", "tensors that nothing uses")):
        if getattr(a, what) != getattr(b, what):
            return f"{where}, {name}: {apart(getattr(a, what), getattr(b, what))}"
    return f"{where}: {len(a.operators)} and {len(b.operators)} operators, some of them more than once, or its results in other ports"


def apart(p, q):
    p, q = next(((i, j) for i, j in zip_longest(p, q, fillvalue="nothing") if i != j), (p, q))
    return f"{str(p)[:200]} / {str(q)[:200]}"


def compare(one, two):
    """The differences, and whether the operators stand in the same order. `one` and `two` are what Reader.signatures gives."""
    if set(one) != set(two):
        return [f"signatures {list(one)} / {list(two)}"], False
    faults, same_order = [], True
    for name, (ports, x, results) in one.items():
        ports2, y, results2 = two[name]
        if ports != ports2:
            faults.append(f"{name}: ports differ: {sorted(ports - ports2, key=str)[:3]} / {sorted(ports2 - ports, key=str)[:3]}")
        if x.key != y.key or results != results2:
            faults.append(first_difference(x, y, name))
        same_order &= x.order == y.order
    return faults, same_order


# Graphs from different programs


def same_weights(one, two):
    """Whether the weights that were read at the same places are the same ones: (what differs, lines for the report)."""
    faults, table = [], {}
    for (p, (_, a)), (q, (_, b)) in zip(one.weights.items(), two.weights.items()):
        if a and b and a != b:
            faults.append(f"the numbers of a weight differ: {p} / {q}")
        if not (p.startswith(WEIGHT) and q.startswith(WEIGHT)):
            table["weights without a name, which go by their places alone"] = ""
            continue
        x, y = (re.sub(r"\d+", "N", name[len(WEIGHT) :]) for name in (p, q))
        moved = p != q and (p in two.weights or q in one.weights)  # a name that the other graph has too, at another place
        if moved or table.setdefault(x, y) != y or re.findall(r"\d+", p) != re.findall(r"\d+", q):
            faults.append(f"{p} stands where the other graph has {q}")
    if len(set(table.values())) < len(table):
        faults.append("two weights of one graph have the same name in the other")
    names = [f"{x} = {y}" if y else x for x, y in table.items() if x != y]
    return faults, [f"names of the weights: {', '.join(names)}"] if names else []


# What a body is run with: the size of the random numbers, the share of the slots that a mask opens (None: a single one), and whether the
# positions are the last ones of the cache. Scores below -10,000 with one open slot show a mask that is too weak, small numbers show an epsilon,
# and a row without any open slot, as padding has it, shows a mask of minus infinity.
TRIALS = (50.0, None, False), (0.003, 0.6, False), (3.0, 0.0, True)


def called_by(graphs, i):
    """The numbers of the graphs that graph `i` needs: its own, and those of the composites inside it."""
    inner = (o.builtinOptions2 for o in graphs[i].operators)
    return {i}.union(*(called_by(graphs, c.decompositionSubgraphIndex) for c in inner if c is not None))


def run_body(reader, operator, trials):
    """Runs a body as a model of its own, once for each list of inputs, and returns all results. A composite inside it finds its body by
    number, so every graph keeps its place. The body takes the shapes that its operator has, as it does in a runtime."""
    from ai_edge_litert.interpreter import Interpreter
    from fast.graph import packed

    graphs = reader.m.subgraphs
    needed = called_by(graphs, next(i for i, g in enumerate(graphs) if g is operator.body.graph))
    empty = tfl.SubGraphT()
    empty.tensors, empty.inputs, empty.outputs, empty.operators = [], [], [], []
    graphs = [g if i in needed else empty for i, g in enumerate(graphs)]
    graphs[0] = operator.body.graph  # the first graph is the one that runs; in a decoder it is a signature, which no composite calls
    m = tfl.ModelT()
    m.version, m.operatorCodes, m.subgraphs, m.buffers = 3, reader.m.operatorCodes, graphs, reader.m.buffers
    run, results = Interpreter(model_content=packed(m, b"TFL3"), num_threads=2), []
    places = [d["index"] for d in run.get_input_details()]
    for place, v in zip(places, trials[0], strict=True):
        run.resize_tensor_input(place, v.shape)
    run.allocate_tensors()
    for values in trials:
        for place, v in zip(places, values):
            run.set_tensor(place, v)
        run.invoke()
        results += [run.get_tensor(d["index"]).copy() for d in run.get_output_details()]
    return results


def stand_ins(reader, operator, rng, slots, size, share, last):
    """Inputs for a body: a constant of the graph as it is, anything else at random. `slots` is the length of the cache."""
    g, o = operator.source
    for t in (g.tensors[x] for x in o.inputs):
        s, data = reader.shape(t) or (), reader.data(t)
        if data:
            yield np.frombuffer(data, NUMPY[t.type]).reshape(s)
        elif t.type == FLOAT32:
            yield size * rng.standard_normal(s, "f4")
        elif t.type == BOOL:
            yield rng.random(s) < share if share is not None else np.arange(s[-1]) == rng.integers(0, s[-1], (*s[:-1], 1))
        else:
            count = int(np.prod(s))
            places = np.arange(slots - count, slots).clip(0) if last else rng.integers(0, slots, count)
            yield places.reshape(s).astype("i4")


def run_pairs(one, two, a, b):
    """Runs every pair of bodies that differ: (what differs, lines for the report)."""
    faults, found, done = [], {}, set()
    for name, (ports, x, _) in a.items():
        slots = next((shape[-1] for _, port, shape, *_ in ports if port == "mask"), 3)
        others = defaultdict(list)
        for p in b[name][1].operators:
            others[p.key].append(p)
        for o, p in ((o, p) for o in x.operators if o.body for p in others[o.key]):
            if o.body.key == p.body.key or (o.body.key, p.body.key) in done:
                continue
            done.add((o.body.key, p.body.key))
            rng = np.random.default_rng(len(done))
            trials = [list(stand_ins(one, o, rng, slots, *trial)) for trial in TRIALS]
            try:
                pairs = list(zip(run_body(one, o, trials), run_body(two, p, trials), strict=True))
            except (RuntimeError, ValueError) as e:
                faults.append(f"{name}: the bodies of {o.name} can not be run with its inputs ({e})")
                continue
            far = max(float(np.abs(u - v).max() / (np.abs(u).max() + 1e-30)) for u, v in pairs)
            found.setdefault(o.name, []).append(0.0 if all(np.array_equal(u, v) for u, v in pairs) else max(far, 1e-30))
    lines = []
    for name, far in sorted(found.items()):
        lines.append(f"{name}: {len(far)} pairs of bodies run, {far.count(0)} gave the same bits")
        if any(far):
            faults.append(f"{name}: a body gives other numbers, by up to {max(far):.1e} of the largest one")
    return faults, lines


# Files


def pairs_of(paths, usage):
    """The files two by two. A path too few, an option that nobody knows or a file against itself would end as an equal pair."""
    pairs = list(zip(paths[::2], paths[1::2]))
    if not paths or len(paths) % 2 or any(x.startswith("--") for x in paths) or any(os.path.samefile(*p) for p in pairs):
        raise SystemExit(f"two different files are needed for every comparison: {usage}")
    return pairs


def compare_files(one, two, loose=False):
    """(what differs, lines for the report, whether everything stands in the same order, {signature: number of operators}) for two files."""
    readers = Reader(one, loose), Reader(two, loose)
    a, b = (r.signatures() for r in readers)
    faults, same_order = compare(a, b)
    lines = []
    if loose and not faults:
        (faults, lines), (more, runs) = same_weights(*readers), run_pairs(*readers, a, b)
        faults, lines = faults + more, lines + runs
        bare = [sum(t.shape is None for g in r.m.subgraphs for t in g.tensors) for r in readers]
        if any(bare):
            lines.append(f"scalars whose empty shape is not written: {bare[0]} / {bare[1]}")
    ours, theirs = (r.beside() for r in readers)
    faults += [f"{what}: {ours[what]} / {theirs[what]}" for what in ours if ours[what] != theirs[what]]
    ours, theirs = (r.notes() for r in readers)
    if unlike := [what for what in ours | theirs if ours.get(what) != theirs.get(what)]:
        lines.append(f"not the same, and not counted: {', '.join(unlike)}")
    first, second = ([s.signatureKey for s in r.m.signatureDefs] for r in readers)
    return faults, lines, same_order and first == second, {name: len(x.operators) for name, (_, x, _) in a.items()}


def main(arguments):
    loose, wrong = "--run-bodies" in arguments, 0
    for one, two in pairs_of([x for x in arguments if x != "--run-bodies"], "same_graph.py [--run-bodies] ONE TWO [ONE TWO ...]"):
        faults, lines, same_order, counts = compare_files(one, two, loose)
        wrong += bool(faults)
        verdict = "DIFFERENT" if faults else "EQUAL" + (" outside the bodies" if loose else "") + ("" if same_order else ", in another order")
        print(f"{verdict}: {two.split('/')[-1]} " + " ".join(f"{name}={count}" for name, count in counts.items()))
        for line in faults[:3] + lines:
            print("   ", line)
    return wrong


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)

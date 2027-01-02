"""The matrices of a finished picture or sound graph, in a section of weights of their own (LiteRT, docs/instructions/LARGE_TFLITE_MODELS.md).

`apart` takes the matrices of products and convolutions out of such a graph. All other constants stay where they are.

Where a graph widens a matrix of 8 bits before the product reads it, a GPU would not find the numbers of another section behind that
DEQUANTIZE. So the product gets the 8 bits themselves, as in the language model. The matrix is the same. A CPU also rounds the other factor
of such a product, every row of it with a scale of its own.

    apart(graph)                  an Apart, or None where no matrix can go
    check(old, new, size)         raises Refused where more than that differs. It does not ask how the new graph was made
    joined(graph)                 the graph with its weights inside again, for an interpreter that knows no sections
    Moved(container)              the plan of `file OLD NEW --form weights.outside`
"""
import os
from functools import cache
from typing import NamedTuple

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import pack
from .arguments import MESSAGES, STOPS
from .arguments import OUTSIDE as FORM
from .check_inplace import digest, same_bytes
from .container import Container, Source
from .errors import Refused, Unusable
from .fields import Graph, content, open_graph
from .old_graph import OUTSIDE
from .origin import copied
from .regraph import listed, read_tables, scale_tensors, written
from .stop_list import StopList

OP, TYPE = tfl.BuiltinOperator, tfl.TensorType
MEDIA = "vision", "audio"  # in the model types of their graphs
LEAST = 4096  # bytes of a matrix that is worth a place of its own
PRODUCTS = OP.FULLY_CONNECTED, OP.CONV_2D, OP.DEPTHWISE_CONV_2D
VERSION = 5  # of a product that reads a matrix of 8 bits and keeps the axes of its input
COLUMNS = (1 << 31) // (255 * 127)  # a CPU adds up that many products of two numbers of 8 bits without an overflow
SMALLEST = np.finfo("f4").tiny  # of the scales that its kernels take
BY_NUMBER = b"model_control_dependencies"  # a note that names operators by their place in the graph


class Apart(NamedTuple):
    graph: object  # a function that gives its pieces
    graph_size: int
    weights: object  # a function that gives the pieces of the matrices
    size: int  # the bytes of the matrices
    rounds: bool  # a CPU now rounds the other factor of some products
    inside: int  # the bytes of the large constants that stay


def is_media(section):
    return section.kind == "TFLiteModel" and any(word in section.model_type for word in MEDIA)


def open_file(path):
    """The graph of a .tflite."""
    source = Source(path)
    return Graph(source, 0, source.size)


def kind(model, op):
    code = model.operatorCodes[op.opcodeIndex]
    return max(code.builtinCode, code.deprecatedBuiltinCode)


def by_row(type, shape, scale, zero, axis, details):
    """Does every kernel of a product take such a matrix: 8 bits, one scale for each row, and no zero point?"""
    return (type == TYPE.INT8 and len(shape) == 2 and shape[1] <= COLUMNS and len(scale) == shape[0] and axis == 0 and not details
            and bool(np.isfinite(scale).all() and np.min(scale) >= SMALLEST) and not np.any(zero))


def takes_codes(place):
    """Without XNNPACK, a CPU of a PC read -128 as 128 (our test of January 2, 2027). This tool never writes that number."""
    return place is not None and not any((np.frombuffer(piece, "i1") == -128).any() for piece in place.pieces())


def is_stored(tensor):
    q = tensor.quantization
    return q is not None and not tensor.isVariable and by_row(tensor.type, listed(tensor.shape), listed(q.scale), listed(q.zeroPoint), q.quantizedDimension, q.details)


def is_float(tensor):
    return tensor.type == TYPE.FLOAT32 and not tensor.isVariable


def reads_bits(model, sub, op):
    """Can this product read a matrix of 8 bits by rows?"""
    if kind(model, op) != OP.FULLY_CONNECTED or len(op.inputs) < 2:
        return False
    others = [int(op.inputs[0]), *(int(t) for t in op.inputs[2:] if t >= 0), *map(int, op.outputs)]
    options = op.builtinOptions
    return (op.inputs[0] >= 0 and all(sub.tensors[t].type == TYPE.FLOAT32 for t in others) and options is not None
            and options.weightsFormat == tfl.FullyConnectedOptionsWeightsFormat.DEFAULT and not options.asymmetricQuantizeInputs)


def named(model, index):
    """The tensors of a graph that something other than its operators asks for."""
    sub = model.subgraphs[index]
    found = {int(t) for t in [*listed(sub.inputs), *listed(sub.outputs)]}
    for s in model.signatureDefs or []:
        if s.subgraphIndex == index:
            found |= {x.tensorIndex for x in [*(s.inputs or []), *(s.outputs or [])]}
    for tensor in sub.tensors:
        found |= {x[2] for x in scale_tensors(tensor)}
    for op in sub.operators or []:
        found |= {int(t) for t in listed(op.intermediates)}
    return found


def widened(model, index, takes):
    """{a matrix of 32 bits: the DEQUANTIZE that makes it from a constant}, where products read it as their matrix and nothing else does."""
    sub, other, read, found = model.subgraphs[index], named(model, index), set(), {}
    for op in sub.operators or []:
        for at, t in enumerate(listed(op.inputs)):
            (read if at == 1 and reads_bits(model, sub, op) else other).add(int(t))
        if kind(model, op) == OP.DEQUANTIZE:
            stored, wide = sub.tensors[op.inputs[0]], sub.tensors[op.outputs[0]]
            if is_stored(stored) and is_float(wide) and np.array_equal(stored.shape, wide.shape) and takes(stored.buffer):
                found[int(op.outputs[0])] = op
    return {t: op for t, op in found.items() if t in read - other}


def matrices(graph, model):
    """(the buffers that nothing reads but products and convolutions, as their matrix, for every graph what `widened` finds of them)"""
    takes = cache(lambda i: takes_codes(graph.inside[i]))
    wide = [widened(model, i, takes) for i in range(len(model.subgraphs))]
    found, other = set(), {m.buffer for m in model.metadata or []} | {int(i) for i in listed(model.metadataBuffer)}
    for i, sub in enumerate(model.subgraphs):
        ports = named(model, i)
        for op in sub.operators or []:
            for at, t in enumerate(listed(op.inputs)):
                if t >= 0:
                    matrix = at == 1 and kind(model, op) in PRODUCTS and t not in ports or kind(model, op) == OP.DEQUANTIZE and int(op.outputs[0]) in wide[i]
                    (found if matrix else other).add(sub.tensors[t].buffer)
            other |= {sub.tensors[t].buffer for t in listed(op.outputs) if t >= 0}
        other |= {sub.tensors[t].buffer for t in ports if t >= 0} | {t.buffer for t in sub.tensors if t.isVariable}
    large = {i for i in found - other if graph.inside[i] and graph.inside[i].count >= LEAST}
    return sorted(large, key=lambda i: graph.inside[i].at), [{t: op for t, op in w.items() if sub.tensors[op.inputs[0]].buffer in large} for sub, w in zip(model.subgraphs, wide)]


def read_directly(model, wide):
    """Lets each product read the 8 bits that a DEQUANTIZE widened for it."""
    codes, newer = model.operatorCodes, {}
    for sub, made in zip(model.subgraphs, wide):
        for op in sub.operators or []:
            if kind(model, op) != OP.FULLY_CONNECTED or int(op.inputs[1]) not in made:
                continue
            inputs = [int(t) for t in op.inputs]
            op.inputs = [inputs[0], int(made[inputs[1]].inputs[0]), *inputs[2:]]
            old = codes[op.opcodeIndex]
            if old.version < VERSION:
                if op.opcodeIndex not in newer:
                    code = tfl.OperatorCodeT()
                    code.builtinCode, code.deprecatedBuiltinCode, code.version = old.builtinCode, old.deprecatedBuiltinCode, VERSION
                    newer[op.opcodeIndex] = len(codes)
                    codes.append(code)
                op.opcodeIndex = newer[op.opcodeIndex]
        gone = {id(op) for op in made.values()}
        sub.operators = [op for op in sub.operators or [] if id(op) not in gone]


def obstacle(model):
    """Why the matrices of a graph stay where they are, although there may be some."""
    if model.externalBuffers:
        return "Some of its matrices lie outside already."
    if any(op.largeCustomOptionsOffset > 1 for g in model.subgraphs for op in g.operators or []):
        return "One of its operators keeps its options behind the graph, which this form can not move."
    if any(m.name == BY_NUMBER for m in model.metadata or []):
        return "A note in it names its operators by number, and this form takes some of them out."


def apart(graph):
    model = read_tables(graph)
    if obstacle(model):
        return None
    chosen, wide = matrices(graph, model)
    if not chosen:
        return None
    read_directly(model, wide)
    group = tfl.ExternalBufferGroupT()
    group.name = OUTSIDE.encode()
    model.externalBufferGroups, model.externalBuffers = [group], []
    places, weights, at, name = list(graph.inside), [], 0, {}
    for i in chosen:
        place, places[i] = places[i], None
        gap = -at % pack.ALIGN
        b = tfl.ExternalBufferT()
        b.id, b.group, b.offset, b.length = pack.FIRST_ID + len(name), 0, at + gap, place.count
        model.externalBuffers.append(b)
        weights.append((gap, place))
        name[i], at = b.id, at + gap + place.count
        old = model.buffers[i]
        old.data, old.offset, old.size = None, 0, 0
    for g in model.subgraphs:
        for t in g.tensors:
            if t.buffer in name:
                t.externalBuffer, t.buffer = name[t.buffer], 0

    def pieces():
        for gap, place in weights:
            yield bytes(gap)
            yield from place.pieces()

    stay = sum(p.count for p in places if p and p.count >= LEAST)
    return Apart(lambda: written(model, places), written(model, places, size_only=True), pieces, at, any(wide), stay)


def widen(model):
    """Undoes `read_directly`: the widened matrix is still among the tensors, and nothing reads it."""
    code = tfl.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = OP.DEQUANTIZE
    code.version = 5  # one scale for each row
    model.operatorCodes.append(code)
    for i, sub in enumerate(model.subgraphs):
        used = named(model, i) | {int(t) for op in sub.operators or [] for t in [*listed(op.inputs), *listed(op.outputs)]}
        names = [(t.name, n) for n, t in enumerate(sub.tensors) if n not in used and t.name and is_float(t)]
        if len(free := dict(names)) < len(names):
            raise Unusable("Two matrices of the graph have the same name.")
        made = {}
        for op in sub.operators or []:
            if not reads_bits(model, sub, op) or not is_stored(stored := sub.tensors[op.inputs[1]]):
                continue
            wide = free.get((stored.name or b"") + b"_as_32_bits")
            if wide is not None and np.array_equal(stored.shape, sub.tensors[wide].shape):
                inputs = [int(t) for t in op.inputs]
                made[inputs[1]] = wide
                op.inputs = [inputs[0], wide, *inputs[2:]]
        first = []
        for stored, wide in made.items():
            step = tfl.OperatorT()
            step.opcodeIndex, step.inputs, step.outputs = len(model.operatorCodes) - 1, [stored], [wide]
            first.append(step)
        sub.operators = [*first, *(sub.operators or [])]


def joined(graph, exact=False):
    """With `exact`, the products of a graph from this tool get 32 bits again, and a CPU computes with them what it did before."""
    model, places, buffers = read_tables(graph), list(graph.inside), {}
    if any(op.largeCustomOptionsOffset > 1 for g in model.subgraphs for op in g.operators or []):
        raise Unusable("An operator keeps its options behind the graph, which this tool can not copy.")
    if exact:
        widen(model)
    for g in model.subgraphs:
        for t in g.tensors:
            if t.externalBuffer:
                if t.externalBuffer not in buffers:
                    buffers[t.externalBuffer] = len(places)
                    places.append(graph.outside[t.externalBuffer])
                    b = tfl.BufferT()
                    b.offset = b.size = 2  # behind the tables
                    model.buffers.append(b)
                t.buffer, t.externalBuffer = buffers[t.externalBuffer], 0
    model.externalBuffers = model.externalBufferGroups = None
    return b"".join(written(model, places))


# The check reads both graphs by the schema and takes nothing from the functions above but the rule for a matrix by rows.


def numbers(table, field):
    value = getattr(table, field + "AsNumpy")()
    return value if isinstance(value, np.ndarray) else np.zeros(0, "i4")


class Steps:
    """The operators of one graph, and what else names its tensors."""

    def __init__(self, graph, index):
        self.graph, self.sub, m = graph, graph.model.Subgraphs(index), graph.model
        self.steps, self.named = [], {*numbers(self.sub, "Inputs").tolist(), *numbers(self.sub, "Outputs").tolist()}
        for op in map(self.sub.Operators, range(self.sub.OperatorsLength())):
            code = m.OperatorCodes(op.OpcodeIndex())
            name = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
            self.steps.append(((name, code.CustomCode(), content(op, omit=("opcodeIndex", "inputs"))), code.Version(), numbers(op, "Inputs").tolist()))
            self.named |= set(numbers(op, "Intermediates").tolist())
        for s in map(m.SignatureDefs, range(m.SignatureDefsLength())):
            if s.SubgraphIndex() == index:
                self.named |= {x.TensorIndex() for x in [*map(s.Inputs, range(s.InputsLength())), *map(s.Outputs, range(s.OutputsLength()))]}
        for t in map(self.sub.Tensors, range(self.sub.TensorsLength())):
            q = t.Quantization()
            if q is not None and q.DetailsType() == tfl.QuantizationDetails.BlockwiseQuantization:
                details = tfl.BlockwiseQuantization()
                details.Init(q.Details().Bytes, q.Details().Pos)
                self.named |= {details.Scales(), details.ZeroPoints()}

    def type(self, t):
        return self.sub.Tensors(t).Type()

    def plain_product(self, number):
        """Does this product ask for nothing that the kernels for 8 bits would do in another way?"""
        options, table = tfl.FullyConnectedOptions(), self.sub.Operators(number).BuiltinOptions()
        if table is None:
            return False
        options.Init(table.Bytes, table.Pos)
        return options.WeightsFormat() == tfl.FullyConnectedOptionsWeightsFormat.DEFAULT and not options.AsymmetricQuantizeInputs()

    def widens(self, stored, wide):
        """Is `wide` nothing but the 32 bits of the constant `stored`, which a product can read itself?"""
        a, b = self.sub.Tensors(stored), self.sub.Tensors(wide)
        q = a.Quantization()
        return (q is not None and self.graph.inside[a.Buffer()] is not None and not a.IsVariable() and not b.IsVariable() and b.Type() == TYPE.FLOAT32
                and np.array_equal(a.ShapeAsNumpy(), b.ShapeAsNumpy()) and takes_codes(self.graph.inside[a.Buffer()])
                and by_row(a.Type(), a.ShapeAsNumpy(), numbers(q, "Scale"), numbers(q, "ZeroPoint"), q.QuantizedDimension(), q.DetailsType()))


def same_steps(a, b):
    """Every operator is the same, except that a product may read the 8 bits that the old graph widened for it, and nothing else."""
    at, left_out, direct, others = 0, {}, set(), set(a.named)
    for number, step in enumerate(a.steps):
        does, version, reads = step
        there = b.steps[at] if at < len(b.steps) else None
        if there == step:
            others.update(reads)
        elif does[0] == OP.DEQUANTIZE:
            left_out[a.sub.Operators(number).Outputs(0)] = reads[0]
            continue
        elif there and does[0] == OP.FULLY_CONNECTED and reads[1] in left_out and there == (does, max(version, VERSION), [reads[0], left_out[reads[1]], *reads[2:]]):
            if not a.plain_product(number) or any(a.type(t) != TYPE.FLOAT32 for t in [reads[0], *reads[2:]] if t >= 0):
                return False
            direct.add(reads[1])
            others.update([reads[0], *reads[2:]])
        else:
            return False
        at += 1
    return at == len(b.steps) and direct == set(left_out) and not direct & others and all(a.widens(stored, wide) for wide, stored in left_out.items())


def well_stored(graph, size):
    """One group of matrices, one behind the other without anything between or behind them, each for products and convolutions only."""
    m, end, ids = graph.model, 0, set()
    if m.ExternalBufferGroupsLength() != 1 or m.ExternalBufferGroups(0).Name() != OUTSIDE.encode():
        return False
    for b in map(m.ExternalBuffers, range(m.ExternalBuffersLength())):
        begin = end + -end % pack.ALIGN
        if b.Id() != pack.FIRST_ID + len(ids) or b.Group() or b.Offset() != begin or b.Length() < LEAST or b.Packing():
            return False
        end = begin + b.Length()
        ids.add(b.Id())
    if end != size:
        return False
    for i in range(m.SubgraphsLength()):
        sub = m.Subgraphs(i)
        tensors = {t: sub.Tensors(t) for t in range(sub.TensorsLength())}
        outside = {t for t, x in tensors.items() if x.ExternalBuffer()}
        if any(tensors[t].Buffer() or tensors[t].ExternalBuffer() not in ids for t in outside):
            return False
        steps = Steps(graph, i)
        if outside & steps.named:
            return False
        for does, _, reads in steps.steps:
            if any(t in outside and (at != 1 or does[0] not in PRODUCTS) for at, t in enumerate(reads)):
                return False
    used = {m.Subgraphs(i).Tensors(t).ExternalBuffer() for i in range(m.SubgraphsLength()) for t in range(m.Subgraphs(i).TensorsLength())}
    return used - {0} == ids and all(graph.begin <= p.at and p.at + p.count <= graph.begin + graph.size for p in graph.inside if p)


def check(old, new, size):
    """The same graph, apart from where its matrices lie and who widens them. `size` is that of the section with the weights of the new one."""
    left = {"Tensor": ("buffer", "externalBuffer"), "SubGraph": ("operators",)}
    a, b = old.model, new.model

    def place(graph, tensor):
        return graph.outside[tensor.ExternalBuffer()] if tensor.ExternalBuffer() else graph.inside[tensor.Buffer()]

    def plain(model):
        return content(model, lambda kind, field, value: None if field in left.get(kind, ()) else value,
                       omit=("buffers", "externalBuffers", "externalBufferGroups", "operatorCodes"))

    def codes(model):
        return [content(model.OperatorCodes(i)) for i in range(model.OperatorCodesLength())]

    if (any(a.Metadata(i).Name() == BY_NUMBER for i in range(a.MetadataLength()))
            or any(g.Operators(j).LargeCustomOptionsOffset() > 1 for g in map(a.Subgraphs, range(a.SubgraphsLength())) for j in range(g.OperatorsLength()))):
        raise Refused("The old graph has parts that can not be moved.")
    if a.ExternalBuffersLength() or not well_stored(new, size):
        raise Refused("The weights outside the graph are not laid out as planned.")
    before, after = codes(a), codes(b)
    added = [b.OperatorCodes(i) for i in range(len(before), len(after))]
    if (plain(a) != plain(b) or after[:len(before)] != before or any(c.BuiltinCode() != OP.FULLY_CONNECTED or c.Version() != VERSION or c.CustomCode() for c in added)
            or not all(same_steps(Steps(old, i), Steps(new, i)) for i in range(a.SubgraphsLength()))):
        raise Refused("The graph with its weights outside is not the old graph.")
    marked = {a.Metadata(i).Buffer() for i in range(a.MetadataLength())} | set(numbers(a, "MetadataBuffer").tolist())
    pairs, known = [(old.inside[i], new.inside[i]) for i in marked], set()
    for i in range(a.SubgraphsLength()):
        for j in range(a.Subgraphs(i).TensorsLength()):
            x, y = a.Subgraphs(i).Tensors(j), b.Subgraphs(i).Tensors(j)
            key = x.Buffer(), x.ExternalBuffer(), y.Buffer(), y.ExternalBuffer()
            if key not in known:
                known.add(key)
                pairs.append((place(old, x), place(new, y)))
    for x, y in pairs:
        if (x is None) != (y is None) or x and (x.count != y.count or not same_bytes(x, y)):
            raise Refused("A constant of the graph with its weights outside is not the old one.")


def sized(section):
    return section.end - section.begin


def moved(old, new, name):
    """Is the graph `name` of the file `new` that of `old`, with its weights outside now? Both are paths."""
    pair, size, name = [], None, name.lower()
    for path in (old, new):
        box = Container(path)
        graph = [s for s in box.sections if s.kind == "TFLiteModel" and s.model_type == name]
        weights = [s for s in box.sections if s.kind == "TFLiteWeights" and s.model_type == name]
        if len(graph) != 1 or len(weights) != len(pair) or not is_media(graph[0]):
            return False
        pair.append(open_graph(box, graph[0]))
        size = sized(weights[0]) if weights else None
    try:
        check(*pair, size)
    except Refused:
        return False
    return True


def kinds(old, new):
    """{"image" or "audio": whether a CPU now rounds more} for what goes through the graphs whose weights moved. Both are paths of checked files."""
    a, b = Container(old), Container(new)
    count = lambda box, s: sum(kind(m, op) == OP.DEQUANTIZE for m in [read_tables(open_graph(box, s))] for g in m.subgraphs for op in g.operators or [])
    apart, graphs = [{s.model_type for s in box.sections if s.kind == "TFLiteWeights"} for box in (a, b)], {s.model_type: s for s in b.sections if is_media(s)}
    found = {}
    for s in filter(is_media, a.sections):
        if s.model_type in apart[1] - apart[0]:
            found[asks(s.model_type)] = found.get(asks(s.model_type), False) or count(a, s) > count(b, graphs[s.model_type])
    return found


def asks(model_type):
    return "image" if "vision" in model_type else "audio"


def stays(name, part):
    """The runtime computes the second graph of a picture on a CPU whatever its user asks for, so direct products would only cost it accuracy."""
    return name == "tf_lite_vision_adapter" and part.rounds


def sections(name, notes, path, part):
    """What goes into a new file for one finished graph: [(kind, notes, function that gives the pieces, their size)]. `part` is what lies outside, or None."""
    if part is None:
        return [("TFLiteModel", {"model_type": name} | notes, lambda: pieces_of(path), os.path.getsize(path))]
    return [("TFLiteModel", {"model_type": name} | notes, part.graph, part.graph_size), ("TFLiteWeights", {"model_type": name}, part.weights, part.size)]


def pieces_of(path):
    with open(path, "rb") as f:
        while piece := f.read(pack.RUN):
            yield piece


def check_file(path, graphs, outside):
    """The graphs of the finished file, {model type: path of the .tflite}, against those that were given. `outside` says what has to lie outside of each.
    Returns for the report where the numbers lie."""
    box, places = Container(path), {}
    box.check_hashes()
    for name, given in graphs.items():
        found = {kind: [s for s in box.sections if s.kind == kind and s.model_type == name] for kind in ("TFLiteModel", "TFLiteWeights")}
        graph, weights = found.values()
        part = outside[name]
        if len(graph) != 1 or [sized(s) for s in weights] != ([part.size] if part else []):
            raise Refused(f"The file needs one {name}, with its matrices {'outside' if part else 'inside'}.")
        if weights:
            check(open_file(given), open_graph(box, graph[0]), sized(weights[0]))
        elif digest(box, graph[0]).hex() != pack.digest_of(given):
            raise Refused(f"The file does not hold the given {name}.")
        places[name] = {"graph_bytes": sized(graph[0]), "weights_bytes": sum(map(sized, weights)), "cpu_rounds_more": bool(part and part.rounds)}
    return places


def told(name, part):
    text = f"{name.removeprefix('tf_lite_').replace('_', ' ')}: {part.size:,} bytes"
    if part.inside:
        text += f", and {part.inside:,} bytes of large constants stay in the graph"
    return text + (". A CPU now rounds the other factor of some products to 8 bits too, so its answers can differ. On a CPU, go on with OLD" if part.rounds else "")


def in_16_bits(name, notes):
    """Whether these notes of a section ask a GPU for 16-bit numbers: fp16, float16, fp16_fp32_accum."""
    backends = str(notes.get("backend_constraint", "")).lower()
    return (name != "tf_lite_vision_adapter" and ("cpu" not in backends or "gpu" in backends)
            and "16" in str(notes.get("prefer_activation_type", "")))


class Moved:
    """Writes OLD again with these matrices outside. Every other section is copied."""

    gpu_only = needs_gpu = False
    schedule = None

    def __init__(self, container):
        self.container, self.parts, self.reasons, self.hashes_checked = container, {}, [], 0
        graphs, weights = [s for s in container.sections if is_media(s)], [s.model_type for s in container.sections if s.kind == "TFLiteWeights"]
        for s in graphs:
            what = s.model_type.removeprefix("tf_lite_").replace("_", " ")
            if [x.model_type for x in graphs].count(s.model_type) > 1:
                raise Refused(f"The file has two graphs of the kind {what}, and weights outside belong to one.")
            graph = open_graph(container, s)
            if s.model_type in weights:
                self.reasons.append(f"The {what} keeps its weights outside already." + (" It also asks a GPU for 16-bit numbers, and with both a GPU read a page wrongly in our test." if in_16_bits(s.model_type, s.items) else ""))
            elif why := obstacle(read_tables(graph)):
                self.reasons.append(f"The {what} stays as it is. {why}")
            elif (part := apart(graph)) and stays(s.model_type, part):
                self.reasons.append(f"The {what} keeps its matrices, because LiteRT-LM always computes it on a CPU, which would round more with them outside.")
            elif part and in_16_bits(s.model_type, s.items):
                # LightOnOCR-3-0.8B then had 86 of 2,168 letters wrong on the GPU of an Apple M4 Max, and none with the matrices inside (0.21.0, January 2, 2027).
                self.reasons.append(f"The {what} keeps its matrices, because the file asks a GPU for 16-bit numbers there. With both, a GPU read a page wrongly in our test.")
            elif part:
                self.parts[s] = part
            else:
                self.reasons.append(f"The {what} has no matrix that this form can move. It takes those of {LEAST:,} bytes or more that only products and convolutions read, "
                                    "and leaves a matrix of 16 bits in the graph.")
        self.stops = StopList(container, only=(STOPS, MESSAGES))
        self.version = max(tuple(container.version), pack.VERSION) if self.parts else container.version

    def output_bytes(self):
        return pack.file_size([n for s in self.container.sections for n in ((self.parts[s].graph_size, self.parts[s].size) if s in self.parts else (sized(s),))])

    def report(self):
        from .report import tool, versions

        reasons = self.reasons or ([] if self.parts else ["The file has no graph for pictures or sound."])
        return {"tool": tool(), "versions": versions(), "taken": False, "asked_for": [FORM], "changed": bool(self.parts),
                "rewrite": "weights" if self.parts else "none", "why_not": None if self.parts else " ".join(reasons), "stays": self.reasons,
                **(self.stops.report() if self.parts else {}),
                "moved_bytes": {s.model_type: part.size for s, part in self.parts.items()},
                "inside_bytes": {s.model_type: part.inside for s, part in self.parts.items()},
                "cpu_rounds_more": sorted({asks(s.model_type) for s, part in self.parts.items() if part.rounds}),
                "needs": {"output_bytes": self.output_bytes() if self.parts else 0, "with_test": {"temporary_disk_bytes": 0}}}

    def words(self, report, why=False):
        if report["why_not"]:
            yield "what      " + report["why_not"]
            return
        rest = "" if self.stops.section else " Every other section is copied."
        yield "what      Matrices of these graphs get a section of their own, with the same numbers." + rest
        for s, part in self.parts.items():
            yield f"outside   {told(s.model_type, part)}"
        for sentence in report["stays"]:
            yield "inside    " + sentence

    def write(self, path, origin=None):
        old, parts = self.container, []
        self.hashes_checked = old.check_hashes()
        for s in old.sections:
            if part := self.parts.get(s):
                parts += [(s.number, s.items, part.graph), ("TFLiteWeights", {"model_type": s.items["model_type"]}, part.weights)]
            else:
                parts.append((s.number, s.items, lambda s=s: [old.data(s)]))
        if self.stops.section:
            parts = self.stops.parts(parts)
        return pack.write_sections(path, parts, copied(old.system, origin), self.version)

    def compare(self, path):
        old, new = self.container, Container(path)
        new.check_hashes()
        waiting = list(new.sections)
        plain = lambda s: {k: v for k, v in s.items.items() if k != "sha256"}
        own = (*pack.MADE, "old_made_from", "uuid", "creation_timestamp")
        system = lambda c: {k: v for k, v in c.system.items() if k not in own}
        if tuple(new.version) != tuple(self.version) or system(old) != system(new) or len(waiting) != len(old.sections) + len(self.parts):
            raise Refused("The version, notes or number of sections changed.")
        if not all("sha256" in s.items for s in waiting):
            raise Refused("A section has no sha256.")
        for a in old.sections:
            b = waiting.pop(0)
            if a.number != b.number or plain(a) != plain(b):
                raise Refused(f"The section {a.kind} changed.")
            if part := self.parts.get(a):
                weights = waiting.pop(0)
                if weights.kind != "TFLiteWeights" or plain(weights) != {"model_type": a.items["model_type"]} or sized(weights) != part.size:
                    raise Refused(f"The weights of {a.model_type} are missing.")
                check(open_graph(old, a), open_graph(new, b), part.size)
            elif a is self.stops.section:
                self.stops.check(new)
            elif digest(old, a) != digest(new, b):
                raise Refused(f"The section {a.kind} changed.")
        return {"same": True, "sections": len(old.sections)}

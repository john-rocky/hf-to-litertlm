"""Check the serialized calculation, access order and inventory of each signature."""
from collections import Counter
from hashlib import sha256
from math import prod
from types import SimpleNamespace

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .errors import Refused
from .skim import EFFECTS

# These are builtin codes. A composite can use any of their names.
OP = tfl.BuiltinOperator
SYMMETRIC = {OP.ADD, OP.MUL, OP.EQUAL, OP.NOT_EQUAL, OP.LOGICAL_AND, OP.LOGICAL_OR, OP.SQUARED_DIFFERENCE}
COPIES = {OP.ABS, OP.CEIL, OP.ELU, OP.FLOOR, OP.GELU, OP.HARD_SWISH, OP.LOGICAL_NOT, OP.NEG, OP.ROUND,
          OP.RSQRT, OP.LOGISTIC, OP.SIGN, OP.SQRT, OP.SQUARE, OP.TANH, OP.RELU, OP.RELU6, OP.RELU_N1_TO_1,
          OP.LEAKY_RELU, OP.CAST, OP.MUL, OP.ADD, OP.SLICE, OP.RESHAPE}
NAMES = {v: k for k, v in vars(OP).items() if isinstance(v, int)}
ATTENTION = {b"odml.runtime_bmm", b"odml.sdpa_transposed", b"odml.sparse_sdpa_transposed", b"odml.sdpa"}


def read(raw):
    obj = tfl.ModelT.InitFromPackedBuf(raw, 0)
    root = tfl.Model.GetRootAs(raw, 0)
    for i, sub in enumerate(obj.subgraphs):
        for j, t in enumerate(sub.tensors):
            if t.shape is None and not root.Subgraphs(i).Tensors(j).ShapeIsNone():
                t.shape = np.zeros(0, '<i4')
    return obj


def digest(*values):
    return sha256(repr(values).encode()).digest()


def fields(x, omit=()):
    """Canonical representation of generated schema objects, including both option unions."""
    if isinstance(x, np.ndarray):
        return x.dtype.str, x.shape, sha256(memoryview(x)).digest()
    if isinstance(x, (tuple, list)):
        return tuple(fields(a) for a in x)
    if hasattr(x, '__dict__'):
        return type(x).__name__, tuple((k, fields(v)) for k, v in vars(x).items() if k not in omit)
    return x


def require(ok, why):
    if not ok:
        raise Refused("The schedule is invalid. " + why)


def seq(x):
    return () if x is None else tuple(map(int, x))


def layout(t):
    shape = seq(t.shape)
    if not shape or len(shape) > 4:
        return shape or (1, 1, 1, 1)
    return shape[:1] + (1,) * (4 - len(shape)) + shape[1:]


class Proof:
    def __init__(self, raw):
        m = self.m = read(raw)
        self.header = digest(fields(m, ('subgraphs', 'buffers')))
        self.buffers = [digest(fields(b, ('offset',))) for b in m.buffers]
        self.external = {int(b.id): digest(fields(b)) for b in m.externalBuffers or ()}
        self.cache, self.outputs = {}, {}
        self.names = {s.subgraphIndex: s.signatureKey.decode() for s in m.signatureDefs or ()}
        self.chains = {}
        if any(c.customCode == b"moe" for c in m.operatorCodes):
            from .awake import layers
            from .container import Source
            from .old_graph import Model
            model = Model(Source(raw))
            for index, name in self.names.items():
                graph = model.graph(index)
                self.chains[name] = len(graph.operators) - len(layers(graph, name))
        for s in m.signatureDefs or ():
            values = self.visit(s.subgraphIndex).values
            for port in s.outputs or ():
                self.outputs[s.signatureKey, port.name] = values[port.tensorIndex]
        for index in range(len(m.subgraphs)):
            self.visit(index)

    def visit(self, index):
        if index in self.cache:
            require(self.cache[index] is not None, "A body calls itself.")
            return self.cache[index]
        self.cache[index] = None
        g = self.m.subgraphs[index]
        name = self.names.get(index, (g.name or b'body').decode())
        inputs, outputs = seq(g.inputs), seq(g.outputs)
        made = {t for op in g.operators or () for t in seq(op.outputs)}
        live = set(inputs) | made
        values = {-1: digest('absent')}
        meta = []
        for i, t in enumerate(g.tensors):
            require(0 <= t.buffer < len(self.buffers), f"{name}, tensor {i} names missing buffer {t.buffer}.")
            meta.append(digest(fields(t, ('name',)), self.buffers[t.buffer], self.external.get(t.externalBuffer)))
            if i not in live:
                values[i] = digest('constant', i, t.name, meta[i])
        for i in inputs:
            values[i] = digest('input', i, meta[i])
        states, updates = set(), set()
        for s in self.m.signatureDefs or ():
            if s.subgraphIndex == index:
                a, b = [{p.name: p.tensorIndex for p in ports or ()} for ports in (s.inputs, s.outputs)]
                for k in a.keys() & b.keys():
                    states.add(a[k])
                    updates.add(b[k])
        state, records, uses = [], {}, Counter()
        fixed = any(t.isVariable for t in g.tensors)
        for i, op in enumerate(g.operators or ()):
            ins, outs = seq(op.inputs), seq(op.outputs)
            code = self.m.operatorCodes[op.opcodeIndex]
            kind = OP.CUSTOM if code.customCode else max(code.builtinCode, code.deprecatedBuiltinCode)
            title = NAMES.get(kind, str(kind))
            where = f"{name}, operator {i} ({title})"
            require(op.largeCustomOptionsOffset <= 1 and not op.largeCustomOptionsSize, f"{where} has options outside the graph tables.")
            if not outs or any(seq(op.mutatingVariableInputs)) or kind not in NAMES:
                fixed = True
            if title in EFFECTS and not (kind == OP.CUSTOM and code.customCode in (b"moe", b"gated_delta_update")):
                fixed = True
            for slot, t in enumerate(ins):
                require(t in values, f"{where}, input {slot} has no earlier producer for tensor {t}.")
            uses.update(ins)
            body, attention = None, kind == OP.BATCH_MATMUL
            if kind == OP.STABLEHLO_COMPOSITE:
                sub = op.builtinOptions2.decompositionSubgraphIndex
                self.names.setdefault(sub, where + " body")
                child = self.visit(sub)
                body = child.results
                fixed |= child.fixed
                attention = op.builtinOptions2.name in ATTENTION
            written = updates.intersection(outs)
            if written or states.intersection(ins):
                state.append(outs)
                if not attention:
                    states.update(written or outs)
            terms = [values[t] for t in ins]
            if kind in SYMMETRIC and len(terms) == 2:
                terms.sort()
            call = digest(kind, fields(code), fields(op, ('inputs', 'outputs')), body, terms)
            for k, t in enumerate(outs):
                if t in values:
                    fixed = True
                values[t] = digest(call, k, meta[t])
                records[t] = kind, ins, outs, where
        for t in outputs:
            require(t in values, f"{name} has no producer for output tensor {t}.")
        result = SimpleNamespace(name=name, values=values, records=records, live=live, uses=uses, state=state, fixed=fixed,
                                 results=tuple(values[t] for t in outputs))
        self.cache[index] = result
        return result


def check_graph(old, new, src, dst):
    name = old.name
    if old.fixed or new.fixed:
        require(fields(src) == fields(dst), f"{name} has an operator with unknown effects and changed.")
        return
    require(old.state == new.state, f"{name}: State operations moved or were copied.")
    require(fields(src, ("operators", "tensors")) == fields(dst, ("operators", "tensors")), f"The graph ports or notes of {name} changed.")
    require(len(src.tensors) <= len(dst.tensors), f"{name}: tensors were dropped.")
    # Identical calculations can have different readers. Match a copy only
    # against the input it replaced at its one remaining reader.
    copies = {}
    for t, (kind, ins, outs, where) in old.records.items():
        require(t in new.records and new.records[t][2] == outs, f"{where} no longer produces tensor {t}.")
        args = new.records[t][1]
        for slot, j in enumerate(args):
            if j < len(src.tensors) or j in copies:
                continue
            possible = ins if kind in SYMMETRIC else ins[slot:slot + 1]
            k = next((x for x in possible if x in old.records and x not in args and x not in copies.values()
                      and old.values[x] == new.values[j] and old.uses[x] == 2 and new.uses[x] == 1), None)
            require(k is not None and j in new.records, f"{where}, input {slot} uses an extra calculation at tensor {j}.")
            op, inputs, outputs, producer = old.records[k]
            require(op in COPIES and len(outputs) == 1 and sum(x in old.live for x in inputs) == 1
                    and new.uses[j] == 1 and k not in seq(src.outputs)
                    and 0 < prod(seq(src.tensors[k].shape)) <= 65536, f"{producer} cannot be copied to tensor {j}.")
            copies[j] = k
        args = tuple(copies.get(x, x) for x in args)
        if ins != args:
            if kind in SYMMETRIC and len(ins) == 2 and ins == args[::-1]:
                require(layout(src.tensors[args[0]]) == layout(src.tensors[t]), f"{where}, input 0 would broadcast.")
            else:
                slot = next((i for i, (x, y) in enumerate(zip(ins, args)) if x != y), min(len(ins), len(args)))
                raise Refused(f"{where}, input {slot} changed from {ins} to {args}.")
        for slot, x in enumerate(ins):
            if x >= 0:
                before, after = src.tensors[x], dst.tensors[x]
                require(before.buffer == after.buffer, f"{where}, input {slot} changed buffer {before.buffer} to {after.buffer}.")
        require(old.values[t] == new.values[t], f"{where} changed the calculation of tensor {t}.")
    require(len(dst.tensors) == len(src.tensors) + len(copies), f"{name} has an unexplained extra tensor.")
    for i, tensor in enumerate(src.tensors):
        require(fields(tensor) == fields(dst.tensors[i]), f"{name}, tensor {i} changed (buffer {tensor.buffer}).")
    require(old.results == new.results, f"{name}: an output calculation changed.")


def buffers(a, b, before, after, headers_only):
    """Compare payloads at the offsets from each file, independently of relocation."""
    require(len(a.m.buffers) == len(b.m.buffers), "The buffer count changed.")
    name = ", ".join(s.signatureKey.decode() for s in a.m.signatureDefs or ())
    for i, (first, last) in enumerate(zip(a.m.buffers, b.m.buffers)):
        where = f"{name}, buffer {i}"
        require(a.buffers[i] == b.buffers[i], f"{where} changed.")
        x, y = int(first.offset), int(last.offset)
        if x <= 1:
            require(x == y, f"{where} changed position.")
            continue
        size = int(first.size)
        require(y > 1 and y - x == len(after) - len(before), f"{where} moved to an unexpected offset.")
        if headers_only:
            continue  # The streaming writer compares the trailing pieces separately.
        require(x + size <= len(before) and y + size <= len(after), f"{where} is truncated.")
        require(memoryview(before)[x:x + size] == memoryview(after)[y:y + size], f"{where} changed.")


def compare(before, after, *, headers_only=False):
    """Return one digest per named result. Check even calculations with no reader."""
    a, b = Proof(before), Proof(after)
    require(a.header == b.header, f"Signatures, codes or model fields changed for {list(a.names.values())}.")
    require(a.chains == b.chains, "An experts.awake chain changed.")
    buffers(a, b, before, after, headers_only)
    require(a.cache.keys() == b.cache.keys(), "The bodies changed.")
    for i, old in reversed(a.cache.items()):
        check_graph(old, b.cache[i], a.m.subgraphs[i], b.m.subgraphs[i])
    require(a.outputs == b.outputs, "An output calculation changed.")
    return {k: v.hex() for k, v in a.outputs.items()}


def files(old, new):
    """Compare every graph with its trailing buffers and all other section bytes."""
    from .pack import MADE
    from .stop_list import KIND, StopList
    from .thought_marks import matches
    marks = matches(old, new, lines=False)
    ignored = {"uuid", "creation_timestamp", *MADE}
    system = lambda c: {k: v for k, v in c.system.items() if k not in ignored}
    require(old.version == new.version and system(old) == system(new), "The file version or model notes changed.")
    require(len(old.sections) == len(new.sections), "The section count changed.")
    for i, (a, b) in enumerate(zip(old.sections, new.sections)):
        notes = lambda s: {k: v for k, v in s.items.items() if k != "sha256"}
        require(a.number == b.number and notes(a) == notes(b), f"Section {i} changed kind or notes.")
        if a.kind == "TFLiteModel":
            if old.data(a) != new.data(b):
                compare(old.data(a), new.data(b))
        elif a.kind == KIND:
            plan = StopList(old, only=None)
            require((not plan.token or marks) and (plan.packed or old.data(a)) == new.data(b), f"Section {i} differs from the planned reply settings.")
        elif marks and a.kind == "HF_Tokenizer_Zlib":
            continue
        else:
            require(old.data(a) == new.data(b), f"Section {i} changed.")


def test(old, new, gpu, threads, *, no_gpu=False):
    from .check import _lines
    from .check_file import Line
    from .container import Container
    from .order_runtime import finished

    try:
        a, b = Container(memoryview(old.map)), Container(memoryview(new.map))
        files(a, b)
        finished(b)
    except Refused as why:
        yield "order", Line(False, str(why))
        return
    yield "order", Line(True, "The ordered graphs keep every calculation, state and buffer.")
    yield from _lines(old, new, gpu, threads, no_gpu=no_gpu)

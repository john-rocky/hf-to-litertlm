"""Put small scales in range after the matrices have been joined and before the graphs are packed.

A row of zeros needs no scale. With blocks the power is still one for the entire product, including blocks of zeros.
Divide before a product up to 2^4. For a fifth bit, raise only the small rows
and undo the change on the output. Check the intermediate in the walk.
"""
import copy
from collections import Counter, defaultdict
from functools import cached_property
from math import frexp
from types import SimpleNamespace

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import precision
from .errors import Refused
from .fields import Graph, open_graph
from .regraph import Pieces, listed, read_tables, written

TYPE, OP = tfl.TensorType, tfl.BuiltinOperator
LINE, REACH = 2.0**-14, 1024.0
PRODUCT, LOOKUP = "FULLY_CONNECTED", "EMBEDDING_LOOKUP"
MAX_PRODUCT_POWER = 4  # Each further step costs small inputs another digit in 16 bits.
ROW_POWER = 5
PREFIX = b"fp16_lift_"


class Unsafe(Refused):
    """Changing the form of the rest of the graph can not make this lift safe."""


class TokenRange(Unsafe):
    """The token table alone rules out half precision, before a walk is possible."""

    def __init__(self, operator):
        self.operator = operator
        super().__init__(f"{operator}: A scale or a token vector is outside the range of 16 bits. Keep the original precision.")


def assembled(parts, weights):
    """Read the graph as it will lie in the file. The weights may still be pieces of several old matrices."""
    pieces, places = list(parts), {}
    size = at = sum(map(len, pieces))
    for name, data in weights.items():
        begin = at
        pieces.extend(data)
        at += sum(map(len, data))
        places[name] = SimpleNamespace(begin=begin, end=at)
    return Graph(Pieces(pieces), 0, size, places.get)


def place(graph, tensor):
    return graph.outside[tensor.externalBuffer] if tensor.externalBuffer else graph.inside[tensor.buffer]


def scales(graph, sub, tensor):
    """The stored scales as [rows, blocks], and the tensor with the block scales if there is one."""
    rows, width = map(int, tensor.shape)
    q = tensor.quantization
    scale = None
    if isinstance(q.details, tfl.BlockwiseQuantizationT):
        d = q.details
        if d.blockSize <= 0 or width % d.blockSize or d.zeroPoints >= 0 or len(listed(d.blockShape)) or not 0 <= d.scales < len(sub.tensors):
            raise Unsafe("A matrix has blocks of a kind whose scales this tool can not lift.")
        blocks, scale = width // d.blockSize, sub.tensors[d.scales]
        dtype = {TYPE.FLOAT16: "<f2", TYPE.FLOAT32: "<f4"}.get(scale.type)
        p = place(graph, scale)
        if not dtype or not p or scale.isVariable or p.count != rows * blocks * np.dtype(dtype).itemsize:
            raise Unsafe("The block scales of a matrix are not stored as one float per block.")
        values = np.frombuffer(p.source.read(p.at, p.count), dtype)
    else:
        values, blocks = q.scale, 1
        if q.detailsType or values is None or len(values) != rows or q.quantizedDimension or np.any(q.zeroPoint):
            raise Unsafe("A matrix has neither a scale for each row with zero at zero nor a scale for each block.")
    return values.reshape(rows, blocks), scale


def peaks(graph, tensor, shape, rows_needed):
    """Largest absolute code per scale, including -128 and the high nibble of each packed pair."""
    p = place(graph, tensor)
    rows, width = map(int, tensor.shape)
    four = tensor.type == TYPE.INT4
    stride = width // (2 if four else 1)
    if not p or not stride or width % (2 if four else 1) or p.count != rows * stride or tensor.sparsity or tensor.isVariable:
        raise Unsafe("A matrix with small scales does not hold a whole number of bytes per row of constant weights.")
    top = np.empty((len(rows_needed), shape[1]), "<i2")
    step = max(1, (1 << 22) // width)
    # Fetch adjacent rows together, but never the gap between them.
    at = 0
    for end in [*(np.flatnonzero(np.diff(rows_needed) != 1) + 1), len(rows_needed)]:
        for start in range(at, end, step):
            n = min(step, end - start)
            raw = np.frombuffer(p.source.read(p.at + int(rows_needed[start]) * stride, n * stride), "i1")
            if four:
                codes = np.empty(raw.size * 2, "i1")
                codes[::2], codes[1::2] = (raw << 4) >> 4, raw >> 4
            else:
                codes = raw
            top[start : start + n] = np.abs(codes.astype("i2")).reshape(n, shape[1], -1).max(2)
        at = end
    return top


def matrices(graph, sub):
    for i, t in enumerate(sub.tensors):
        q = t.quantization
        if t.type not in (TYPE.INT8, TYPE.INT4) or len(listed(t.shape)) != 2 or not q or not place(graph, t):
            continue
        if not q.detailsType:
            if not len(listed(q.scale)):  # A mask can hold integers without scales.
                continue
            # A scale for the entire tensor or for a column needs no edit when it is already in range.
            if (len(q.scale) != t.shape[0] or q.quantizedDimension) and (q.scale >= LINE).all():
                continue
        yield i, t


def readers(graph, sub, i):
    found = []
    for op in sub.operators or ():
        positions = [j for j, t in enumerate(listed(op.inputs)) if t == i]
        if i in listed(op.outputs) or i in listed(op.intermediates):
            raise Unsafe("A matrix with small scales is written by an operator.")
        if not positions:
            continue
        name = graph.codes[op.opcodeIndex]
        if positions != [1] or name not in (LOOKUP, PRODUCT) or op.builtinOptions2 or len(listed(op.outputs)) != 1:
            raise Unsafe(f"A matrix with small scales is read by {name} in a way this tool can not undo.")
        if len(op.inputs) > 3 or len(op.inputs) == 3 and op.inputs[2] >= 0 or getattr(op.builtinOptions, "fusedActivationFunction", 0):
            raise Unsafe(f"A {name} with small scales adds a bias or applies an activation inside the operator.")
        out = sub.tensors[op.outputs[0]]
        if out.type != TYPE.FLOAT32 or out.isVariable or out.externalBuffer or place(graph, out) or out.sparsity:
            raise Unsafe(f"A {name} with small scales does not give a plain result in 32 bits.")
        if name == PRODUCT and (op.inputs[0] < 0 or sub.tensors[op.inputs[0]].type != TYPE.FLOAT32):
            raise Unsafe("A product with small scales needs an input in 32 bits.")
        found.append((name, op))
    if not found or i in listed(sub.inputs) or i in listed(sub.outputs):
        raise Unsafe("A matrix with small scales is a port of its graph or has no reader.")
    # The look-ahead layer reads candidates from the very head that scored
    # the verifier tokens. Both uses must undo the product's lift.
    if len({name for name, _ in found}) != 1:
        if not (sub.name in (b"decode", b"verify") and sub.tensors[i].name == b"head" and found[0][0] == PRODUCT
                and any(t.name == b"look.h" for t in sub.tensors)):
            raise Unsafe("Two kinds of operators read the same matrix with small scales.")
        for kind, op in found:
            if kind == LOOKUP:
                ids, out = sub.tensors[op.inputs[0]], sub.tensors[op.outputs[0]]
                if len(op.inputs) != 2 or ids.type != TYPE.INT32 or list(out.shape) != [*ids.shape, sub.tensors[i].shape[1]]:
                    raise Unsafe("The look-ahead layer cannot select one output row per token.")
    return found


class Lifts:
    def __init__(self, graph, *, measure_lookup=None):
        self.graph, self.model = graph, read_tables(graph)
        self.measure_lookup, self.least = measure_lookup, None
        self.changes, self.added = {}, defaultdict(Counter)
        seen, self.rows = {}, 0
        self.blocks, self.by_row, self.factors = {}, {}, {}
        shared = {}
        for sub in self.model.subgraphs:
            self._scan(sub, seen, shared)
        if self.changes:
            self._operators()

    def _scan(self, sub, seen, shared):
        graph = self.graph
        tables = {op.inputs[1 if name == LOOKUP else 0]: name for op in sub.operators or ()
                  if (name := graph.codes[op.opcodeIndex]) in (LOOKUP, "GATHER")}
        for i, t in matrices(graph, sub):
            s, block = scales(graph, sub, t)
            if not np.isfinite(s).all() or (s < 0).any():
                raise Unsafe("A matrix has a negative or nonfinite scale.")
            if i in tables:
                bound = 8 if t.type == TYPE.INT4 else 128
                large = np.flatnonzero((s > precision.LARGEST / bound).any(1))
                if len(large):
                    high = s[large].astype("f8")
                    if (high > precision.LARGEST).any() or (high * peaks(graph, t, s.shape, large) > precision.LARGEST).any():
                        raise TokenRange(tables[i])
            p = place(graph, t)
            layout = t.type, tuple(t.shape), s.dtype, s.shape, block is None
            if p in seen:
                previous, values, result = seen[p]
                if (result or (s < LINE).any()) and (previous != layout or not np.array_equal(s, values)):
                    raise Unsafe("Two graphs give the same matrix different scales or shapes.")
            else:
                result = self._power(t, s, block, sub, i)
                seen[p] = layout, s, result
            if p.at == self.measure_lookup and self.least is not None:
                if readers(graph, sub, i)[0][0] != LOOKUP:
                    raise Unsafe("The token buffer has a reader other than the lookup.")
            if result is None:
                continue
            k, raised, factors = result
            uses = readers(graph, sub, i)
            if shared.setdefault(p, uses[0][0]) != uses[0][0]:
                raise Unsafe("Two kinds of operators read the same stored matrix with small scales.")
            for kind, op in uses:
                if kind == PRODUCT and k > MAX_PRODUCT_POWER:
                    out = sub.tensors[op.outputs[0]]
                    if block or k != ROW_POWER or not len(listed(out.shape)) or out.shape[-1] != len(s):
                        raise Unsafe(f"A matrix product needs a factor of 2^{k} and cannot divide its result by row.")
                if factors is not None:
                    self.factors[op] = factors
                self.changes[op] = k
            if block is None:
                t.quantization.scale = raised.ravel()
            else:
                self._block(sub, t, block, raised, k)

    def _power(self, t, s, block, sub, i):
        rows = np.flatnonzero((s < LINE).any(1))
        if not len(rows):
            return None
        live = peaks(self.graph, t, s.shape, rows) != 0
        low = (s[rows] < LINE) & live
        if not low.any():
            return None
        self.rows += int(low.any(1).sum())
        least = float(s[rows][low].min())
        if place(self.graph, t).at == self.measure_lookup:
            # The processor graph stays intact. The decoder checks and packs this table itself.
            self.least = least
            return None
        # frexp gives an exponent one above the power of the leading bit, even just below a power of two.
        k = -13 - frexp(least)[1]
        if not least or k > 28:
            raise Unsafe("A nonzero weight has a scale too small to undo with two factors in 16 bits.")
        factors = None
        power = k
        if k == ROW_POWER and block is None and readers(self.graph, sub, i)[0][0] == PRODUCT:
            # Each changed row ends up in [2^-14, 2^-13). No other
            # result grows, and even tiny inputs keep all their bits.
            power = np.zeros_like(s, dtype=int)
            power[rows] = np.where(low, -13 - np.frexp(s[rows])[1], 0)
            factors = np.ldexp(np.ones(len(s), "<f4"), -power.ravel())
        raised = np.ldexp(s.astype("f8"), power)
        if block is None:
            empty = rows[~live[:, 0]]
            raised[empty] = s[empty]
        # Even the most negative code fits at smaller scales. Read the actual codes only where that bound fails.
        bound = 8 if t.type == TYPE.INT4 else 128
        large = np.flatnonzero((raised > precision.LARGEST / bound).any(1))
        if len(large):
            top = peaks(self.graph, t, s.shape, large)
            if block is None:
                empty = large[top[:, 0] == 0]
                raised[empty] = s[empty]
            high = raised[large]
            if (high > precision.LARGEST).any() or (high * top > precision.LARGEST).any():
                raise Unsafe(f"Lifting the scales of {(t.name or b'a matrix').decode()} by 2^{k} would leave the range of 16 bits.")
        raised = raised.astype(s.dtype)
        if block is None:
            self.by_row[place(self.graph, t)] = s, raised
        return k, raised, factors

    def _block(self, sub, tensor, block, raised, k):
        # The old buffer may have other readers, even in a different section. Keep it and give this matrix a private copy.
        d = tensor.quantization.details
        new = copy.copy(block)
        new.name = PREFIX + b"blocks_%d" % d.scales
        key = place(self.graph, block), raised.dtype, raised.shape, k
        if key not in self.blocks:
            self.blocks[key] = self._buffer(raised)
        new.buffer, new.externalBuffer = self.blocks[key], 0
        d.scales = len(sub.tensors)
        sub.tensors.append(new)

    def _buffer(self, values):
        b = tfl.BufferT()
        b.data = values.ravel().view("u1")
        self.model.buffers.append(b)
        return len(self.model.buffers) - 1

    def _code(self, kind):
        if kind not in self.codes:
            c = tfl.OperatorCodeT()
            c.builtinCode = c.deprecatedBuiltinCode = kind
            c.version = 1
            self.codes[kind] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(c)
        return self.codes[kind]

    def count(self, signature):
        s = self.graph.signatures[signature]
        sub = self.model.subgraphs[s.SubgraphIndex()]
        return self.added.get(sub, Counter())

    def _operators(self):
        used = {op.opcodeIndex for sub in self.model.subgraphs for op in sub.operators or ()}
        self.codes = {getattr(OP, self.graph.codes[i], None): i for i in sorted(used) if self.model.operatorCodes[i].version == 1}
        cells = {}
        for sub in self.model.subgraphs:
            if not any(op in self.changes for op in sub.operators or ()):
                continue
            line, factors, inputs = [], {}, {}

            def step(source, target, value, ids=None):
                data = np.asarray(value, "<f4")
                if ids is not None:
                    data = data[:, None]
                key = data.shape, data.tobytes()
                minimum = not data.ndim and value == REACH
                if key not in cells:
                    cells[key] = self._buffer(data)
                if key not in factors:
                    t = tfl.TensorT()
                    t.name, t.buffer, t.hasRank, t.shape = PREFIX + b"factor_%d" % cells[key], cells[key], True, np.array(data.shape, "<i4")
                    factors[key] = len(sub.tensors)
                    sub.tensors.append(t)
                factor = factors[key]
                if ids is not None:
                    # Select one reciprocal per candidate, without copying the output matrix.
                    pick = tfl.OperatorT()
                    pick.opcodeIndex = self._code(OP.EMBEDDING_LOOKUP)
                    pick.inputs = np.array([ids, factor], "<i4")
                    factor = intermediate(source)
                    sub.tensors[factor].shape = np.array([*sub.tensors[ids].shape, 1], "<i4")
                    pick.outputs = np.array([factor], "<i4")
                    line.append(pick)
                    self.added[sub][LOOKUP] += 1
                op = tfl.OperatorT()
                op.inputs, op.outputs = np.array([source, factor], "<i4"), np.array([target], "<i4")
                op.opcodeIndex = self._code(OP.MINIMUM if minimum else OP.MUL)
                options = "MaximumMinimumOptions" if minimum else "MulOptions"
                op.builtinOptionsType, op.builtinOptions = getattr(tfl.BuiltinOptions, options), getattr(tfl, options + "T")()
                line.append(op)
                self.added[sub]["MINIMUM" if minimum else "MUL"] += 1

            def intermediate(i):
                here = len(sub.tensors)
                original, t = sub.tensors[i], tfl.TensorT()
                t.name = PREFIX + b"result_%d" % here
                t.shape, t.shapeSignature, t.hasRank = original.shape, original.shapeSignature, original.hasRank
                sub.tensors.append(t)
                return here

            for op in sub.operators:
                k = self.changes.get(op)
                if not k:
                    line.append(op)
                elif op in self.factors:
                    line.append(op)
                    out = int(op.outputs[0])
                    here = intermediate(out)
                    op.outputs = np.array([here], "<i4")
                    ids = op.inputs[0] if self.graph.codes[op.opcodeIndex] == LOOKUP else None
                    step(here, out, self.factors[op], ids)
                elif self.graph.codes[op.opcodeIndex] == PRODUCT:
                    x = int(op.inputs[0])
                    if (x, k) not in inputs:
                        inputs[x, k] = intermediate(x)
                        step(x, inputs[x, k], 2.0**-k)
                    op.inputs = op.inputs.copy()
                    op.inputs[0] = inputs[x, k]
                    line.append(op)
                else:
                    line.append(op)
                    out = int(op.outputs[0])
                    steps = [2.0**-k] if k <= 14 else [2.0**-(k // 2), REACH, 2.0**-(k - k // 2)]
                    for value in steps:
                        here = intermediate(out)
                        line[-1].outputs = np.array([here], "<i4")
                        step(here, out, value)
            sub.operators = line

    def _pieces(self, size_only=False):
        places = self.graph.inside + [None] * (len(self.model.buffers) - len(self.graph.inside))
        return written(self.model, places, size_only=size_only)

    @cached_property
    def size(self):
        # The values of the scales do not affect the space for them. Looking at a file need not read every row.
        return self._pieces(size_only=True)

    def write(self):
        # Only when writing must we preserve even the unused scales of ordinary zero rows, byte for byte.
        for place, (original, raised) in self.by_row.items():
            stride = place.count // len(original)
            step = max(1, (1 << 22) // stride)
            for start in range(0, len(original), step):
                n = min(step, len(original) - start)
                raw = place.source.read(place.at + start * stride, n * stride)
                empty = ~np.frombuffer(raw, "u1").reshape(n, stride).any(1)
                raised[start:start + n][empty] = original[start:start + n][empty]
        return self._pieces()


def already_lifted(model):
    """Whether the graph holds factors or scales written by a previous lift."""
    return any(t.text(3).startswith(PREFIX.decode()) for g in model._subgraphs for t in g.tables(0))


def draft_fact(section):
    sums = " with 32-bit sums" if section.items.get(precision.NOTE) == precision.NOTES[precision.ACCUM] else ""
    return f"Draft restores the original scales and raises small ones with matching factors in the combined graph, keeping 16-bit activations{sums}."


def inspect(container, decoder):
    """Count each stored matrix of the decoder once across signatures."""
    plan = Lifts(open_graph(container, decoder))
    if plan.rows:
        if any(op.largeCustomOptionsOffset > 1 for sub in plan.model.subgraphs for op in sub.operators or ()):
            raise Unsafe("An operator has options behind the graph that would move when the scales change.")
        return plan


def fact(rows):
    noun, verb = ("row", "has") if rows == 1 else ("rows", "have")
    text = f"{rows:,} {noun} of the decoder's matrices {verb} a scale below 2^-14"
    if not rows:
        return text + " on a nonzero weight."
    return (text + ", which 16 bits can not hold. The tool raises the scales by a power of two. "
            "It divides the lookup result, product input or affected output rows by the same amount.")

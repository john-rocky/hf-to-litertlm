"""Replace just the stored matrix in a copy of the input graphs.

Where the token table keeps the old numbers, the products get a tensor
beside it.

Keep the codes in the embedder's section when two graphs share them. A
decoder can refer to that section even after its own weights move. Scales
are tensors local to each model, shared across its signatures.
"""
from copy import copy

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_inplace import same_bytes
from .container import Container
from .embedder import EMBEDDER
from .errors import Refused
from .fields import content, open_graph, readers, without
from .old_graph import OUTSIDE
from .pack import ALIGN, FIRST_ID, PAGE, VERSION, Weight, block_scale, row_scales, write_sections
from .regraph import Uses, read_tables, sweep, written


def buffer(model, data):
    b = tfl.BufferT()
    b.data = np.frombuffer(data, "u1")
    model.buffers.append(b)
    return len(model.buffers) - 1


def external(model, group, w):
    names = [g.name.decode() for g in model.externalBufferGroups or []]
    if group not in names:
        entry = tfl.ExternalBufferGroupT()
        entry.name = group.encode()
        model.externalBufferGroups = [*(model.externalBufferGroups or []), entry]
        names.append(group)
    b = tfl.ExternalBufferT()
    b.group, b.length = names.index(group), w.size
    b.id = max((x.id for x in model.externalBuffers or []), default=FIRST_ID - 1) + 1
    model.externalBuffers = [*(model.externalBuffers or []), b]
    return b


def beside_a_lookup(g, index, model):
    """A copy of the tensor for the products, where a lookup goes on reading the old one. Returns the number of the tensor that may change."""
    def kind(op):
        return model.operatorCodes[op.opcodeIndex].builtinCode

    names = [index, *(op.outputs[0] for op in g.operators if kind(op) == tfl.BuiltinOperator.DEQUANTIZE and op.inputs[0] == index)]
    readers = [op for op in g.operators if kind(op) in (tfl.BuiltinOperator.FULLY_CONNECTED, tfl.BuiltinOperator.EMBEDDING_LOOKUP) and op.inputs[1] in names]
    products = [op for op in readers if kind(op) == tfl.BuiltinOperator.FULLY_CONNECTED]
    if len(products) == len(readers):
        return index
    t = copy(g.tensors[index])
    t.name = (t.name or b"") + b"/output"
    g.tensors.append(t)
    for op in products:
        op.inputs = np.array([op.inputs[0], len(g.tensors) - 1, *op.inputs[2:]], op.inputs.dtype)
    return len(g.tensors) - 1


def change_tensor(g, index, model, w, scales, codes, outside):
    t = g.tensors[index]
    if t.type == tfl.TensorType.FLOAT16:
        # The old product may have read a widened copy. Remove only that conversion.
        for op in list(g.operators):
            if model.operatorCodes[op.opcodeIndex].builtinCode == tfl.BuiltinOperator.DEQUANTIZE and op.inputs[0] == index:
                widened = op.outputs[0]
                if widened in g.outputs:
                    raise Refused("The widened output matrix is itself an output of the graph.")
                for other in g.operators:
                    if other.inputs is not None and widened in other.inputs:
                        other.inputs = np.where(other.inputs == widened, index, other.inputs)
                g.operators.remove(op)
    for op in g.operators:
        if op.inputs is None or index not in op.inputs:
            continue
        kind = model.operatorCodes[op.opcodeIndex].builtinCode
        if kind not in (tfl.BuiltinOperator.FULLY_CONNECTED, tfl.BuiltinOperator.EMBEDDING_LOOKUP) or list(op.inputs).index(index) != 1:
            raise Refused("Another operator also reads the output matrix.")
    t.type, t.buffer, t.externalBuffer = tfl.TensorType.INT4, codes, outside.id if outside else 0
    t.quantization = tfl.QuantizationParametersT()
    if w.block:
        block_scale(g, t, w, scales)
    else:
        row_scales(t, w)


class ChangedGraph:
    def __init__(self, container, section, targets, owner, w, beside):
        self.graph = open_graph(container, section)
        self.model = model = read_tables(self.graph)
        before = Uses(model)
        initial = [{id(t): i for i, t in enumerate(g.tensors)} for g in model.subgraphs]
        self.targets = {(i, beside_a_lookup(model.subgraphs[i], j, model) if beside else j) for s, i, j in targets if s is section}
        self.new = None
        if owner:
            group = OUTSIDE if owner == section.model_type else f"{OUTSIDE}:{owner}"
            self.new = external(model, group, w)
        codes = 0 if owner else buffer(model, b"".join(w.codes()))
        scales = buffer(model, w.scales()) if w.block else None
        for i, j in sorted(self.targets):
            change_tensor(model.subgraphs[i], j, model, w, scales, codes, self.new)
        kept = sweep(model, before)
        self.places = [self.graph.inside[i] if i < len(self.graph.inside) else None for i in kept]
        self.mapping = [{indices[id(t)]: j for j, t in enumerate(g.tensors) if id(t) in indices}
                        for indices, g in zip(initial, model.subgraphs, strict=True)]

    def check_copy(self, new):
        """Prove the reference itself against OLD, before using it to judge another file."""
        old = self.graph
        checked = set()
        for i, mapping in enumerate(self.mapping):
            a, b = old.model.Subgraphs(i), new.model.Subgraphs(i)
            def links(kind, field, value):
                if kind in ("BlockwiseQuantization", "MultiAxisQuantization") and field in ("scales", "zeroPoints"):
                    return mapping.get(value, value)
                return None if kind == "Tensor" and field == "buffer" else value

            for first, last in mapping.items():
                x, y = a.Tensors(first), b.Tensors(last)
                if (i, first) in self.targets:
                    continue
                # The sweep may renumber buffers. Compare what the links point to as well.
                if content(x, links) != content(y, without("Tensor", "buffer")):
                    raise Refused("A tensor outside the output matrix changed in the reference graph.")
                key = x.Buffer(), y.Buffer(), x.ExternalBuffer()
                if key in checked:
                    continue
                checked.add(key)
                if not same_bytes(old.inside[x.Buffer()], new.inside[y.Buffer()]):
                    raise Refused("A constant outside the output matrix changed in the reference graph.")
                if key[2] and not same_bytes(old.outside[key[2]], new.outside[key[2]]):
                    raise Refused("An outside weight other than the output matrix changed in the reference graph.")

    def pieces(self):
        return written(self.model, self.places)

    def remaining(self, section):
        for b in self.model.externalBuffers or []:
            if b is not self.new and self.graph.places.outside(b.id)[2] is section:
                yield b


def replace_ranges(container, section, graphs, removed, w):
    """Copy the gaps as well as every other weight. Keep offsets aligned for readers further on."""
    if removed and any(s not in graphs for s in readers(container, section)):
        raise Refused("Another graph reads the section of the output matrix and its weights cannot be moved safely.")
    kept = [b for graph in graphs.values() for b in graph.remaining(section)]
    pieces, at, offset, shifts = [], 0, None, []
    for start, size in sorted(removed):
        # The same codes can have different scales in an unrelated tensor.
        if any((b.offset, b.length) == (start, size) for b in kept):
            continue
        if start < at:
            raise Refused("Two copies of the output matrix overlap.")
        if any(b.offset < start + size and b.offset + b.length > start for b in kept):
            raise Refused("A different weight also uses the bytes of the output matrix.")
        pieces.append(container.source.read(section.begin + at, start - at))
        count = 0
        if w and offset is None:
            offset, count = sum(map(len, pieces)), w.size
            pieces.extend(w.codes())
        at = start + size
        gap = (size - count) % PAGE if at < section.end - section.begin else 0
        pieces.append(bytes(gap))
        shifts.append((at, size - count - gap))
    pieces.append(container.source.read(section.begin + at, section.end - section.begin - at))
    for b in kept:
        # A gap of less than a page preserves the alignment of every later weight.
        b.offset -= sum(shift for end, shift in shifts if b.offset >= end)
    if w and offset is None:
        gap = bytes(-(section.end - section.begin) % ALIGN)
        offset = section.end - section.begin + len(gap)
        pieces.extend([gap, *w.codes()])
    return pieces, offset


def write_reference(path, container, targets, rounded, kept=()):
    """`kept` are the token tables that go on reading the old numbers."""
    w = Weight("head", {"head": rounded})
    stay = {m.at for m in kept}
    sections = list(dict.fromkeys(s for s, _, _ in targets))
    removed = {}
    for m in targets.values():
        if m.section:
            removed.setdefault(m.section, set()).update({(m.at - m.section.begin, m.tensor.place[1])} if m.at not in stay else ())
    owner = next((s.model_type for s in removed), None)
    if len(sections) > 1:
        owner = EMBEDDER if container.version >= VERSION else None
    graphs = {s: ChangedGraph(container, s, targets, owner, w, bool(stay)) for s in sections}
    changed, offset, extra = {}, None, []
    for s in container.sections:
        if s.kind == "TFLiteWeights" and (s in removed or s.model_type == owner):
            writes = s.model_type == owner
            changed[s], place = replace_ranges(container, s, graphs, removed.get(s, set()), w if writes else None)
            if writes:
                offset = place
    if owner and offset is None:
        extra.append(("TFLiteWeights", {"model_type": owner}, w.codes))
        offset = 0
    parts = []
    for s in container.sections:
        notes = {k: v for k, v in s.items.items() if k != "sha256"}
        if s in graphs:
            if graphs[s].new:
                graphs[s].new.offset = offset
            data = graphs[s].pieces
        else:
            data = lambda s=s: changed[s] if s in changed else (container.data(s),)
        parts.append((s.number, notes, data))
    write_sections(path, parts + extra, container.system, container.version)
    new = Container(path)
    for old, section in zip(container.sections, new.sections):
        if old in graphs:
            graphs[old].check_copy(open_graph(new, section))

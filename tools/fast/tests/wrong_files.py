"""Makes wrong copies of a right file, one for each mistake that a writer of such files can make.

    python wrong_files.py RIGHT FOLDER [name ...]

Each copy differs from RIGHT in one thing only. The test of the package has to refuse all of them."""
import copy
import struct
import sys
from pathlib import Path

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import litertlm_header_schema_py_generated as container
from litert_lm_builder import tflite_schema_py_generated as tfl
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

container.VDataCreator = container.VdataCreator
OP, TYPE = tfl.BuiltinOperator, tfl.TensorType


def packed(x, identifier=None):
    class Builder(flatbuffers.Builder):
        def StartVector(self, size, count, alignment):
            return super().StartVector(size, count, 16 if size == 1 else alignment)

    builder = Builder(1 << 20)
    builder.Finish(x.Pack(builder), file_identifier=identifier)
    return bytes(builder.Output())


class NotHere(Exception):
    """This file has no such part."""


class File:
    def __init__(self, path):
        self.bytes = Path(path).read_bytes()
        self.head = container.LiteRTLMMetaDataT.InitFromPackedBuf(self.bytes, 32)
        self.sections, self.changed = self.head.sectionMetadata.objects, {}
        for i, s in enumerate(self.sections):
            if s.dataType == container.AnySectionDataType.TFLiteModel:
                model = tfl.ModelT.InitFromPackedBuf(memoryview(self.bytes)[s.beginOffset : s.endOffset], 0)
                if any(d.signatureKey == b"decode" for d in model.signatureDefs):
                    self.at, self.model = i, model
        self.graphs = {d.signatureKey.decode(): self.model.subgraphs[d.subgraphIndex] for d in self.model.signatureDefs}
        self.ports = {d.signatureKey.decode(): {p.name.decode(): p.tensorIndex for p in d.inputs} for d in self.model.signatureDefs}

    def name(self, op):
        if op.builtinOptions2 is not None:
            return op.builtinOptions2.name.decode()
        code = self.model.operatorCodes[op.opcodeIndex]
        return next(k for k, v in vars(OP).items() if v == max(code.builtinCode, code.deprecatedBuiltinCode))

    def operators(self, graph, *names):
        return [op for op in graph.operators if self.name(op) in names]

    def values(self, graph, i):
        """The numbers of a constant, or None for a tensor that is computed."""
        t = graph.tensors[i]
        buffer = self.model.buffers[t.buffer]
        if buffer.offset > 1:  # it lies behind the graph
            data = self.bytes[self.sections[self.at].beginOffset + buffer.offset :][: buffer.size]
        else:
            data = None if buffer.data is None else np.asarray(buffer.data, "u1").tobytes()
        kinds = {TYPE.FLOAT32: "<f4", TYPE.FLOAT16: "<f2", TYPE.INT32: "<i4"}
        return None if data is None or t.type not in kinds else np.frombuffer(data, kinds[t.type])

    def stored(self, t):
        """The bytes of a matrix, wherever they lie."""
        if t.externalBuffer:
            x = next(x for x in self.model.externalBuffers if x.id == t.externalBuffer)
            weights = next(s for s in self.sections if s.dataType == container.AnySectionDataType.TFLiteWeights)
            return np.frombuffer(self.bytes, "u1", x.length, weights.beginOffset + x.offset)
        buffer = self.model.buffers[t.buffer]
        if buffer.offset > 1:
            return np.frombuffer(self.bytes, "u1", buffer.size, self.sections[self.at].beginOffset + buffer.offset)
        return np.asarray(buffer.data, "u1")

    def constant(self, graph, values, shape, kind):
        t, b = tfl.TensorT(), tfl.BufferT()
        b.data = np.frombuffer(values.tobytes(), "u1")
        self.model.buffers.append(b)
        t.name, t.type, t.shape, t.hasRank, t.buffer = b"changed", kind, np.array(shape, "i4"), True, len(self.model.buffers) - 1
        graph.tensors.append(t)
        return len(graph.tensors) - 1

    def matrices(self, graph):
        """[(place of its numbers, tensor)] of the products, in the order of the graph."""
        tensors = [graph.tensors[op.inputs[1]] for op in self.operators(graph, "FULLY_CONNECTED")]
        return [((t.externalBuffer, t.buffer), t) for t in tensors]

    def write(self, path):
        parts = [self.changed.get(i, self.bytes[s.beginOffset : s.endOffset]) for i, s in enumerate(self.sections)]
        far = [b for b in self.model.buffers if b.offset > 1]
        graph = packed(self.model, b"TFL3")
        if far:  # numbers behind the graph, named by their distance from its beginning
            front = min(b.offset for b in far)
            move = -(-(len(graph) + 4096) // 4096) * 4096 - front // 4096 * 4096
            for b in far:
                b.offset += max(0, move)
            graph = packed(self.model, b"TFL3").ljust(front + max(0, move), b"\0") + parts[self.at][front:]
        parts[self.at] = graph
        at = 16384
        for s, part in zip(self.sections, parts):
            s.beginOffset, s.endOffset = at, at + len(part)
            s.items = [x for x in s.items or [] if x.key != b"sha256"]
            at = -(-s.endOffset // 16384) * 16384
        head = packed(self.head)
        with open(path, "wb") as f:
            f.write(self.bytes[:24] + struct.pack("<Q", 32 + len(head)) + head)
            for s, part in zip(self.sections, parts):
                f.seek(s.beginOffset)
                f.write(part)


def q_scale(file, factor=1.01):
    """The attention of one layer multiplies its scores by a number that is 1 % too large."""
    graph = file.graphs["decode"]
    fused = file.operators(graph, "odml.qkv_norm_rope")
    if fused:
        op, port = fused[len(fused) // 2], 2
    else:
        plain = [(op, i) for op in file.operators(graph, "MUL") for i in (0, 1) if (v := file.values(graph, op.inputs[i])) is not None and v.size == 1 and 0 < v[0] < 1]
        if not plain:
            raise NotHere("a scale of q")
        op, port = plain[len(plain) // 2]
    values = file.values(graph, op.inputs[port])
    op.inputs = np.array(op.inputs)
    op.inputs[port] = file.constant(graph, (values * np.float32(factor)).astype("<f4"), graph.tensors[op.inputs[port]].shape, TYPE.FLOAT32)


def _swap(file, first, second):
    """Exchanges two matrices in every graph, each with its scales."""
    for graph in file.graphs.values():
        tensors = {place: t for place, t in file.matrices(graph)}
        if first in tensors and second in tensors:
            a, b = tensors[first], tensors[second]
            for field in ("buffer", "externalBuffer", "quantization"):
                x, y = getattr(a, field), getattr(b, field)
                setattr(a, field, y)
                setattr(b, field, x)


def swapped_layers(file):
    """The matrices behind the attention of two layers stand in each other's place."""
    slots = file.graphs["decode"].tensors[file.ports["decode"]["mask"]].shape[-1]
    found = [(place, tuple(t.shape)) for place, t in file.matrices(file.graphs["decode"])]
    layers = sum(name.startswith("kv_cache_k") for name in file.ports["decode"])
    a_layer = (len(found) - 1) // layers
    behind = {7: 3, 4: 1}.get(a_layer)  # q k v o gate up down, or qkv o gu down
    if behind is None:
        raise NotHere(f"a layer of 4 or 7 matrices (it has {a_layer}, {slots} slots)")
    one, two = layers // 2 - 1, layers // 2
    _swap(file, found[one * a_layer + behind][0], found[two * a_layer + behind][0])


def _reorder(file, wanted, order, codes=True):
    """Gives the rows of a matrix, or only their scales, another order in every graph."""
    for graph in file.graphs.values():
        for op in file.operators(graph, "FULLY_CONNECTED"):
            t = graph.tensors[op.inputs[1]]
            if (t.externalBuffer, t.buffer) != wanted:
                continue
            q, stored = t.quantization, file.stored(t).reshape(t.shape[0], -1)
            if q.details is None:
                q.scale = np.asarray(q.scale)[order]
            else:
                scales = graph.tensors[q.details.scales]
                values = file.values(graph, q.details.scales).reshape(t.shape[0], -1)
                q.details = copy.copy(q.details)
                q.details.scales = file.constant(graph, values[order], scales.shape, scales.type)
            if codes:
                new = graph.tensors[file.constant(graph, stored[order], t.shape, t.type)]
                new.quantization, op.inputs = q, np.array(op.inputs)
                op.inputs[1] = len(graph.tensors) - 1


def shifted_scales(file):
    """The scales of one matrix belong to the rows one further down."""
    places = file.matrices(file.graphs["decode"])
    place, t = places[len(places) // 2]
    _reorder(file, place, np.roll(np.arange(t.shape[0]), 1), codes=False)


def larger_scales(file, factor=1.01):
    """All numbers of one matrix are 1 % too large."""
    place, _ = file.matrices(file.graphs["decode"])[2]
    for graph in file.graphs.values():
        for op in file.operators(graph, "FULLY_CONNECTED"):
            t = graph.tensors[op.inputs[1]]
            if (t.externalBuffer, t.buffer) == place and t.quantization.details is None:
                t.quantization.scale = np.asarray(t.quantization.scale) * np.float32(factor)
            elif (t.externalBuffer, t.buffer) == place:
                scales = graph.tensors[t.quantization.details.scales]
                values = file.values(graph, t.quantization.details.scales)
                t.quantization.details = copy.copy(t.quantization.details)
                t.quantization.details.scales = file.constant(graph, (values * factor).astype(values.dtype), scales.shape, scales.type)


def q_and_k_exchanged(file):
    """In the matrix that holds q, k and v of the first layer the rows of k stand in front of those of q."""
    graph = file.graphs["decode"]
    place, t = file.matrices(graph)[0]
    _, heads, _, width = graph.tensors[file.ports["decode"]["kv_cache_k_0"]].shape
    q = t.shape[0] - 2 * heads * width
    if q <= heads * width:
        raise NotHere("a matrix that holds q, k and v")
    _reorder(file, place, np.concatenate([np.arange(q, q + heads * width), np.arange(q), np.arange(q + heads * width, t.shape[0])]))


def swapped_heads(file):
    """Two heads of a q stand in each other's place, each row with its own scales."""
    graph = file.graphs["decode"]
    place, t = file.matrices(graph)[0]
    order, width = np.arange(t.shape[0]), graph.tensors[file.ports["decode"]["kv_cache_k_0"]].shape[-1]
    order[: 2 * width] = np.roll(order[: 2 * width], width)
    _reorder(file, place, order)


def rotation_table(file, missing=0, signatures=None):
    """Cosine and sine come from tables with a row for every slot, in all graphs or the given signatures. With missing=0 the file is right."""
    for name in file.graphs if signatures is None else signatures:
        graph = file.graphs[name]
        slots = int(graph.tensors[file.ports[name]["mask"]].shape[-1])
        found = file.operators(graph, "COS", "SIN")
        if not found:
            raise NotHere("COS and SIN outside of a composite")
        turns = next(v for op in file.operators(graph, "MUL") for i in (0, 1) if (v := file.values(graph, op.inputs[i])) is not None and v.size > 1)
        angles = np.arange(slots - missing, dtype="f4")[:, None] * np.concatenate([turns, turns])[None]
        for op in found:
            table = (np.cos if file.name(op) == "COS" else np.sin)(angles).astype("<f4")
            op.opcodeIndex = _code(file, OP.GATHER)
            op.inputs = np.array([file.constant(graph, table, (1, *table.shape), TYPE.FLOAT32), file.ports[name]["input_pos"]], "i4")
            op.builtinOptionsType, op.builtinOptions = tfl.BuiltinOptions.GatherOptions, tfl.GatherOptionsT()
            op.builtinOptions.axis = 1


def short_table(file):
    """The tables of the rotation lack the row of the last slot."""
    rotation_table(file, missing=1)


def _code(file, operator):
    c = tfl.OperatorCodeT()
    c.builtinCode, c.deprecatedBuiltinCode, c.version = operator, operator, 1
    file.model.operatorCodes.append(c)
    return len(file.model.operatorCodes) - 1


def mask_of_some_heads(file):
    """In the graph for one token some heads get no mask: they see what lies in the slots behind the position."""
    graph, mask = file.graphs["decode"], file.ports["decode"]["mask"]
    shape, kind = graph.tensors[mask].shape, graph.tensors[mask].type
    copies = [op for op in file.operators(graph, "CONCATENATION") if len(op.inputs) > 1 and set(map(int, op.inputs)) == {mask}]
    if not copies:
        raise NotHere("a mask that is copied for each head")
    everything = np.ones(shape, "?") if kind == TYPE.BOOL else np.zeros(shape, "<f4")
    copies[0].inputs = np.array(copies[0].inputs)
    copies[0].inputs[-1] = file.constant(graph, everything, shape, kind)


def one_prompt_graph(file):
    """Only the longest prompt graph is wrong: its rotation starts one position too late."""
    name = max((n for n in file.graphs if n != "decode"), key=lambda n: graph_length(file, n))
    graph, position = file.graphs[name], file.ports[name]["input_pos"]
    readers = [op for op in file.operators(graph, "RESHAPE") if position in op.inputs]
    if not readers:
        raise NotHere("a reshape of the positions")
    out = copy.copy(graph.tensors[position])
    out.name = b"late"
    graph.tensors.append(out)
    add = tfl.OperatorT()
    add.opcodeIndex, add.inputs = _code(file, OP.ADD), [position, file.constant(graph, np.array([1], "<i4"), [1], TYPE.INT32)]
    add.outputs, add.builtinOptionsType, add.builtinOptions = [len(graph.tensors) - 2], tfl.BuiltinOptions.AddOptions, tfl.AddOptionsT()
    for op in readers:
        op.inputs = np.array([len(graph.tensors) - 2 if i == position else i for i in op.inputs], "i4")
    graph.operators.insert(0, add)


def graph_length(file, name):
    return int(np.prod(file.graphs[name].tensors[file.ports[name]["input_pos"]].shape))


def _attribute(op, name, change):
    o = op.builtinOptions2
    attributes = flexbuffers.Loads(np.asarray(o.compositeAttributes, "u1").tobytes())
    attributes[name] = change(attributes.get(name))
    o.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attributes)), "u1")


def _all(file, *names):
    found = [(graph, op) for graph in file.graphs.values() for op in file.operators(graph, *names)]
    if not found:
        raise NotHere(" or ".join(names))
    return found


def kernel_attributes(file):
    """The operator of the rotation tells a GPU kernel another base than the one its body computes with."""
    for _, op in _all(file, "odml.qkv_norm_rope", "odml.rope"):
        _attribute(op, "max_timescale", lambda base: base * 2)


def norm_epsilon(file):
    """The norms name another epsilon than their bodies compute with: a GPU goes by the name."""
    for _, op in _all(file, "odml.rms_norm"):
        _attribute(op, "epsilon", lambda _: 1e-3)


def norm_body(file):
    """The other way round: the released runtime runs these bodies, and ai-edge-litert goes by the attribute."""
    for index in {op.builtinOptions2.decompositionSubgraphIndex for _, op in _all(file, "odml.rms_norm")}:
        body = file.model.subgraphs[index]
        for op in file.operators(body, "ADD"):
            at, i = next((at, i) for at, i in enumerate(op.inputs) if file.values(body, i) is not None)
            op.inputs = np.array(op.inputs)
            op.inputs[at] = file.constant(body, np.full_like(file.values(body, i), 1e-3), body.tensors[i].shape, TYPE.FLOAT32)


def ring_buffer(file):
    """A GPU kernel is told that the cache begins again when it is full."""
    for _, op in _all(file, "odml.cache_update"):
        _attribute(op, "is_ring_buffer", lambda _: True)


def slots_in_use(file):
    """A GPU kernel is told that no slot of the cache is in use. No body reads this input."""
    for name, port in (("odml.runtime_bmm", 2), ("odml.sdpa_transposed", 4)):
        for graph, op in [(g, o) for g in file.graphs.values() for o in file.operators(g, name)]:
            op.inputs = np.array(op.inputs)
            op.inputs[port] = file.constant(graph, np.zeros(7, "<i4"), [1, 1, 1, 7], TYPE.INT32)


def slots_near_the_start(file):
    """A GPU kernel is told that the tokens begin at slot 3, when they begin before it. Further back it is told the truth."""
    for name, port in (("odml.runtime_bmm", 2), ("odml.sdpa_transposed", 4)):
        for graph, op in [(g, o) for g in file.graphs.values() for o in file.operators(g, name)]:
            later = tfl.OperatorT()
            later.opcodeIndex, later.outputs = _code(file, OP.MAXIMUM), [len(graph.tensors)]
            told = graph.tensors[op.inputs[port]]
            graph.tensors.append(copy.copy(told))
            later.inputs = [op.inputs[port], file.constant(graph, np.array([3, 0, 0, 0, 0, 0, 0], "<i4"), [1, 1, 1, 7], TYPE.INT32)]
            later.builtinOptionsType, later.builtinOptions = tfl.BuiltinOptions.MaximumMinimumOptions, tfl.MaximumMinimumOptionsT()
            graph.operators.insert(next(i for i, o in enumerate(graph.operators) if o is op), later)
            op.inputs = np.array(op.inputs)
            op.inputs[port] = later.outputs[0]


def no_head_size(file):
    """An operator of the cache lacks an attribute without which a GPU does not open the file. A CPU does not miss it."""
    for _, op in _all(file, "odml.cache_update"):
        attributes = flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes))
        del attributes["head_size"]
        op.builtinOptions2.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attributes)), "u1")


def hidden_too_low(file):
    """Hidden slots get -1e30 in the graph itself. In 16 bits that is minus infinity."""
    for graph, op in _all(file, "SELECT_V2"):
        op.inputs = np.array(op.inputs)
        op.inputs[2] = file.constant(graph, np.array(-1e30, "<f4"), [], TYPE.FLOAT32)


def hidden_slot(file):
    """The mask of an attention hides one slot far behind. A CPU obeys it, and a GPU kernel that is told "causal" does not read it."""
    for graph, op in _all(file, "odml.sdpa_transposed"):
        _attribute(op, "is_causal", lambda _: True)
        mask = graph.tensors[op.inputs[3]]
        seen = np.ones(mask.shape[-1], "?")
        seen[-2] = False
        both = tfl.OperatorT()
        both.opcodeIndex, both.outputs = _code(file, OP.LOGICAL_AND), [len(graph.tensors)]
        graph.tensors.append(copy.copy(mask))
        both.inputs = [op.inputs[3], file.constant(graph, seen, [1, 1, 1, len(seen)], TYPE.BOOL)]
        both.builtinOptionsType, both.builtinOptions = tfl.BuiltinOptions.LogicalAndOptions, tfl.LogicalAndOptionsT()
        graph.operators.insert(next(i for i, o in enumerate(graph.operators) if o is op), both)
        op.inputs = np.array(op.inputs)
        op.inputs[3] = both.outputs[0]


def _change_settings(file, change):
    at = next(i for i, s in enumerate(file.sections) if s.dataType == container.AnySectionDataType.LlmMetadataProto)
    s = file.sections[at]
    settings = LlmMetadata.FromString(file.bytes[s.beginOffset : s.endOffset])
    change(settings)
    file.changed[at] = settings.SerializeToString()


def stop_token(file):
    """An answer ends at another token."""

    def change(settings):
        del settings.stop_tokens[:]
        settings.stop_tokens.add().token_ids.ids.append(7)

    _change_settings(file, change)


def long_context(file):
    """The settings promise more tokens than the cache has slots."""
    _change_settings(file, lambda settings: setattr(settings, "max_num_tokens", 100000))


def other_graph(file):
    """The graph that makes vectors from tokens gives them 1 % too large."""
    found = [i for i, s in enumerate(file.sections) if s.dataType == container.AnySectionDataType.TFLiteModel and i != file.at]
    if not found:
        raise NotHere("a second graph")
    s = file.sections[found[0]]
    model = tfl.ModelT.InitFromPackedBuf(memoryview(file.bytes)[s.beginOffset : s.endOffset], 0)
    for graph in model.subgraphs:
        for t in graph.tensors:
            if t.quantization is not None and t.quantization.scale is not None:
                t.quantization.scale = np.asarray(t.quantization.scale) * np.float32(1.01)
    file.changed[found[0]] = packed(model, b"TFL3")


RIGHT = {"right_table": rotation_table}
WRONG = {
    f.__name__: f
    for f in (
        q_scale, swapped_layers, shifted_scales, larger_scales, q_and_k_exchanged, swapped_heads, short_table,
        mask_of_some_heads,
        one_prompt_graph, kernel_attributes, norm_epsilon, norm_body, ring_buffer, slots_in_use, slots_near_the_start, hidden_slot,
        no_head_size, hidden_too_low, stop_token, long_context,
        other_graph,
    )
}


def make(right, name, path):
    if name == "cut_short":
        data = Path(right).read_bytes()
        Path(path).write_bytes(data[: len(data) - max(100, len(data) // 100)])
        return
    file = File(right)
    (RIGHT | WRONG)[name](file)
    file.write(path)


def main():
    right, folder, names = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    for name in names or [*RIGHT, *WRONG, "cut_short"]:
        try:
            make(right, name, folder / f"{name}.litertlm")
            print("written", folder / f"{name}.litertlm")
        except NotHere as part:
            print("left out", name, ": the file does not have", part)


if __name__ == "__main__":
    main()

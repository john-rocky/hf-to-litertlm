"""Compare token-lookup graphs whose token table and output matrix share weights.
Account for replaced table storage, old FLOAT16-to-FLOAT32 conversions, and remapped buffer links."""
import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_inplace import same_bytes, tensors_of
from .embedder import EMBEDDER
from .errors import Refused
from .fields import Place, chosen, content, numbers, open_graph

KINDS = "TFLiteModel", "TFLiteWeights"
LINKS = {"SubGraph": ("inputs", "outputs"), "Operator": ("inputs", "outputs", "intermediates")}
SCALES = "BlockwiseQuantization", "MultiAxisQuantization"


def is_embedder(section):
    return section.model_type == EMBEDDER and section.kind in KINDS


def check_embedder(old, new, before, after):
    """The two sets of tables have already been identified by their token lookups."""
    try:
        a, b = Embedder(old, before), Embedder(new, after, int4=True)
        if a.structure != b.structure:
            raise Refused("its operators, tensors, signatures or metadata changed")
        if len(a.data) != len(b.data) or not all(same_bytes(x, y) for x, y in zip(a.data, b.data)):
            raise Refused("a buffer outside its token table changed")
    except (IndexError, KeyError, TypeError, ValueError, AttributeError) as why:
        raise Refused(f"The graph {EMBEDDER} has a broken table or buffer link.") from why
    except Refused as why:
        raise Refused(f"The graph {EMBEDDER}: {why}.") from why


def entries(table, field):
    get = getattr(table, field)
    return [get(i) for i in range(getattr(table, field + "Length")())]


def renumber(keys, removed):
    return {i: j for j, i in enumerate(i for i in keys if i not in removed)}


def scale_details(tensor):
    q = tensor.Quantization()
    return chosen(q, "details", "Details") if q and q.DetailsType() else None


def widenings(model, ops, tensors, targets):
    """The old lookup may first widen its FLOAT16 constant. INT4 goes directly to the lookup."""
    skip, sources = set(), {}
    for i, op in enumerate(ops):
        code = model.OperatorCodes(op.OpcodeIndex())
        if max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) != tfl.BuiltinOperator.DEQUANTIZE:
            continue
        inputs = numbers(op, "Inputs")
        if len(inputs) != 1 or inputs[0] not in targets or tensors[inputs[0]].Type() != tfl.TensorType.FLOAT16:
            continue
        source = inputs[0]
        result, = numbers(op, "Outputs")
        t = tensors[result]
        if (t.Type() != tfl.TensorType.FLOAT32 or numbers(t, "Shape") != numbers(tensors[source], "Shape")
                or t.Buffer() or t.ExternalBuffer() or t.IsVariable() or result in sources or op.IntermediatesLength()):
            raise Refused("the conversion of the FLOAT16 table is not a simple widening")
        for other in ops:
            if other is op or result not in tensors_of(other):
                continue
            kind = model.OperatorCodes(other.OpcodeIndex())
            if (max(kind.BuiltinCode(), kind.DeprecatedBuiltinCode()) != tfl.BuiltinOperator.EMBEDDING_LOOKUP
                    or numbers(other, "Inputs")[1:] != [result] or tensors_of(other).count(result) != 1):
                raise Refused("another operator reads the widened token table")
        sources[result] = source
        skip.add(i)
    return skip, sources


class Embedder:
    def __init__(self, container, tables, int4=False):
        sections = [s for s in container.sections if is_embedder(s)]
        models = [s for s in sections if s.kind == "TFLiteModel"]
        weights = [s for s in sections if s.kind == "TFLiteWeights"]
        if len(models) != 1 or len(weights) > 1:
            raise Refused("expected one token lookup model and at most one section of weights")
        section = models[0]
        graph = open_graph(container, section)
        model = graph.model
        subgraphs = entries(model, "Subgraphs")
        signatures = entries(model, "SignatureDefs")
        sig_ports = [(s.SubgraphIndex(), [*entries(s, "Inputs"), *entries(s, "Outputs")]) for s in signatures]
        self.tensors, self.tables, removed, options = [], [], [], []
        self.wide = []
        for i, sub in enumerate(subgraphs):
            tensors = entries(sub, "Tensors")
            targets = {j for s, k, j in tables if s is section and k == i}
            ops = entries(sub, "Operators")
            for op in ops:
                if (offset := op.LargeCustomOptionsOffset()) > 1:
                    size = op.LargeCustomOptionsSize()
                    if offset + size > graph.size:
                        raise Refused("an operator's options lie outside the graph section")
                    options.append(Place(graph.source, graph.begin + offset, size))
            used = set(numbers(sub, "Inputs") + numbers(sub, "Outputs"))
            used.update(t for op in ops for t in tensors_of(op))
            used.update(p.TensorIndex() for k, ports in sig_ports if i == k for p in ports)
            private = set()
            for j, t in enumerate(tensors):
                details = scale_details(t)
                if j in targets:
                    q = t.Quantization()
                    content(q)
                    row = (int4 and t.ShapeLength() == 2 and t.Shape(1) == 32 and details is None
                           and q.ScaleLength() == q.ZeroPointLength() == t.Shape(0) and not any(numbers(q, "ZeroPoint")))
                    if int4 and (q.MinLength() or q.MaxLength() or q.QuantizedDimension() or not row and (q.ScaleLength() or q.ZeroPointLength())):
                        raise Refused("its INT4 token table has quantization outside its block scales")
                if type(details).__name__ in SCALES:
                    (private if j in targets else used).update((details.Scales(), details.ZeroPoints()))
            private -= used | targets | {-1}
            skip, sources = widenings(model, ops, tensors, targets)
            self.wide.append((skip, sources))
            self.tensors.append(renumber(range(len(tensors)), private | sources.keys()) | {-1: -1})
            self.tables.append(targets)
            storage = [tensors[j] for j in private | targets]
            if int4 and any(t.ExternalBuffer() and t.Buffer() for t in storage):
                raise Refused("its INT4 token table has both an inside and an outside buffer")
            removed.extend(storage)

        kept = [subgraphs[i].Tensors(j) for i, links in enumerate(self.tensors) for j in links if j >= 0 and j not in self.tables[i]]
        metadata = entries(model, "Metadata")
        live = {0, *numbers(model, "MetadataBuffer"), *(m.Buffer() for m in metadata), *(t.Buffer() for t in kept)}
        self.buffers = renumber(range(model.BuffersLength()), {t.Buffer() for t in removed} - live)
        external = entries(model, "ExternalBuffers")
        by_id = {b.Id(): b for b in external}
        if len(by_id) != len(external) or 0 in by_id:
            raise Refused("duplicate or invalid outside buffer identifiers")
        self.external = renumber(by_id, {t.ExternalBuffer() for t in removed} - {0, *(t.ExternalBuffer() for t in kept)})
        used = {by_id[i].Group() for i in self.external}  # a group without a buffer is only a name
        groups = renumber(range(model.ExternalBufferGroupsLength()), set(range(model.ExternalBufferGroupsLength())) - used)

        # Header notes describe the model independently of its location and checksum.
        notes = lambda s: {k: v for k, v in s.items.items() if k != "sha256"}
        weights_notes = notes(weights[0]) if weights else {"model_type": EMBEDDER}
        self.structure = (
            notes(section), weights_notes,
            content(model, self.buffer_links, omit=("subgraphs", "buffers", "signatureDefs", "externalBuffers", "externalBufferGroups")),
            tuple(self.subgraph(i, sub) for i, sub in enumerate(subgraphs)),
            tuple(content(s, self.tensor_links(s.SubgraphIndex())) for s in signatures),
            tuple(content(model.Buffers(i), omit=("data", "offset")) + (model.Buffers(i).DataIsNone(), model.Buffers(i).Offset() > 1)
                  for i in self.buffers),
            content(model.Buffers(0)),
            tuple(content(model.ExternalBufferGroups(i)) for i in groups),
            tuple(content(by_id[i], lambda k, f, v: groups[v] if f == "group" else v, omit=("id", "offset")) for i in self.external),
        )
        self.data = options + [graph.inside[i] for i in self.buffers] + [graph.outside[i] for i in self.external]

    def buffer_links(self, kind, field, value):
        if kind in ("Tensor", "Metadata") and field == "buffer":
            return self.buffers[value]
        if kind == "Tensor" and field == "externalBuffer":
            return self.external[value] if value else -1
        if kind == "Model" and field == "metadataBuffer" and value is not None:
            return self.vector(value, self.buffers)
        return value

    @staticmethod
    def vector(value, indices):
        dtype, data = value
        return dtype, tuple(indices[int(i)] for i in np.frombuffer(data, dtype))

    def tensor_links(self, i):
        indices = self.tensors[i]
        inputs = indices | {j: indices[k] for j, k in self.wide[i][1].items()}

        def link(kind, field, value):
            if field in LINKS.get(kind, ()) and value is not None:
                return self.vector(value, inputs if (kind, field) == ("Operator", "inputs") else indices)
            if kind == "Operator" and field == "largeCustomOptionsOffset" and value > 1:
                return 2  # the bytes of these options are compared at their actual location
            if (kind == "TensorMap" and field == "tensorIndex") or (kind in SCALES and field in ("scales", "zeroPoints")):
                return indices[value]
            return self.buffer_links(kind, field, value)

        return link

    def subgraph(self, i, sub):
        link = self.tensor_links(i)
        table_fields = ("type", "buffer", "externalBuffer", "quantization")
        return (
            content(sub, link, omit=("tensors", "operators")),
            tuple(content(op, link) for j, op in enumerate(entries(sub, "Operators")) if j not in self.wide[i][0]),
            tuple((j in self.tables[i], content(sub.Tensors(j), link, omit=table_fields if j in self.tables[i] else ()))
                  for j in self.tensors[i] if j >= 0),
        )

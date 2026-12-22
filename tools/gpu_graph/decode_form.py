"""decode_form.py FILE.litertlm [--form A] [--check] [--keep OLD | --back OLD]: fewer GPU operations in the decode graph of a finished LiteRT-LM file, same weights.

docs/decode-form.md tells what it does, which files it takes and how it was checked. In short:

For decoder models whose q, k and v come from one matrix. In every layer the graph then splits that row in three, reshapes the parts,
turns q and k (odml.rope) and scales q: nine or ten operators. LiteRT's GPU delegate has one operator for the whole chain,
odml.qkv_norm_rope. It was made for models with a norm on q and k, and it always divides a head by its root mean square,
sqrt(mean(x^2) + epsilon). For a model without that norm, epsilon = GAIN^2 makes the divisor GAIN whatever the values are; the weight of k
is GAIN, and the weight of q is GAIN times the scale of q, so what comes out is x and x * scale.

    A    that operator in every layer. If the model has a norm in groups (K2 Horizon 7B), the norm becomes the same operator too, turning
         nothing, which saves a reshape in front of it.
    B    A, and the attention operator gets the query heads of one key head as rows. For tests: slower or faster depends on the runtime.

The file is changed in place: only the text graph (it keeps its length, zeros fill the rest) and the sha256 of its section in the header.
Weights, tokenizer, metadata, the prompt graphs and the inputs and outputs of `decode` stay as they are, and the script checks that before
it writes. Everything it needs (heads, widths, rotation, scale, layers, context) is read from the graph; what does not look as expected
stops it, and then nothing is written. --check does all of it but the writing. --keep OLD keeps the old graph (a few MB to a few hundred),
and --back OLD puts it back: the file is then the one from before, byte for byte.

Needs numpy, flatbuffers, ai-edge-litert and litert-lm-builder (all come with litert-torch). Exit 0: written, or already in this form;
3: the form does not fit this graph; anything else: a surprise. FILE.before holds the old graph while the new one is written.
"""
import argparse
import collections
import copy
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S
from flatbuffers import flexbuffers
from litert_lm_builder import litertlm_header_schema_py_generated as H

OP, TT, BO = S.BuiltinOperator, S.TensorType, S.BuiltinOptions
NAMES = {v: k for k, v in vars(OP).items() if isinstance(v, int)}


class DoesNotFit(Exception):
    pass


# ------------------------------------------------------------------------------------------------------- the file
def text_graph(path):
    """Where the text graph lies: its section, how much of that is the graph (`front`: large tables may hang behind it, named by their distance
    from the start of the section), and the place of the section's sha256 in the header."""
    with open(path, "rb") as f:
        head = f.read(32)
        assert head[:8] == b"LITERTLM", f"not a LiteRT-LM file: {path}"
        head += f.read(struct.unpack_from("<Q", head, 24)[0] - 32)
    md, found = H.LiteRTLMMetaData.GetRootAs(head[32:], 0).SectionMetadata(), []
    for i in range(md.ObjectsLength()):
        s, items = md.Objects(i), {}
        for j in range(s.ItemsLength()):
            kv = s.Items(j)
            if kv.ValueType() == H.VData.StringValue:
                v = H.StringValue()
                v.Init(kv.Value().Bytes, kv.Value().Pos)
                items[kv.Key().decode()] = v.Value().decode(), 32 + v._tab.Indirect(v._tab.Pos + v._tab.Offset(4)) + 4
        if s.DataType() == H.AnySectionDataType.TFLiteModel and items["model_type"][0].lower().endswith("prefill_decode"):
            sha, at = items.get("sha256", (None, None))
            assert sha is None or head[at:at + 64].decode() == sha and len(sha) == 64
            found.append(dict(begin=s.BeginOffset(), length=s.EndOffset() - s.BeginOffset(), sha=sha, sha_at=at))
    assert len(found) == 1, f"{len(found)} text graphs"
    place = found[0]
    skew = place["begin"] % mmap.ALLOCATIONGRANULARITY  # 0 on Linux and on a Mac; Windows maps from multiples of 65,536
    with open(path, "rb") as f, mmap.mmap(f.fileno(), skew + place["length"], offset=place["begin"] - skew, access=mmap.ACCESS_READ) as section:
        assert section[skew + 4:skew + 8] == b"TFL3"
        m = S.Model.GetRootAs(section, skew)
        far = [m.Buffers(i).Offset() for i in range(m.BuffersLength())]
    return dict(place, front=min([x for x in far if x > 1] or [place["length"]]))


def digest(path, place, front=b""):
    """sha256 of the section, with other bytes in its front."""
    h, at, end = hashlib.sha256(front), place["begin"] + len(front), place["begin"] + place["length"]
    with open(path, "rb") as f:
        f.seek(at)
        while at < end:
            part = f.read(min(end - at, 1 << 26))
            assert part, "the file ends early"
            h.update(part)
            at += len(part)
    return h.hexdigest()


def read(path, at, n):
    with open(path, "rb") as f:
        f.seek(at)
        raw = f.read(n)
    assert len(raw) == n, "the file ends early"
    return raw


def write(path, place, raw, sha):
    with open(path, "r+b") as f:
        f.seek(place["begin"])
        f.write(raw)
        if place["sha"]:
            f.seek(place["sha_at"])
            f.write(sha.encode())
        f.flush()
        os.fsync(f.fileno())


def undo(path):
    """A run that was cut off while it wrote left FILE.before: put the old section back first."""
    before = path + ".before"
    if not os.path.exists(before):
        return
    with open(before, "rb") as f:
        place, raw = json.loads(f.readline()), f.read()
    if len(raw) == place["front"] and hashlib.sha256(raw).hexdigest() == place["raw_sha"]:
        write(path, place, raw, place["sha"] or "")
        print("a run was cut off here: the old graph is back", flush=True)
    os.remove(before)  # shorter than it should be: that run had not begun to write the file


def replace(path, place, raw, new, sha, keep=None):
    before = path + ".before"
    with open(before, "wb") as f:
        f.write(json.dumps(dict(place, raw_sha=hashlib.sha256(raw).hexdigest())).encode() + b"\n" + raw)
        f.flush()
        os.fsync(f.fileno())
    write(path, place, new, sha)
    assert text_graph(path) == dict(place, sha=sha if place["sha"] else None) and digest(path, place) == sha
    if keep:
        shutil.move(before, keep)
    else:
        os.remove(before)


def back(path, old):
    """Put the graph that --keep kept back in its place."""
    with open(old, "rb") as f:
        place, raw = json.loads(f.readline()), f.read()
    now, raw_sha = text_graph(path), place.pop("raw_sha")
    assert [now[k] for k in ("begin", "length", "sha_at")] == [place[k] for k in ("begin", "length", "sha_at")], "not the file that this graph is from"
    assert len(raw) == place["front"] and hashlib.sha256(raw).hexdigest() == raw_sha, f"{old} is damaged"
    sha = digest(path, place, raw)
    assert place["sha"] in (None, sha), "the tables behind the graph are not those of the old file"
    write(path, place, raw, sha)
    assert text_graph(path) == place and digest(path, place) == sha


# ------------------------------------------------------------------------------------------------------- the graph
class Packer(flatbuffers.Builder):
    """The schema asks for 16-byte alignment of Buffer.data; the generated Python code writes it with 1."""

    def StartVector(self, elemSize, numElems, alignment):
        return super().StartVector(elemSize, numElems, 16 if elemSize == 1 else alignment)


def parse(raw):
    model = S.ModelT.InitFromPackedBuf(bytearray(raw), 0)
    for sg in model.subgraphs:  # plain lists where this script edits
        sg.inputs, sg.outputs = [int(x) for x in sg.inputs], [int(x) for x in sg.outputs]
        for op in sg.operators:
            op.inputs = [int(x) for x in op.inputs] if op.inputs is not None else []
            op.outputs = [int(x) for x in op.outputs] if op.outputs is not None else []
    return model


def pack(model):
    b = Packer(1 << 22)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def differ(a, b, path="", out=None):
    """Paths at which two unpacked models differ (floats by their bits)."""
    out = [] if out is None else out
    if len(out) > 20:
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        if a is None or b is None or x.shape != y.shape or x.tobytes() != y.astype(x.dtype).tobytes():
            out.append(path)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path} length {len(a)} {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                differ(x, y, f"{path}[{i}]", out)
    elif hasattr(a, "__dict__") and type(a) is type(b):
        for k in vars(a):
            differ(getattr(a, k), getattr(b, k), f"{path}.{k}", out)
    elif isinstance(a, float) and isinstance(b, float):
        if struct.pack("<d", a) != struct.pack("<d", b):
            out.append(path)
    elif type(a) is not type(b) and not (np.isscalar(a) and np.isscalar(b)) or a != b:
        out.append(f"{path} {a!r} {b!r}"[:200])
    return out


def unknown_fields(raw):
    """Tables of the graph with more fields than this schema knows (the Python code would drop them without a word)."""
    src = open(S.__file__, encoding="utf-8").read()
    known = {k: int(n) for k, n in re.findall(r"def (\w+)Start\(builder\):\s*(?:return )?builder\.StartObject\((\d+)\)", src)}
    bad = collections.Counter()

    def table(kind, t):
        pos = t._tab.Pos
        vt = pos - struct.unpack_from("<i", raw, pos)[0]
        used = [i for i in range((struct.unpack_from("<H", raw, vt)[0] - 4) // 2) if struct.unpack_from("<H", raw, vt + 4 + 2 * i)[0]]
        if used and used[-1] >= known[kind]:
            bad[kind] += 1
    m = S.Model.GetRootAs(raw, 0)
    table("Model", m)
    for kind in ("OperatorCodes", "Buffers", "Metadata", "SignatureDefs", "ExternalBuffers", "ExternalBufferGroups"):
        for i in range(getattr(m, kind + "Length")()):
            table({"Metadata": "Metadata"}.get(kind, kind[:-1]), getattr(m, kind)(i))
    for i in range(m.SubgraphsLength()):
        g = m.Subgraphs(i)
        table("SubGraph", g)
        for j in range(g.TensorsLength()):
            t = g.Tensors(j)
            table("Tensor", t)
            if t.Quantization() is not None:
                table("QuantizationParameters", t.Quantization())
        for j in range(g.OperatorsLength()):
            op = g.Operators(j)
            table("Operator", op)
            if op.BuiltinOptions2() is not None:
                o = S.StableHLOCompositeOptions()
                o.Init(op.BuiltinOptions2().Bytes, op.BuiltinOptions2().Pos)
                table("StableHLOCompositeOptions", o)
    return dict(bad)


class Graph:
    def __init__(self, model, index):
        self.model, self.index, self.sg = model, index, model.subgraphs[index]
        self.seed = self.sg.tensors[self.sg.inputs[0]]  # the form of a tensor as the exporter writes it
        self.refresh()

    def refresh(self):
        self.made, self.readers = {}, collections.defaultdict(list)
        for i, op in enumerate(self.sg.operators):
            for t in op.outputs:
                assert t not in self.made
                self.made[t] = i
            for t in op.inputs:
                if t >= 0:
                    self.readers[t].append(i)

    def kind(self, op):
        c = self.model.operatorCodes[op.opcodeIndex]
        k = NAMES[max(c.builtinCode, c.deprecatedBuiltinCode)]
        return op.builtinOptions2.name.decode() if k == "STABLEHLO_COMPOSITE" else k

    def attrs(self, op):
        return flexbuffers.Loads(bytes(np.asarray(op.builtinOptions2.compositeAttributes, dtype=np.uint8).tobytes()))

    def shape(self, t):
        s = self.sg.tensors[t].shape
        return [int(x) for x in s] if s is not None else []

    def const(self, t):
        x = self.sg.tensors[t]
        b = self.model.buffers[x.buffer]
        assert x.buffer and x.externalBuffer == 0 and (b.data is not None or b.offset > 1), f"tensor {t} is not a constant of the graph section"
        kind = {TT.FLOAT32: "<f4", TT.INT32: "<i4"}[x.type]
        return np.frombuffer(self.model.far(b.offset, b.size) if b.data is None else np.asarray(b.data, dtype=np.uint8).tobytes(), kind)

    def reader(self, t, kind=None):
        """The one operator that reads tensor t."""
        assert len(self.readers[t]) == 1 and t not in self.sg.outputs, (t, self.readers[t])
        op = self.sg.operators[self.readers[t][0]]
        assert kind is None or self.kind(op) == kind, (kind, self.kind(op))
        return op

    def tensor(self, name, kind, shape, const=None):
        x = copy.deepcopy(self.seed)
        x.name, x.type, x.shape, x.buffer = name.encode(), kind, np.array(shape, "<i4"), 0
        assert x.shapeSignature is None and x.externalBuffer == 0 and x.quantization.scale is None
        if const is not None:
            x.buffer = shared_buffer(self.model, np.asarray(const, {TT.FLOAT32: "<f4", TT.INT32: "<i4"}[kind]))
            assert int(np.prod(shape)) == np.asarray(const).size
        self.sg.tensors.append(x)
        return len(self.sg.tensors) - 1

    def op(self, builtin, inputs, outputs, options_type=0, options=None):
        x = S.OperatorT()
        codes = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in self.model.operatorCodes]
        x.opcodeIndex = codes.index(builtin)  # every operator used here is in the file already
        x.inputs, x.outputs, x.builtinOptionsType, x.builtinOptions = list(inputs), list(outputs), options_type, options
        return x


def shared_buffer(model, a):
    data = np.frombuffer(np.ascontiguousarray(a).tobytes(), np.uint8)
    for i, b in enumerate(model.buffers):
        if i and b.data is not None and len(b.data) == len(data) and np.array_equal(b.data, data) and i not in model.reserved:
            return i
    b = S.BufferT()
    b.data = data.copy()
    model.buffers.append(b)
    return len(model.buffers) - 1


def composite(g, name, attrs, inputs, outputs, body):
    x = copy.deepcopy(next(op for op in g.sg.operators if op.builtinOptions2 is not None))
    x.inputs, x.outputs = list(inputs), list(outputs)
    o = x.builtinOptions2
    o.name, o.compositeAttributes = name.encode(), np.frombuffer(bytes(flexbuffers.Dumps(attrs)), np.uint8).copy()
    o.decompositionSubgraphIndex = body
    return x


# ------------------------------------------------------------------------------------------------------- the bodies: what a CPU runs
class Body(Graph):
    """A new subgraph, the decomposition of one composite operator."""

    def __init__(self, model, name, inputs):
        old = next(sg for sg in model.subgraphs if sg.name.startswith(b"odml."))
        sg = copy.copy(old)
        sg.name, sg.tensors, sg.operators, sg.inputs, sg.outputs = name.encode(), [], [], [], []
        model.subgraphs.append(sg)
        self.model, self.index, self.sg, self.n, self.seed = model, len(model.subgraphs) - 1, sg, 0, old.tensors[int(old.inputs[0])]
        for i, (kind, shape) in enumerate(inputs):
            sg.inputs.append(self.tensor(f"arg{i}", kind, shape))

    def put(self, builtin, inputs, shape, options_type=0, options=None, kind=TT.FLOAT32):
        self.n += 1
        out = self.tensor(f"t{self.n}", kind, shape)
        self.sg.operators.append(self.op(builtin, inputs, [out], options_type, options))
        return out

    def ints(self, *v):
        return self.tensor(f"i{len(self.sg.tensors)}", TT.INT32, [len(v)], v)

    def scalar(self, v):
        return self.tensor(f"f{len(self.sg.tensors)}", TT.FLOAT32, [], np.float32(v))

    def mul(self, a, b, shape):
        return self.put(OP.MUL, [a, b], shape, BO.MulOptions, S.MulOptionsT())

    def add(self, a, b, shape):
        return self.put(OP.ADD, [a, b], shape, BO.AddOptions, plain(S.AddOptionsT()))

    def reshape(self, a, *shape):
        return self.put(OP.RESHAPE, [a, self.ints(*shape)], shape, kind=self.sg.tensors[a].type)

    def slice(self, a, begin, size):
        return self.put(OP.SLICE, [a, self.ints(*begin), self.ints(*size)], size)

    def norm(self, x, weight, heads, dim, eps):
        """x / sqrt(mean square + eps) * weight over the last dimension of [1, 1, heads, dim]."""
        o = S.ReducerOptionsT()
        o.keepDims = True
        full, one = [1, 1, heads, dim], [1, 1, heads, 1]
        mean = self.put(OP.MEAN, [self.mul(x, x, full), self.ints(3)], one, BO.ReducerOptions, o)
        inv = self.put(OP.RSQRT, [self.add(mean, self.scalar(eps), one)], one)
        return self.mul(self.mul(x, inv, full), weight, full)


def plain(o):
    o.potScaleInt16 = True  # the schema's default, as in the file's own ADD and SUB
    return o


def body_qkv(model, name, freq, heads, kv, dim, eps):
    """x [1, 1, (heads + 2 kv) dim], position, q weight, k weight -> q, k (scaled, turned) and v, each [1, heads, 1, dim]."""
    n, half = heads + 2 * kv, dim // 2
    b = Body(model, name, [(TT.FLOAT32, [1, 1, n * dim]), (TT.INT32, [1, 1]), (TT.FLOAT32, [dim]), (TT.FLOAT32, [dim])])
    x, position, qw, kw = b.sg.inputs
    h = b.reshape(x, 1, 1, n, dim)
    o = S.CastOptionsT()
    o.inDataType, o.outDataType = TT.INT32, TT.FLOAT32
    at = b.put(OP.CAST, [b.reshape(position, 1, 1, 1)], [1, 1, 1], BO.CastOptions, o)
    angle = b.mul(at, b.tensor("frequencies", TT.FLOAT32, [1, 1, half], freq), [1, 1, half])
    cos, sin = b.put(OP.COS, [angle], [1, 1, half]), b.put(OP.SIN, [angle], [1, 1, half])
    outs = []
    for first, count, w in ((0, heads, qw), (heads, kv, kw)):
        y = b.norm(b.slice(h, (0, 0, first, 0), (1, 1, count, dim)), w, count, dim, eps)
        part = [1, 1, count, half]
        left, right = b.slice(y, (0, 0, 0, 0), part), b.slice(y, (0, 0, 0, half), part)
        new_left = b.put(OP.SUB, [b.mul(left, cos, part), b.mul(right, sin, part)], part, BO.SubOptions, plain(S.SubOptionsT()))
        new_right = b.add(b.mul(right, cos, part), b.mul(left, sin, part), part)
        o = S.ConcatenationOptionsT()
        o.axis = 3
        y = b.put(OP.CONCATENATION, [new_left, new_right], [1, 1, count, dim], BO.ConcatenationOptions, o)
        outs.append(b.reshape(y, 1, count, 1, dim))
    outs.append(b.reshape(b.slice(h, (0, 0, heads + kv, 0), (1, 1, kv, dim)), 1, kv, 1, dim))
    b.sg.outputs = outs
    return b.index


def body_group_norm(model, name, groups, dim, eps):
    """h [1, 1, groups dim], position (not read), weight [dim] -> [1, groups, 1, dim]: the norm alone, nothing is turned."""
    b = Body(model, name, [(TT.FLOAT32, [1, 1, groups * dim]), (TT.INT32, [1, 1]), (TT.FLOAT32, [dim])])
    x, _, w = b.sg.inputs
    b.sg.outputs = [b.reshape(b.norm(b.reshape(x, 1, 1, groups, dim), w, groups, dim, eps), 1, groups, 1, dim)]
    return b.index


def body_rows(model, name, old, ctx, heads, rows, dim):
    """q [1, heads, rows, dim], K, V, mask [1, heads, 1, S] BOOL, param -> [1, heads, rows, dim]: the old body without its reshapes and its
    mask operators. `old` is the old body; its operators and constants are read, not assumed."""
    o = Graph(model, old)
    kinds = [o.kind(x) for x in o.sg.operators]
    assert kinds == ["RESHAPE", "CAST", "CONCATENATION", "NOT_EQUAL", "RESHAPE", "BATCH_MATMUL", "SELECT_V2", "SOFTMAX", "BATCH_MATMUL",
                     "RESHAPE"], kinds
    ops = o.sg.operators
    assert o.shape(ops[0].outputs[0]) == [1, heads, rows, dim] and o.shape(ops[8].outputs[0]) == [1, heads, rows, dim]
    assert len(ops[2].inputs) == rows and ops[2].builtinOptions.axis == 1 and o.shape(ops[4].outputs[0]) == [1, 1, rows, ctx]
    for x in (ops[5], ops[8]):
        assert x.builtinOptions.adjY and not x.builtinOptions.adjX
    assert ops[5].inputs == [ops[0].outputs[0], o.sg.inputs[1]] and ops[8].inputs == [ops[7].outputs[0], o.sg.inputs[2]]
    assert ops[6].inputs[:2] == [ops[4].outputs[0], ops[5].outputs[0]] and ops[7].builtinOptions.beta == 1.0
    fill = o.const(ops[6].inputs[2])
    assert fill.tolist() == [-10000.0], fill
    b = Body(model, name, [(TT.FLOAT32, [1, heads, rows, dim]), (TT.FLOAT32, [1, heads, ctx, dim]), (TT.FLOAT32, [1, heads, dim, ctx]),
                           (TT.BOOL, [1, heads, 1, ctx]), (TT.INT32, [1, 1, 1, 7])])
    q, k, v, mask, _ = b.sg.inputs
    s = b.put(OP.BATCH_MATMUL, [q, k], [1, heads, rows, ctx], BO.BatchMatMulOptions, copy.deepcopy(ops[5].builtinOptions))
    s = b.put(OP.SELECT_V2, [mask, s, b.scalar(-10000.0)], [1, heads, rows, ctx], BO.SelectV2Options, S.SelectV2OptionsT())
    s = b.put(OP.SOFTMAX, [s], [1, heads, rows, ctx], BO.SoftmaxOptions, copy.deepcopy(ops[7].builtinOptions))
    b.sg.outputs = [b.put(OP.BATCH_MATMUL, [s, v], [1, heads, rows, dim], BO.BatchMatMulOptions, copy.deepcopy(ops[8].builtinOptions))]
    return b.index


# ------------------------------------------------------------------------------------------------------- the edit
def sums_rightly(dim):
    """The GPU operator adds up a head of `dim` values by halving dim / 8 threads: only a power of two loses nothing."""
    return dim % 8 == 0 and (dim // 8) & (dim // 8 - 1) == 0


def gain(scale):
    """GAIN and GAIN * scale must both be (nearly) whole steps of a 16-bit float, or a GPU at 16 bits would change the scale of q."""
    def error(g):
        return abs(float(np.float16(g * scale)) / (g * scale) - 1)
    every = [32768.0 + 32 * i for i in range(1024)]  # each is a 16-bit float, and its square a 32-bit float
    best = 36928.0 if error(36928.0) < 2e-6 else min(every, key=error)
    assert error(best) < 2e-5, (best, scale, error(best))
    return best, float(np.float16(best * scale))


def qkv(g):
    """[(index of the matrix, its row, the operators to drop, [q, k, v], frequencies, rope attributes, scale, shape)] layer by layer."""
    sg, layers = g.sg, []
    for i, fc in enumerate(sg.operators):
        if g.kind(fc) != "FULLY_CONNECTED" or fc.outputs[0] in sg.outputs:
            continue
        x = src = fc.outputs[0]
        cut, drop = [sg.operators[r] for r in g.readers[x]], []
        if len(cut) == 1 and g.kind(cut[0]) == "RESHAPE" and cut[0].outputs[0] not in sg.outputs:
            drop, src = [cut[0]], cut[0].outputs[0]
            cut = [sg.operators[r] for r in g.readers[src]]
        if [g.kind(o) for o in cut] != ["SLICE"] * 3:
            continue
        step = np.cumprod([1] + g.shape(src)[::-1])[:-1][::-1]  # values per step of each dimension
        found = {}
        for o in cut:
            begin, size = g.const(o.inputs[1]), g.const(o.inputs[2])
            assert size.tolist() == g.shape(o.outputs[0])
            found[int((begin * step).sum())] = (o, int(size.prod()))
        parts, outs = sorted(found.items()), []
        shapes = [g.shape(g.reader(o.outputs[0], "RESHAPE").outputs[0]) for _, (o, _) in parts]
        heads, kv, dim = shapes[0][1], shapes[1][1], shapes[0][3]
        assert shapes == [[1, n, 1, dim] for n in (heads, kv, kv)], shapes
        assert [(at, n) for at, (_, n) in parts] == [(0, heads * dim), (heads * dim, kv * dim), ((heads + kv) * dim, kv * dim)], parts
        assert g.shape(x) == [1, 1, (heads + 2 * kv) * dim] and heads % kv == 0
        rope, scale = [], 1.0
        for part, (_, (o, _)) in enumerate(parts):
            drop.append(o)
            o = g.reader(o.outputs[0], "RESHAPE")
            drop.append(o)
            if part < 2:
                users = [sg.operators[r] for r in g.readers[o.outputs[0]]]
                if [g.kind(u) for u in users] != ["odml.rope"]:
                    raise DoesNotFit(f"q and k go to {', '.join(g.kind(u) for u in users)}, not to odml.rope: not a rotation the operator can do")
                o = users[0]
                drop.append(o)
                rope.append((o.inputs[1], g.attrs(o)))
                rope_body = o.builtinOptions2.decompositionSubgraphIndex
            if part == 0 and g.kind(g.reader(o.outputs[0])) == "MUL":
                o = g.reader(o.outputs[0], "MUL")
                drop.append(o)
                scale = g.const(o.inputs[1])
                assert scale.size == 1 and o.builtinOptions.fusedActivationFunction == 0
                scale = float(scale[0])
            outs.append(o.outputs[0])
        assert rope[0] == rope[1], rope
        user = g.reader(outs[1], "odml.cache_update")
        assert user.inputs[:2] == outs[1:] and g.reader(outs[2]) is user
        assert g.reader(outs[0], "odml.sdpa_transposed").inputs[0] == outs[0]
        position, turn = rope[0]
        assert sorted(turn) == ["max_timescale", "min_timescale", "proportion"] and turn["proportion"] == 1.0, turn
        b = Graph(g.model, rope_body)
        freq = [t for t in range(len(b.sg.tensors)) if b.shape(t)[-1:] == [dim // 2] and b.sg.tensors[t].buffer]
        freq = [b.const(t) for t in freq if b.sg.tensors[t].type == TT.FLOAT32]
        want = (turn["max_timescale"] / turn["min_timescale"]) ** (-np.arange(dim // 2) * 2 / dim) / turn["min_timescale"]
        assert len(freq) == 1 and np.allclose(freq[0], want, rtol=1e-6, atol=0)
        layers.append((i, x, drop, outs, freq[0], dict(heads=heads, kv=kv, dim=dim, turn=turn, scale=scale, position=position)))
    if not layers:
        raise DoesNotFit("no matrix whose row is split in q, k and v")
    c = layers[0][5]
    assert all(x[5] == c for x in layers), "the layers differ"
    if not sums_rightly(c["dim"]):
        raise DoesNotFit(f"heads of {c['dim']} values: the operator would lose some of them")
    return layers, c


def step1(g, form, log):
    """Split, rotation and scale of q, k, v -> one odml.qkv_norm_rope a layer."""
    model, sg = g.model, g.sg
    layers, c = qkv(g)
    heads, kv, dim, turn, position = c["heads"], c["kv"], c["dim"], c["turn"], c["position"]
    assert g.shape(position) == [1, 1] and sg.tensors[position].type == TT.INT32 and position in g.made
    k_weight, q_weight = gain(c["scale"])
    eps = k_weight * k_weight
    if form == "ctrl":
        q_weight = k_weight
    qw = g.tensor("decode_qkv_q_weight", TT.FLOAT32, [dim], np.full(dim, q_weight, "<f4"))
    kw = g.tensor("decode_qkv_k_weight", TT.FLOAT32, [dim], np.full(dim, k_weight, "<f4"))
    attrs = dict(num_heads=heads, num_kv_heads=kv, head_dim=dim, min_timescale=turn["min_timescale"], max_timescale=turn["max_timescale"],
                 proportion=1.0, epsilon=eps, has_v_norm=False)
    put, drop, ops = {x[0]: x for x in layers}, {id(o) for x in layers for o in x[2]}, []
    for i, op in enumerate(sg.operators):
        if id(op) not in drop:
            ops.append(op)
        if i in put:
            _, x, _, outs, freq, _ = put[i]
            body = body_qkv(model, f"odml.qkv_norm_rope.impl_{len(log['bodies'])}", freq, heads, kv, dim, eps)
            log["bodies"].append(body)
            ops.append(composite(g, "odml.qkv_norm_rope", attrs, [x, position, qw, kw], outs, body))
    sg.operators = ops
    g.refresh()
    log.update(layers=len(layers), heads=heads, key_heads=kv, head_dim=dim, rope_base=turn["max_timescale"], scale_of_q=c["scale"],
               q_weight=q_weight, k_weight=k_weight, minus=len(drop) - len(layers))
    return dict(c, layers=len(layers))


def step3(g, c, log):
    """RESHAPE and odml.rms_norm over n groups -> one odml.qkv_norm_rope that turns nothing."""
    model, sg, ops, count, drop = g.model, g.sg, [], 0, set()
    norms = [op for op in sg.operators if g.kind(op) == "odml.rms_norm"]
    shapes = {tuple(g.shape(op.inputs[0])) for op in norms}
    if len(shapes) != 1 or len(min(shapes)) != 4:
        log["group_norm"] = "none"
        return
    _, _, n, dim = min(shapes)
    if n == 1 or not sums_rightly(dim):
        log["group_norm"] = f"{n} x {dim}, left as it is" + ("" if n == 1 else ": the operator would lose some of the values")
        return
    row = [1, 1, n * dim]
    for op in norms:
        first = sg.operators[g.made[op.inputs[0]]]
        assert g.kind(first) == "RESHAPE" and g.reader(first.outputs[0]) is op
        drop.add(id(first))
    for op in sg.operators:
        if id(op) in drop:
            continue
        if g.kind(op) != "odml.rms_norm":
            ops.append(op)
            continue
        h, weight, eps = sg.operators[g.made[op.inputs[0]]].inputs[0], op.inputs[1], g.attrs(op)["epsilon"]
        if g.shape(h) != row:  # the first norm reads the token row [1, hidden]: take its [1, 1, hidden] view, which is there
            views = [sg.operators[r].outputs[0] for r in g.readers[h] if g.kind(sg.operators[r]) == "RESHAPE"]
            h = next(t for t in views if g.shape(t) == row)
        back = g.reader(op.outputs[0], "RESHAPE")
        assert g.shape(back.outputs[0]) == row and g.reader(back.outputs[0], "MUL").inputs[0] == back.outputs[0]
        assert (g.const(weight) == 1).all() and g.shape(weight) == [dim] and list(g.attrs(op)) == ["epsilon"] and 0 < eps < 1e-3
        body = body_group_norm(model, f"odml.qkv_norm_rope.impl_{len(log['bodies'])}", n, dim, eps)
        log["bodies"].append(body)
        sg.tensors[op.outputs[0]].shape = np.array([1, n, 1, dim], "<i4")
        ops.append(composite(g, "odml.qkv_norm_rope", dict(
            num_heads=n, num_kv_heads=0, head_dim=dim, min_timescale=1.0, max_timescale=1.0, proportion=0.0, epsilon=eps, has_v_norm=False),
            [h, c["position"], weight], op.outputs, body))
        count += 1
    assert count == len(drop) == 2 * c["layers"] + 1, count
    sg.operators = ops
    g.refresh()
    log.update(group_norm=f"{n} x {dim}, the same operator now", minus=log["minus"] + count)


def step2(g, c, log):
    """The attention operator gets the query heads of a key head as rows, and one mask row per key head."""
    model, sg, heads, kv, dim = g.model, g.sg, c["heads"], c["kv"], c["dim"]
    rows, sig = heads // kv, next(s for s in model.signatureDefs if s.signatureKey == b"decode")
    mask = next(t.tensorIndex for t in sig.inputs if t.name == b"mask")
    ctx = g.shape(mask)[-1]
    if rows == 1:
        raise DoesNotFit("every query head has its own key head")
    assert g.shape(mask) == [1, 1, 1, ctx] and sg.tensors[mask].type == TT.BOOL
    zero = g.tensor("decode_mask_zero", TT.FLOAT32, [], np.float32(0))
    numbers = g.tensor("decode_mask_f32", TT.FLOAT32, [1, 1, 1, ctx])
    eight = g.tensor(f"decode_mask_f32_{kv}", TT.FLOAT32, [1, kv, 1, ctx])
    mask8 = g.tensor(f"decode_mask_{kv}", TT.BOOL, [1, kv, 1, ctx])
    four = g.tensor("decode_rows_shape", TT.INT32, [4], [1, kv, rows, dim])
    cast, cat = S.CastOptionsT(), S.ConcatenationOptionsT()
    cast.inDataType, cast.outDataType, cat.axis = TT.BOOL, TT.FLOAT32, 1
    made = [g.op(OP.CAST, [mask], [numbers], BO.CastOptions, cast),
            g.op(OP.CONCATENATION, [numbers] * kv, [eight], BO.ConcatenationOptions, cat),
            g.op(OP.NOT_EQUAL, [eight, zero], [mask8], BO.NotEqualOptions, S.NotEqualOptionsT())]
    ops, layer = [], 0
    for op in sg.operators:
        if g.kind(op) != "odml.sdpa_transposed":
            ops.append(op)
            continue
        a = g.attrs(op)
        assert a == dict(from_cache_update=True, is_causal=True, k_ts_idx=2, v_ts_idx=3), a
        q, k, v, old_mask, _ = op.inputs
        cache = sg.operators[g.made[k]]
        assert old_mask == mask and g.kind(cache) == "odml.cache_update" and cache.outputs == [k, v]
        out = op.outputs[0]
        back = g.reader(out, "RESHAPE")
        assert g.shape(q) == g.shape(out) == [1, heads, 1, dim] and int(np.prod(g.shape(back.outputs[0]))) == heads * dim
        turned = g.tensor(f"decode_q_rows_{layer}", TT.FLOAT32, [1, kv, rows, dim])
        if not layer:
            ops += made  # before the first reader; they read only an input of the graph
        ops.append(g.op(OP.RESHAPE, [q, four], [turned]))
        op.inputs = [turned, k, v, mask8, op.inputs[4]]
        sg.tensors[out].shape = np.array([1, kv, rows, dim], "<i4")
        o = op.builtinOptions2
        o.decompositionSubgraphIndex = body_rows(model, f"odml.sdpa_transposed.rows_{layer}", o.decompositionSubgraphIndex, ctx, kv, rows, dim)
        o.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(dict(a, is_causal=False))), np.uint8).copy()
        ops.append(op)
        layer += 1
    assert layer == c["layers"]
    sg.operators = ops
    g.refresh()
    log.update(rows=rows, minus=log["minus"] - layer - len(made))


def scale_tensors(sg, tensors):
    """Tensors that hold the block scales of 4-bit weights: a weight names them in its quantization, no operator reads them."""
    out = set()
    for t in tensors:
        q = sg.tensors[t].quantization
        if q is not None and q.details is not None:
            assert type(q.details).__name__ == "BlockwiseQuantizationT" and q.details.zeroPoints in (0, -1), vars(q.details)
            out.add(int(q.details.scales))
    return out


def clean(g, first_body):
    """Drop the tensors of `decode` that nobody uses, and its unused bodies (they are the last ones of the file, so no other number moves)."""
    model, sg = g.model, g.sg
    sig = next(s for s in model.signatureDefs if s.signatureKey == b"decode")
    used = set(sg.inputs) | set(sg.outputs) | {t for op in sg.operators for t in list(op.inputs) + list(op.outputs) if t >= 0}
    used |= scale_tensors(sg, used)
    new = {t: i for i, t in enumerate(sorted(used))}
    dead = len(sg.tensors) - len(new)
    sg.tensors = [sg.tensors[t] for t in sorted(used)]
    for t in sg.tensors:
        if t.quantization is not None and t.quantization.details is not None:
            t.quantization.details.scales = new[int(t.quantization.details.scales)]
    sg.inputs, sg.outputs = [new[t] for t in sg.inputs], [new[t] for t in sg.outputs]
    for op in sg.operators:
        op.inputs, op.outputs = [new[t] if t >= 0 else t for t in op.inputs], [new[t] for t in op.outputs]
    for x in list(sig.inputs) + list(sig.outputs):
        x.tensorIndex = new[x.tensorIndex]
    bodies = []
    for op in sg.operators:
        if op.builtinOptions2 is not None:
            bodies.append(model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex])
            assert op.builtinOptions2.decompositionSubgraphIndex >= first_body
            op.builtinOptions2.decompositionSubgraphIndex = first_body + len(bodies) - 1
    assert len({id(b) for b in bodies}) == len(bodies)
    gone = len(model.subgraphs) - first_body - len(bodies)
    model.subgraphs = model.subgraphs[:first_body] + bodies
    g.refresh()
    return dead, gone


SAME_TYPE = {"RESHAPE": 1, "SLICE": 1, "MUL": 2, "ADD": 2, "SUB": 2, "COS": 1, "SIN": 1, "RSQRT": 1, "MEAN": 1, "SOFTMAX": 1, "CONCATENATION": 9,
             "BATCH_MATMUL": 2, "LOGISTIC": 1}  # operator -> how many of its inputs must have the type of its output


def ordered(model, index):
    """Every input is a graph input, a constant or was made before; no tensor is made twice; types and sizes fit; a body fits its operator."""
    g = Graph(model, index)
    sg = g.sg
    kind = lambda t: sg.tensors[t].type
    size = lambda t: int(np.prod(g.shape(t), dtype=np.int64))
    have = set(sg.inputs)
    for op in sg.operators:
        name = g.kind(op)
        for t in op.inputs:
            x = sg.tensors[t] if t >= 0 else None
            assert t < 0 or t in have or x.buffer or x.externalBuffer, (sg.name, t)
        assert not have & set(op.outputs)
        have |= set(op.outputs)
        out = op.outputs[0]
        assert all(kind(t) == kind(out) for t in op.inputs[:SAME_TYPE.get(name, 0)]), (sg.name, name)
        if name == "RESHAPE":
            assert size(op.inputs[0]) == size(out) and g.const(op.inputs[1]).tolist() == g.shape(out), (sg.name, g.shape(op.inputs[0]), g.shape(out))
        if name == "CAST" and op.builtinOptions is not None:
            assert (op.builtinOptions.inDataType, op.builtinOptions.outDataType) == (kind(op.inputs[0]), kind(out)), sg.name
        if name == "SELECT_V2":
            assert [kind(t) for t in op.inputs] == [TT.BOOL, kind(out), kind(out)]
        if op.builtinOptions2 is not None:
            b = Graph(model, op.builtinOptions2.decompositionSubgraphIndex)
            for mine, theirs in ((op.inputs, b.sg.inputs), (op.outputs, b.sg.outputs)):
                assert [(g.shape(t), kind(t)) for t in mine] == [(b.shape(t), b.sg.tensors[t].type) for t in theirs], (name, b.sg.name)
    assert set(sg.outputs) <= have


def weights_of(model, index):
    """What the operators of a subgraph read from outside it, with the scales of each weight: [(external buffer or bytes, block scales)]."""
    g, out = Graph(model, index), []
    for op in g.sg.operators:
        if g.kind(op) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
            for t in op.inputs:
                x = g.sg.tensors[t] if t >= 0 else None
                if x is not None and (x.buffer or x.externalBuffer):
                    q = x.quantization
                    s = g.sg.tensors[int(q.details.scales)] if q is not None and q.details is not None else None
                    out.append((x.externalBuffer, x.buffer, None if q is None or q.scale is None else hashlib.sha256(np.asarray(q.scale).tobytes()).hexdigest(),
                                None if s is None else (s.externalBuffer, s.buffer), g.shape(t), x.type))
    return out


def rebuild(raw, form, far):
    """The new graph and what was found. raw = the graph's bytes, far(offset, size) = data behind the graph in its section."""
    bad = unknown_fields(raw)
    assert not bad, f"the graph has fields that this ai-edge-litert does not know: {bad}"
    old, model = parse(raw), parse(raw)
    model.reserved, model.far = {x.buffer for x in model.metadata or []}, far
    index = next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey == b"decode")
    kinds = collections.Counter(Graph(model, index).kind(op) for op in model.subgraphs[index].operators)
    if kinds["odml.qkv_norm_rope"]:
        return None, dict(operators=sum(kinds.values()), kinds=dict(kinds.most_common()))
    bodies = [[op.builtinOptions2.decompositionSubgraphIndex for op in sg.operators if op.builtinOptions2 is not None] for sg in model.subgraphs]
    if not bodies[index]:
        raise DoesNotFit("no composite operators in decode")
    first_body = min(bodies[index])
    assert sorted(bodies[index]) == list(range(first_body, len(model.subgraphs))) and not any(bodies[len(model.signatureDefs):])
    assert all(max(b) < first_body for i, b in enumerate(bodies) if b and i != index)
    g, log = Graph(model, index), dict(bodies=[])
    c = step1(g, form, log)
    step3(g, c, log)
    if form == "B":
        step2(g, c, log)
    dead, gone = clean(g, first_body)
    after = collections.Counter(g.kind(op) for op in g.sg.operators)

    # what must stay equal
    assert sum(after.values()) == sum(kinds.values()) - log["minus"], after
    for i in range(first_body):
        if i != index:
            assert not differ(old.subgraphs[i], model.subgraphs[i]), f"subgraph {i} changed"
    for what in ("operatorCodes", "metadata", "externalBuffers", "externalBufferGroups", "description", "version"):
        assert not differ(getattr(old, what), getattr(model, what)), what
    assert not differ(old.buffers, model.buffers[:len(old.buffers)]), "an old buffer changed"
    for a, b in zip(old.signatureDefs, model.signatureDefs, strict=True):
        assert (a.signatureKey, a.subgraphIndex) == (b.signatureKey, b.subgraphIndex)
        for side in ("inputs", "outputs"):
            for x, y in zip(getattr(a, side), getattr(b, side), strict=True):
                s, t = old.subgraphs[a.subgraphIndex].tensors[x.tensorIndex], model.subgraphs[a.subgraphIndex].tensors[y.tensorIndex]
                assert x.name == y.name and not differ(s, t), (a.signatureKey, x.name)
    assert weights_of(old, index) == weights_of(model, index), "a matrix of decode reads other weights"
    ext = [sorted(t.externalBuffer for t in mm.subgraphs[index].tensors if t.externalBuffer) for mm in (old, model)]
    assert ext[0] == ext[1], "other weights than before"
    ctx = next(g.shape(t.tensorIndex)[-1] for t in next(s for s in model.signatureDefs if s.signatureKey == b"decode").inputs if t.name == b"mask")
    for i in [index] + list(range(first_body, len(model.subgraphs))):
        ordered(model, i)
        for t in model.subgraphs[i].tensors:
            s = [int(x) for x in t.shape] if t.shape is not None else []
            if ctx % 32 and s != [1, c["kv"], ctx, c["dim"]]:  # an odd context is a mark that LiteRT-LM replaces at load: only where it stood before
                assert all(x % ctx or (x == ctx and k == len(s) - 1) for k, x in enumerate(s)), (i, t.name, s)

    del model.reserved, model.far
    new = pack(model)
    assert not differ(model, parse(new)), "the written graph reads back differently"
    row = dict(form=form, operators=[sum(kinds.values()), sum(after.values())], **{k: v for k, v in log.items() if k not in ("bodies", "minus")},
               kinds=dict(after.most_common()), subgraphs=[len(old.subgraphs), len(model.subgraphs)], dead_tensors=dead, dead_bodies=gone,
               buffers=[len(old.buffers), len(model.buffers)])
    return new, row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--form", default="A", choices=["A", "B", "ctrl"], help="ctrl = A with a wrong scale of q, for tests: a check that passes it is no check")
    ap.add_argument("--check", action="store_true", help="do everything but write")
    ap.add_argument("--graph", metavar="OUT", help="also write the new graph to this file")
    ap.add_argument("--keep", metavar="OLD", help="keep the old graph in this file")
    ap.add_argument("--back", metavar="OLD", help="put a kept graph back, nothing else")
    a = ap.parse_args()
    assert not (a.keep and os.path.exists(a.keep)), f"already there: {a.keep}"
    if not a.check:
        undo(a.file)
    if a.back:
        back(a.file, a.back)
        print(f"THE OLD GRAPH IS BACK in {a.file}")
        return
    place = text_graph(a.file)
    raw, was = read(a.file, place["begin"], place["front"]), digest(a.file, place)
    assert place["sha"] in (None, was), "the text graph is not the one that the header names"
    try:
        new, row = rebuild(raw, a.form, lambda at, n: read(a.file, place["begin"] + at, n))
        if new is not None and len(new) > len(raw):
            raise DoesNotFit(f"the new graph takes {len(new)} bytes, its place in the file has {len(raw)}")
    except DoesNotFit as e:
        print(f"DOES NOT FIT {a.file}: {e}. Nothing written.")
        sys.exit(3)
    if new is None:
        print(json.dumps(row))
        print(f"ALREADY {a.file}: decode has odml.qkv_norm_rope. Nothing written.")
        return
    padded = new + b"\0" * (len(raw) - len(new))
    sha = digest(a.file, place, padded)
    row.update(graph_bytes=[len(raw), len(new)], tables_behind_it=place["length"] - len(raw), section_bytes=place["length"], old_sha256=was, sha256=sha)
    print(json.dumps(row, indent=1))
    if a.graph:
        with open(a.graph, "wb") as f:
            f.write(padded)
    if a.check:
        print(f"CHECK OK {a.file}: nothing written")
        return
    replace(a.file, place, raw, padded, sha, a.keep)
    print(f"FORM {a.form} WRITTEN {a.file}")


if __name__ == "__main__":
    main()

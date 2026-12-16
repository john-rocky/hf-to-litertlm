"""Read published and exported TFLite graphs and verify the merged file against both sources."""
import hashlib
import mmap

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb
from flatbuffers.flexbuffers import Loads

OLD, KV = 4099, 32771
PREFILLS = ("prefill_128", "prefill_1024")


def encode(obj, identifier=None):
    b = flatbuffers.Builder(1024)
    b.Finish(obj.Pack(b), file_identifier=identifier)
    return bytes(b.Output())


def mapped(path):
    with open(path, "rb") as f:
        return memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))


class Graph:
    def __init__(self, data, blob=b""):
        self.data, self.blob = data, blob
        self.m = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(data, 0))
        self.sigs = {s.signatureKey.decode(): s for s in self.m.signatureDefs}
        self.ext = {e.id: e for e in self.m.externalBuffers or []}
        assert len(self.ext) == len(self.m.externalBuffers or [])

    def payload(self, t):
        if t.externalBuffer:
            e = self.ext[t.externalBuffer]
            assert not t.buffer and e.packing == b"unpacked" and e.offset % 64 == 0
            assert self.m.externalBufferGroups[e.group].name == b"tflite_weights"
            assert e.offset + e.length <= len(self.blob)
            return self.blob[e.offset:e.offset + e.length]
        buf = self.m.buffers[t.buffer]
        if buf.size:
            assert buf.offset + buf.size <= len(self.data)
            return self.data[buf.offset:buf.offset + buf.size]
        return memoryview(buf.data) if buf.data is not None else memoryview(b"")

    def weights(self, key):
        g = self.m.subgraphs[self.sigs[key].subgraphIndex]
        for op in g.operators:
            code = self.m.operatorCodes[op.opcodeIndex]
            if (max(code.builtinCode, code.deprecatedBuiltinCode) in
                    (fb.BuiltinOperator.EMBEDDING_LOOKUP, fb.BuiltinOperator.FULLY_CONNECTED)
                    or op.builtinOptions2 and op.builtinOptions2.name == b"odml.rms_norm"):
                yield g.tensors[op.inputs[1]]


def calls(g):
    return [op.builtinOptions2 for op in g.operators if op.builtinOptions2]


def closure(m, index):
    result = {index}
    for attr in calls(m.subgraphs[index]):
        result.update(closure(m, attr.decompositionSubgraphIndex))
    return result


def same(a, b):
    assert len(a) == len(b)
    step = 8 << 20
    for i in range(0, len(a), step):
        assert bytes(a[i:i+step]) == bytes(b[i:i+step]), "Different tensor bytes"


def verify(result, published, src):
    # Resolve every edge, constant and opcode before restoring source indices
    # in memory. Canonical subgraph equality then covers all remaining fields.
    m = result.m
    assert list(result.sigs) == [*reversed(PREFILLS), "decode"]
    assert not any(b.size for b in m.buffers)
    assert m.version == published.m.version and m.description == published.m.description
    assert m.metadataBuffer is published.m.metadataBuffer is None
    for x, y in zip(m.metadata, published.m.metadata, strict=True):
        assert encode(x) == encode(y) and encode(m.buffers[x.buffer]) == encode(published.m.buffers[y.buffer])
    ids, seen, sizes, unique = set(), set(), {}, {}
    for key in result.sigs:
        weights = list(result.weights(key))
        assert len(weights) == 381
        for t in weights:
            data = result.payload(t)
            ext = t.externalBuffer
            assert t.type == (fb.TensorType.INT8 if ext else fb.TensorType.FLOAT32)
            assert len(data) == np.prod(t.shape) * (1 if ext else 4)
            loc = ("matrix", result.ext[ext].offset) if ext else ("norm", t.buffer)
            if loc not in unique:
                unique[loc] = hashlib.sha256(data).digest()
    assert len(unique) == len(set(unique.values())) == 381
    for key, sig in result.sigs.items():
        dec = key == "decode"
        ref = published if dec else src
        source = ref.sigs[key]
        todo = [(sig.subgraphIndex, source.subgraphIndex)]
        if not dec:
            sig.subgraphIndex = source.subgraphIndex
        assert encode(sig) == encode(source)
        shapes = masks = updates = 0
        paired = {}
        while todo:
            i, j = todo.pop()
            if i in paired:
                assert paired[i] == j
                continue
            assert i not in seen and j not in paired.values()
            seen.add(i)
            paired[i] = j
            a, b = m.subgraphs[i], ref.m.subgraphs[j]
            if dec:
                assert i == j
            for op, orig in zip(a.operators, b.operators, strict=True):
                assert encode(m.operatorCodes[op.opcodeIndex]) == encode(ref.m.operatorCodes[orig.opcodeIndex])
                op.opcodeIndex = orig.opcodeIndex
                u, v = op.builtinOptions2, orig.builtinOptions2
                if u:
                    todo.append((u.decompositionSubgraphIndex, v.decompositionSubgraphIndex))
                    u.decompositionSubgraphIndex = v.decompositionSubgraphIndex
                    if not dec and u.name == b"odml.cache_update":
                        assert Loads(bytes(u.compositeAttributes)) == dict(Loads(bytes(v.compositeAttributes)), cache_size=KV)
                        u.compositeAttributes = v.compositeAttributes
                        updates += 1
            for x, y in zip(a.tensors, b.tensors, strict=True):
                val, raw = result.payload(x), ref.payload(y)
                if x.externalBuffer:
                    assert x.externalBuffer not in ids and x.type == fb.TensorType.INT8
                    ids.add(x.externalBuffer)
                    assert len(val) == np.prod(x.shape)
                    sizes[result.ext[x.externalBuffer].offset] = len(val)
                if not dec and y.type == fb.TensorType.INT32 and raw and OLD in np.frombuffer(raw, "<i4"):
                    assert tuple(np.frombuffer(val, "<i4")) == (1, 1, 8 * int(key.split("_")[1]), KV)
                    masks += 1
                else:
                    same(val, raw)
                for field in ("shape", "shapeSignature"):
                    shape = getattr(x, field)
                    if shape is not None:
                        assert OLD not in shape
                        if not dec and KV in shape:
                            shapes += 1
                            setattr(x, field, np.where(shape == KV, OLD, shape))
                x.externalBuffer, x.buffer = y.externalBuffer, y.buffer
            assert encode(a) == encode(b), (key, i, j)
        if not dec:
            assert (shapes, masks, updates) == (757, 42, 42)
        print(key, len(paired), "subgraphs verified")
    assert seen == set(range(552)) and ids == set(result.ext) and len(ids) == 888
    assert len(sizes) == 296 and sum(b.data is not None and len(b.data) == 8192 for b in m.buffers) == 85
    end = 0
    for offset, size in sorted(sizes.items()):
        assert offset == end
        end += size
    assert end == len(result.blob) == 2516582400

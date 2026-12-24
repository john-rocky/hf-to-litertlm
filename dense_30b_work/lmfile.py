"""Read a packed .litertlm: sections, and the weights each signature uses, with their codes and scales."""
import hashlib
import io
import mmap
import re
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as tfl
from litert_lm_builder import litertlm_core, litertlm_header_schema_py_generated as S, litertlm_peek


def _names(cls):
    return {v: k for k, v in vars(cls).items() if isinstance(v, int)}


TYPES, OPS = _names(tfl.TensorType), _names(tfl.BuiltinOperator)


def _union(table, cls):
    o = cls()
    o.Init(table.Bytes, table.Pos)
    return o


class LmFile:
    def __init__(self, path):
        self.path = Path(path)
        md = litertlm_peek.read_litertlm_header(str(path), io.StringIO()).SectionMetadata()
        self.sections = []
        for i in range(md.ObjectsLength()):
            s, items = md.Objects(i), {}
            for j in range(s.ItemsLength()):
                kv = s.Items(j)
                if kv.ValueType() == S.VData.StringValue:
                    items[kv.Key().decode()] = _union(kv.Value(), S.StringValue).Value().decode()
            self.sections.append(dict(type=litertlm_core.any_section_data_type_to_string(s.DataType()),
                                      begin=s.BeginOffset(), end=s.EndOffset(), bytes=s.EndOffset() - s.BeginOffset(),
                                      model_type=items.get("model_type", "").lower(), sha256_header=items.get("sha256")))
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def section(self, kind, model_type=""):
        got = [s for s in self.sections if s["type"] == kind and s["model_type"].endswith(model_type)]
        assert len(got) == 1, (kind, model_type, got)
        return got[0]

    def raw(self, s):
        return self.mm[s["begin"]:s["end"]]

    def sha(self, s):
        h = hashlib.sha256()
        for a in range(s["begin"], s["end"], 64 << 20):
            h.update(self.mm[a:min(a + (64 << 20), s["end"])])
        return h.hexdigest()

    def graph(self, part="prefill_decode"):
        return Graph(self, part)


class Graph:
    def __init__(self, lm, part):
        self.lm, self.part = lm, part
        self.sec = lm.section("TFLiteModel", part)
        self.data = memoryview(lm.raw(self.sec))
        self.m = tfl.Model.GetRootAs(self.data)
        m = self.m
        self.groups = [m.ExternalBufferGroups(i).Name().decode() for i in range(m.ExternalBufferGroupsLength())]
        self.ext = {}
        for i in range(m.ExternalBuffersLength()):
            b = m.ExternalBuffers(i)
            self.ext[b.Id()] = (b.Group(), b.Offset(), b.Length())
        self.sigs = {m.SignatureDefs(i).SignatureKey().decode(): m.SignatureDefs(i) for i in range(m.SignatureDefsLength())}

    def place(self, t):
        """(absolute begin, length) of a tensor's bytes in the file, or None for a tensor without data."""
        if t.ExternalBuffer():
            g, off, n = self.ext[t.ExternalBuffer()]
            name = self.groups[g]
            part = self.part if name == "tflite_weights" else name.split(":", 1)[1].lower().removeprefix("tf_lite_")
            w = self.lm.section("TFLiteWeights", part)
            assert off + n <= w["bytes"]
            return w["begin"] + off, n
        b = self.m.Buffers(t.Buffer())
        if b.Offset() > 1:
            return self.sec["begin"] + b.Offset(), b.Size()
        if b.DataLength():
            a = b.DataAsNumpy()
            return self.sec["begin"] + (a.__array_interface__["data"][0] - np.frombuffer(self.data, np.uint8).__array_interface__["data"][0]), b.DataLength()
        return None

    def bytes_of(self, t):
        a, n = self.place(t)
        return np.frombuffer(self.lm.mm, np.uint8, count=n, offset=a)

    def signature(self, key):
        """Weights, op counts and composites of one signature."""
        g = self.m.Subgraphs(self.sigs[key].SubgraphIndex())
        weights, ops, comps, joins = [], {}, {}, {}
        for i in range(g.OperatorsLength()):
            op = g.Operators(i)
            code = self.m.OperatorCodes(op.OpcodeIndex())
            name = OPS[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
            ops[name] = ops.get(name, 0) + 1
            if name == "STABLEHLO_COMPOSITE":
                c = _union(op.BuiltinOptions2(), tfl.StableHLOCompositeOptions).Name().decode()
                comps[c] = comps.get(c, 0) + 1
            if name == "CONCATENATION":
                joins[tuple(op.InputsAsNumpy().tolist())] = g.Tensors(op.Outputs(0)).Name().decode()
            if name == "EMBEDDING_LOOKUP" and TYPES[g.Tensors(op.Inputs(1)).Type()] == "FLOAT32":
                assert "RopeTable" in g.Tensors(op.Outputs(0)).Name().decode()  # 0.9B's cos and sin
                assert not g.Tensors(op.Inputs(1)).ExternalBuffer(), "a float32 table outside the graph: the GPU refuses it"
            elif name in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
                weights.append(self.weight(g, op, name))
        return dict(weights=self.whole(weights, joins), ops=ops, composites=comps)

    def whole(self, weights, joins):
        """halves_form.py lets a graph read a matrix as two halves, which lie one behind the other in the file: here they are one matrix again. A pair that does not
        fit together stays two, and layers_of() then refuses the graph."""
        out = []
        for w in weights:
            v = out[-1] if out else None
            if v and w["op"] == v["op"] == "FULLY_CONNECTED" and w["vector"].startswith("halves_") and not v.get("halves"):
                low, high = v["vector"].startswith("halves_low_"), w["vector"].startswith("halves_high_")
                vector = joins.get((v["out"], w["out"])) if low and high else v["vector"] if w["vector"].startswith("halves_second_") and not low else None
                if vector and w["inp"] == v["inp"] and w["shape"] == v["shape"] and (w["dtype"], w["block"]) == (v["dtype"], v["block"]) \
                        and w["place"] == (v["place"][0] + v["place"][1], v["place"][1]):
                    out[-1] = {**v, "scope": vector, "shape": [2 * v["shape"][0], v["shape"][1]], "scales": np.concatenate([v["scales"], w["scales"]]),
                               "place": (v["place"][0], 2 * v["place"][1]), "halves": True}
                    continue
            out.append(w)
        return out

    def weight(self, g, op, kind):
        t = g.Tensors(op.Inputs(1))
        q = t.Quantization()
        vector = g.Tensors(op.Outputs(0)).Name().decode()
        w = dict(op=kind, scope=vector, vector=vector, inp=op.Inputs(0), out=op.Outputs(0), shape=t.ShapeAsNumpy().tolist(),
                 dtype=TYPES[t.Type()], block=0, place=self.place(t))
        if q is not None and q.DetailsType() == tfl.QuantizationDetails.BlockwiseQuantization:
            d = _union(q.Details(), tfl.BlockwiseQuantization)
            st = g.Tensors(d.Scales())
            assert TYPES[st.Type()] == "FLOAT16"
            w["block"] = d.BlockSize()
            w["scales"] = self.bytes_of(st).view("<f2").astype(np.float32).reshape(w["shape"][0], -1)
            assert w["scales"].shape[1] * w["block"] == w["shape"][1], w
        elif q is not None and q.ScaleLength():
            assert q.QuantizedDimension() == 0 and not np.any(q.ZeroPointAsNumpy())
            w["scales"] = q.ScaleAsNumpy().astype(np.float32).reshape(-1, 1)
            assert w["scales"].shape[0] == w["shape"][0], w
        return w

    def codes(self, w, a=0, b=None):
        """int8 codes of vectors a:b."""
        vectors, cols = w["shape"]
        b = vectors if b is None else b
        raw = np.frombuffer(self.lm.mm, np.uint8, count=w["place"][1], offset=w["place"][0])
        if w["dtype"] == "INT8":
            return raw[a * cols:b * cols].view(np.int8).reshape(b - a, cols)
        assert w["dtype"] == "INT4" and cols % 2 == 0, w["dtype"]
        x = raw[a * cols // 2:b * cols // 2].view(np.int8)
        out = np.empty((x.size, 2), np.int8)
        out[:, 0] = np.left_shift(x, 4) >> 4  # low nibble first
        out[:, 1] = x >> 4
        return out.reshape(b - a, cols)


def layers_of(weights, n_layers, m):
    """Name the decode signature's weights: [{qkv, o, gate_up, down}] per layer, the head and the token table."""
    h, qkv = m["hidden"], (m["heads"] + 2 * m["kv"]) * m["head_dim"]
    want = [("qkv", [qkv, h]), ("o", [h, m["heads"] * m["head_dim"]]), ("gate_up", [2 * m["mlp"], h]), ("down", [h, m["mlp"]])]
    fc = [w for w in weights if w["op"] == "FULLY_CONNECTED"]
    emb = [w for w in weights if w["op"] == "EMBEDDING_LOOKUP"]
    assert len(fc) == 4 * n_layers + 1 and len(emb) == 1, (len(fc), len(emb))
    out = []
    for i in range(n_layers):
        vector = {}
        for (role, shape), w in zip(want, fc[4 * i:4 * i + 4], strict=True):
            assert w["shape"] == shape, (i, role, w["shape"], shape)
            got = re.search(r"DecoderLayer_(\d+)/.*Linear_(\w+?)_proj", w["scope"])
            assert got and int(got[1]) == i and got[2] == role, (i, role, w["scope"])
            vector[role] = w
        out.append(vector)
    assert fc[-1]["shape"] == emb[0]["shape"] == [m["vocab"], h]
    return out, fc[-1], emb[0]

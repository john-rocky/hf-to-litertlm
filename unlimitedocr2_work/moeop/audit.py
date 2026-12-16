"""Check the expert layout, signature interfaces, and fully connected weights."""
import hashlib
import mmap
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as S
from flatbuffers import flexbuffers
from pack import published_section
from quant_decoder import census


def weights(graph, ext):
    result = {}
    with graph.open("rb") as fp, ext.open("rb") as fw:
        buf = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        raw = mmap.mmap(fw.fileno(), 0, access=mmap.ACCESS_READ)
        m = S.Model.GetRootAs(buf, 0)
        offsets = {x.Id(): (x.Offset(), x.Length()) for x in
                   (m.ExternalBuffers(i) for i in range(m.ExternalBuffersLength()))}

        def data(t):
            if t.ExternalBuffer():
                lo, size = offsets[t.ExternalBuffer()]
                return memoryview(raw)[lo:lo + size]
            b = m.Buffers(t.Buffer())
            if b.Size():
                return memoryview(buf)[b.Offset():b.Offset()+b.Size()]
            return memoryview(b.DataAsNumpy())

        for i in range(m.SignatureDefsLength()):
            sig = m.SignatureDefs(i)
            key = sig.SignatureKey().decode()
            sg = m.Subgraphs(sig.SubgraphIndex())
            ops = [sg.Operators(j) for j in range(sg.OperatorsLength())]
            fc, experts = [], []
            for op in ops:
                code = m.OperatorCodes(op.OpcodeIndex())
                if code.BuiltinCode() == S.BuiltinOperator.FULLY_CONNECTED:
                    t = sg.Tensors(op.Inputs(1))
                    dims = t.ShapeAsNumpy().tolist()
                    if max(dims) in (64*896, 2*64*896):
                        continue
                    h = hashlib.sha256(data(t))
                    if t.Type() == S.TensorType.INT8:
                        q = t.Quantization()
                        assert q.ScaleLength() == dims[0] and not np.any(q.ZeroPointAsNumpy())
                        h.update(q.ScaleAsNumpy())
                    fc.append((dims, t.Type(), h.hexdigest()))
                if code.CustomCode() != b"moe":
                    continue
                opts = flexbuffers.Loads(op.CustomOptionsAsNumpy().tobytes())
                assert opts == dict(activation="silu", weight_type="int8", num_experts=64,
                                    num_active_experts=6, model_dim=1280, hidden_dim=896,
                                    renormalized_top_weights=True)
                x, w, idx, first, gs, up, us, down, ds, scale = [sg.Tensors(j) for j in op.InputsAsNumpy()]
                n = 1 if key == "decode" else 280
                assert x.ShapeAsNumpy().tolist() == [1, n, 1280]
                for t in (w, idx):
                    assert t.ShapeAsNumpy().tolist() == [1, n, 6]
                assert w.Type() == S.TensorType.FLOAT32 and idx.Type() == S.TensorType.INT32
                assert not scale.ExternalBuffer() and scale.ShapeAsNumpy().tolist() == [1, 1, 1, 64]
                assert np.all(np.frombuffer(data(scale), np.float32) == 1)
                for t, s, o, d in [(first, gs, 896, 1280), (up, us, 896, 1280), (down, ds, 1280, 896)]:
                    assert not t.ExternalBuffer() and not s.ExternalBuffer()
                    assert t.Type() == S.TensorType.INT8 and s.Type() == S.TensorType.FLOAT32
                    assert t.ShapeAsNumpy().tolist() == [o, 64, 1, d] and len(data(t)) == o*64*d
                    assert s.ShapeAsNumpy().tolist() == [o, 64, 1, 1]
                    values = np.frombuffer(data(s), np.float32)
                    assert len(values) == o*64 and np.all(np.isfinite(values) & (values > 0))
                users = [m.OperatorCodes(other.OpcodeIndex()).BuiltinCode()
                         for other in ops if op.Outputs(0) in other.InputsAsNumpy()]
                assert sorted(users) == sorted([S.BuiltinOperator.MUL, S.BuiltinOperator.SUB]), users
                experts.append([first.Buffer(), up.Buffer(), down.Buffer()])
            result[key] = dict(fc=sorted(fc), experts=experts)
    return result


def main():
    old = published_section("TFLiteModel", "prefill_decode")
    new = Path("parts/model.tflite")
    a = weights(old, published_section("TFLiteWeights", "prefill_decode"))
    b = weights(new, Path("parts/tflite_weights"))
    ca, cb = census(old), census(new)
    assert set(a) == set(b) == {"decode", "prefill_280"}
    for k in a:
        assert a[k]["fc"] == b[k]["fc"], k
        print(k, len(a[k]["fc"]), "non-expert FC weights and scales identical")
        count = 11 if k == "decode" else 10
        assert len(b[k]["experts"]) == count
        hist = cb["signatures"][k]["ops"]
        assert "ONE_HOT" not in hist and hist["TOPK_V2"] == count
        assert ca["signatures"][k]["io"] == cb["signatures"][k]["io"]
        for c in (ca, cb):
            sig = c["signatures"][k]
            print(k, sig["ops"], sig["fc_weights"])
    assert len(set(sum(b["decode"]["experts"], []))) == 33
    assert sorted(b["prefill_280"]["experts"]) == sorted(b["decode"]["experts"][:10])
    print("PASS inline expert weights, per-channel scales, unit multipliers, two guard consumers")


if __name__ == "__main__":
    main()

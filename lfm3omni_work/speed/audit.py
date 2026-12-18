"""Audit decoder signatures and compare every normalized weight role with the release."""
from collections import Counter
import json
import mmap
from pathlib import Path
import re
import sys

from litert_lm_builder import tflite_schema_py_generated as fb
from flatbuffers import flexbuffers
import numpy as np

from container_io import sections

OP = fb.BuiltinOperator
T = fb.TensorType
NAMES = {v: k for k, v in vars(OP).items() if isinstance(v, int)}
TYPES = {v: k for k, v in vars(T).items() if isinstance(v, int)}
COLS = ["odml.short_conv_step", "odml.cache_update", "odml.sdpa_transposed", "odml.runtime_bmm",
        "odml.qkv_norm_rope", "odml.swiglu", "odml.rms_norm", "DYNAMIC_UPDATE_SLICE", "BATCH_MATMUL"]
LENGTHS = {"decode": 1, **{f"prefill_{n}": n for n in [1024, 256, 64, 16, 4, 1]}}
LAYERS = json.loads(Path("src/config.json").read_text())["text_config"]["layer_types"]


def signature_io(sg, items, count):
    return {items(i).Name().decode(): sg.Tensors(items(i).TensorIndex()).ShapeAsNumpy().tolist()
            for i in range(count)}


def identify(shape, scope, seen):
    if shape == [128000, 2048]:
        return ["lm_head"]
    layer = re.search(r"DecoderLayer_(\d+)", scope)
    if not layer:
        raise ValueError((shape, scope))
    i = int(layer[1])
    prefix = f"{i:02}."
    if shape == [7680, 2048]:
        roles = ["w1" if "Linear_w1" in scope.split(";")[0] else "w3"]
        assert "Linear_" + roles[0] in scope.split(";")[0], scope
    elif shape == [15360, 2048]:
        roles = ["w1", "w3"]
    elif shape == [2048, 7680]:
        roles = ["w2"]
    elif LAYERS[i] == "conv":
        roles = [{6144: "conv.in", 2048: "conv.out"}[shape[0]]]
    elif shape == [3072, 2048]:
        roles = ["q", "k", "v"]
    elif shape == [512, 2048]:
        roles = ["v" if prefix + "k" in seen else "k"]
    elif shape == [2048, 2048]:
        roles = ["out" if prefix + "q" in seen else "q"]
    elif shape == [16, 2048]:
        roles = ["attn_gate"]
    else:
        raise ValueError((shape, scope))
    return [prefix + role for role in roles]


def constants(graph, model, key):
    # The release stores some seven-tap kernels as seven separate vectors.
    for idx in range(graph.TensorsLength()):
        t = graph.Tensors(idx)
        b = model.Buffers(t.Buffer())
        if not (b.Size() or b.DataLength() or t.ExternalBuffer()) or not t.ShapeLength():
            continue
        shape = t.ShapeAsNumpy().tolist()
        if shape in ([2048], [128]):
            role = "norm" if shape == [2048] else "qk_norm"
        elif len(shape) == 3 and 2048 in shape and np.prod(shape) in (2048, 7 * 2048):
            role = "conv.taps"
        else:
            continue
        yield dict(signature=key, tensor=idx, shape=shape, role=role, name=t.Name().decode(),
                   buffer=t.Buffer(), external=t.ExternalBuffer(), dtype=TYPES[t.Type()],
                   granularity="none", scale_dtype=None)


def inspect_graph(data, label, packed):
    start = sections(data)[3].BeginOffset() if packed else 0
    model = fb.Model.GetRootAsModel(data, start)
    rows, weights, vectors = {}, [], []
    print(label, *COLS, "conv_L_cache conv_state")
    for idx in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(idx)
        key = sig.SignatureKey().decode()
        sg = model.Subgraphs(sig.SubgraphIndex())
        ins = signature_io(sg, sig.Inputs, sig.InputsLength())
        outs = signature_io(sg, sig.Outputs, sig.OutputsLength())
        counts, attrs, seen = Counter(), [], {}
        vectors.extend(constants(sg, model, key))
        for j in range(sg.OperatorsLength()):
            op = sg.Operators(j)
            code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
            name = NAMES[code]
            if code == OP.STABLEHLO_COMPOSITE:
                opt = fb.StableHLOCompositeOptions()
                tab = op.BuiltinOptions2()
                opt.Init(tab.Bytes, tab.Pos)
                name = opt.Name().decode()
                if name == COLS[0]:
                    attr = flexbuffers.Loads(bytearray(opt.CompositeAttributesAsNumpy()))
                    attrs.append(attr["conv_L_cache"])
            counts[name] += 1
            if code != OP.FULLY_CONNECTED:
                continue
            t = sg.Tensors(op.Inputs(1))
            shape = t.ShapeAsNumpy().tolist()
            scope = sg.Tensors(op.Outputs(0)).Name().decode()
            roles = identify(shape, scope, seen)
            q = t.Quantization()
            scales = q.ScaleLength() if q else 0
            scale_dtype = str(q.ScaleAsNumpy().dtype) if scales else None
            granularity = "none"
            if q and q.DetailsType() == fb.QuantizationDetails.BlockwiseQuantization:
                granularity = "blockwise"
            elif scales:
                granularity = "channel" if scales == shape[0] and q.QuantizedDimension() == 0 else "other"
                assert np.all(np.isfinite(q.ScaleAsNumpy()) & (q.ScaleAsNumpy() > 0))
                assert not q.ZeroPointLength() or not np.any(q.ZeroPointAsNumpy())
            dtype = TYPES[t.Type()]
            for role in roles:
                assert role not in seen, (role, scope)
                seen[role] = [dtype, granularity, scale_dtype]
            weights.append(dict(signature=key, op=j, tensor=op.Inputs(1), buffer=t.Buffer(),
                                external=t.ExternalBuffer(), name=t.Name().decode(), roles=roles,
                                shape=shape, dtype=dtype, granularity=granularity, scales=scales,
                                scale_dtype=scale_dtype, scope=scope,
                                activation=TYPES[sg.Tensors(op.Inputs(0)).Type()]))
        conv = sorted(set(tuple(v) for k, v in ins.items() if k.startswith("kv_cache_c_")))
        print(key, *(counts[k] for k in COLS), sorted(set(attrs)), conv)
        print("inputs", ins, "outputs", outs)
        print("FC", counts["FULLY_CONNECTED"], "roles", len(seen))
        rows[key] = dict(inputs=ins, outputs=outs, counts=counts, conv_L_cache=attrs, roles=seen)
    return dict(signatures=rows, weights=weights, vectors=vectors)


def verify(report, label, mode):
    rows = report["signatures"]
    assert set(rows) == set(LENGTHS)
    expected = ["FLOAT32", "none", None] if mode == "float" else ["INT8", "channel", "float32"]
    reference = None
    if label == "C" and mode != "float":
        reference = json.loads(Path("records/PUB-graph.json").read_text())["signatures"]["decode"]["roles"]
    assert all(w["activation"] == "FLOAT32" for w in report["weights"])
    for key, row in rows.items():
        counts = Counter(row["counts"])
        if label == "C":
            if not (counts[COLS[0]] and counts[COLS[1]]):
                raise RuntimeError("STOP missing C composite " + key)
            assert counts[COLS[0]] == 13 and counts[COLS[1]] == 11
            assert set(row["conv_L_cache"]) == {7}
            assert not counts["DYNAMIC_UPDATE_SLICE"] and not counts["BATCH_MATMUL"]
        ins, outs = row["inputs"], row["outputs"]
        assert ins["embeddings"] == [1, LENGTHS[key], 2048]
        assert ins["mask"][-1] == 4096
        states = [v for k, v in ins.items() if k.startswith("kv_cache_c_")]
        assert states == ([[1, 2048, 6]] if label == "PUB" else [[1, 6, 2048]]) * 13
        kv = [v for k, v in ins.items() if k.startswith(("kv_cache_k_", "kv_cache_v_"))]
        assert len(kv) == 22 and all(4096 in v for v in kv)
        if label == "PUB":
            assert outs["hidden"] == ins["embeddings"]
        if key == "decode":
            assert outs["logits"][-1] == 128000
        roles = row["roles"]
        assert len(roles) == 153 + int("lm_head" in roles) and ("lm_head" in roles or key != "decode")
        if reference:
            # A prefill head, when exported, has the published decode head's role.
            want = {k: v for k, v in reference.items() if k != "lm_head" or k in roles}
            diff = {k: [want.get(k), roles.get(k)] for k in want.keys() | roles.keys() if want.get(k) != roles.get(k)}
            print(key, "role differences", diff)
            assert not diff, "STOP bits mismatch"
        assert all(v == expected for v in roles.values())
        totals = Counter()
        for v in report["vectors"]:
            if v["signature"] == key:
                totals[v["role"]] += int(np.prod(v["shape"]))
                assert v["dtype"] == "FLOAT32", v
        print(key, "FP32 vector elements", totals)
        assert totals == {"norm": 97*2048, "qk_norm": 22*128, "conv.taps": 13*7*2048}
    print("physical FC uses", Counter((tuple(w["shape"]), w["dtype"]) for w in report["weights"]))


if __name__ == "__main__":
    label, mode, path = sys.argv[1:]
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        report = inspect_graph(data, label, mode == "graph")
    Path(f"records/{label}-{mode}.json").write_text(json.dumps(report, indent=2))
    verify(report, label, mode)

"""Small token steps. All models stay in memory."""
from contextlib import redirect_stderr
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from faster_tflite import cli, kvstep, stream
from faster_tflite.model import signatures
from faster_tflite.runtime import Case
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from faster_tflite.kvstep import layout, rewrite
from faster_tflite.model import (
    OP as B, TYPE, append_buffer, append_tensor, flatbuffer, name, operation, schema as S,
)


def pack(m):
    return bytes(flatbuffer.convert_object_to_bytearray(m))


def toy(mode="update", h=2, n=5, d=3, groups=1, layers=1, named=True, producer=None, ak=False, av=False):
    g = S.SubGraphT(inputs=[], outputs=[], tensors=[], operators=[])
    m = S.ModelT(version=3, buffers=[S.BufferT()], operatorCodes=[], subgraphs=[g])

    def tensor(label, dims, dtype=TYPE.FLOAT32):
        t = append_tensor(g, label, dtype, dims)
        g.inputs.append(t)
        return t

    def const(x, dtype=TYPE.INT32):
        a = np.asarray(x, "i" if dtype == TYPE.INT32 else "f")
        return append_tensor(g, "const", dtype, a.shape, append_buffer(m, a))

    def op(code, ins, dims, opt=None, label=None):
        t = append_tensor(g, label or str(len(g.tensors)), TYPE.FLOAT32, dims)
        g.operators.append(operation(m, code, ins, [t], opt))
        return t

    def view(t, dims, label=None):
        return op(B.RESHAPE, [t, const(dims)], dims, S.ReshapeOptionsT(), label)

    full, row = (1, h, n, d), (1, h, 1, d)
    width = n + int(mode == "append")
    scores = (h, groups, width)
    mask = tensor("mask", scores)
    pos = tensor("where", (4,), TYPE.INT32)
    caches = {s: tensor(s, full if layers == 1 else (layers, *full)) for s in ("key", "value")}
    cur = np.eye(n, dtype="f")[min(1, n-1)].reshape(1, 1, n, 1)
    a, b = const(cur, TYPE.FLOAT32), const(1-cur, TYPE.FLOAT32)
    updates = {s: [] for s in caches}
    for j in range(layers):
        q = tensor(f"q{j}", (h, groups, d))
        for s, base in caches.items():
            old = base
            if layers > 1:
                size = (1, *full)
                old = view(op(B.SLICE, [base, const([j, 0, 0, 0, 0]), const(size)],
                              size, S.SliceOptionsT()), full)
            r = tensor(f"{s}{j}", row)
            if s == "value" and producer:
                arg = tensor("runtime", (4,), TYPE.INT32)
                if producer == B.FILL:
                    ins = [arg, const(2., TYPE.FLOAT32)]
                elif producer == B.SLICE:
                    ins = [r, const([0]*4), arg]
                else:
                    ins = [const([[[[2.]]]], TYPE.FLOAT32), arg]
                r = view(op(producer, ins, row, label="suspect"), row)
            if mode == "append":
                x = op(B.CONCATENATION, [old, r], (1, h, width, d), S.ConcatenationOptionsT(axis=2))
            elif mode == "blend":
                l = op(B.MUL, [old, b], full, S.MulOptionsT())
                u = op(B.MUL, [r, a], full, S.MulOptionsT())
                x = op(B.ADD, [l, u], full, S.AddOptionsT())
            else:
                x = op(B.DYNAMIC_UPDATE_SLICE, [old, r, pos], full, S.DynamicUpdateSliceOptionsT(), s+"Next")
            updates[s].append(x)
        k, v = (values[-1] for values in updates.values())
        def rhs(t, flip):
            if flip:
                t = op(B.TRANSPOSE, [t, const([0, 1, 3, 2])], (1, h, d, width), S.TransposeOptionsT())
            return view(t, (h, d, width) if flip else (h, width, d))

        x = op(B.BATCH_MATMUL, [q, rhs(k, not ak)], scores, S.BatchMatMulOptionsT(adjY=ak))
        x = op(B.MUL, [x, const(.5, TYPE.FLOAT32)], scores, S.MulOptionsT())
        x = op(B.ADD, [x, mask], scores, S.AddOptionsT())
        w = op(B.SOFTMAX, [x], scores, S.SoftmaxOptionsT(beta=1.))
        g.outputs.append(op(B.BATCH_MATMUL, [w, rhs(v, av)],
                            (h, groups, d), S.BatchMatMulOptionsT(adjY=av), f"y{j}"))
    if mode == "update":
        for s, values in updates.items():
            t = values[0]
            if layers > 1:
                x = op(B.CONCATENATION, values, (layers, h, n, d), S.ConcatenationOptionsT(axis=0))
                t = view(x, (layers, *full), s+"Next")
            g.outputs.append(t)
    if named:
        def maps(indices):
            return [S.TensorMapT(name=g.tensors[i].name, tensorIndex=i) for i in indices]
        m.signatureDefs = [S.SignatureDefT(signatureKey=b"step", inputs=maps(g.inputs), outputs=maps(g.outputs))]
    return m


def runner(data, reference=False):
    opts = dict(experimental_op_resolver_type=OpResolverType.BUILTIN_REF) if reference else {}
    it = Interpreter(model_content=data, num_threads=1, **opts)
    if it.get_signature_list():
        return it.get_signature_runner("step")
    it.allocate_tensors()

    def invoke(**kwargs):
        for info in it.get_input_details():
            it.set_tensor(info["index"], kwargs[info["name"]])
        it.invoke()
        return {x["name"]: it.get_tensor(x["index"]) for x in it.get_output_details()}

    return invoke


def inputs(m, p=1):
    g = m.subgraphs[0]
    rng = np.random.default_rng(42)
    x = {name(g.tensors[t].name): rng.normal(size=g.tensors[t].shape).astype("f") for t in g.inputs}
    x["where"] = np.array([0, 0, p, 0], "i")
    return x


def test_math():
    for mode in ("append", "blend", "update"):
        for vt in (False, True):
            m = toy(mode, n=3, groups=2, named=False)
            x = inputs(m)
            before = runner(pack(m))(**x)
            changed, lines = rewrite(m, rows=True, vt=vt)
            assert changed == [0], lines
            if vt:
                x["value_T"] = x.pop("value").swapaxes(-1, -2).copy()
            data = pack(m)
            assert layout(data)["signatures"]["default"][0]["V"]["position_axis"] == 2+vt
            y = runner(data)(**x)
            for k, v in before.items():
                target = k if k in y else k+"_row"
                np.testing.assert_allclose(y[target], v if target == k else v[:, :, 1:2],
                                           rtol=2e-5, atol=2e-6)


def test_numbers():
    for p in (1, 99, -3):
        m = toy(h=1, n=2, d=1)
        x = inputs(m, p)
        for t in x.values():
            if t.dtype == np.float32:
                t.fill(0)
        x["q0"].fill(2)
        x["value"].fill(1)
        x["value0"].fill(1)
        old = runner(pack(m))
        assert rewrite(m, rows=True)[0]
        new = runner(pack(m))
        for stale in (2e38, np.nan):
            x["key"].flat[int(p > 0)] = stale
            np.testing.assert_array_equal(old(**x)["y0"], 1.)
            np.testing.assert_array_equal(new(**x)["y0"], 1.)
    m = toy("blend", h=1, n=3, d=1)
    x = inputs(m)
    x["q0"].fill(0)
    x["mask"].fill(0)
    x["value"].flat[:] = [3e8, 0, 3]
    x["value0"].fill(-3e8)
    before = runner(pack(m), True)(**x)["y0"]
    changed, lines = rewrite(m)
    assert changed and "another order" in lines[0]
    after = runner(pack(m), True)(**x)["y0"]
    # What is left of 3e8 - 3e8 depends on the order of the sums, and on the CPU.
    assert max(abs(before.item()), abs(after.item())) < 32


def refuse(m, reason="", **kw):
    before = pack(m)
    changed, lines = rewrite(m, **kw)
    assert not changed and reason in str(lines), lines
    assert before == pack(m)


def test_shapes():
    for label in ("TILE", "RESHAPE", "BROADCAST_TO", "SLICE", "FILL"):
        m = toy(n=2, d=1, producer=getattr(B, label))
        refuse(m, label+" tensor", rows=True)
    m = toy(producer=B.TILE)
    g = m.subgraphs[0]
    t = next(i for i, a in enumerate(g.tensors) if a.name == b"runtime")
    g.inputs.remove(t)
    m.signatureDefs[0].inputs = [a for a in m.signatureDefs[0].inputs if a.tensorIndex != t]
    g.tensors[t].buffer = append_buffer(m, np.array([1, 1, 1, 3], "i"))
    refuse(m, "inferred", rows=True)
    g.tensors[t].buffer = append_buffer(m, np.array([1, 2, 1, 3], "i"))
    assert rewrite(m, rows=True)[0]


def test_refuse():
    refuse(toy(), "--rows")
    m = toy("append")
    g = m.subgraphs[0]
    t = g.operators[0].outputs[0]
    y = append_tensor(g, "post_update", TYPE.FLOAT32, g.tensors[t].shape)
    g.operators[2].inputs[0] = y
    g.operators.insert(2, operation(m, B.NEG, [t], [y]))
    refuse(m, "unsupported producer")
    refuse(toy(), "--no-dus", no_dus=True, rows=True)
    for dtype in (TYPE.FLOAT16, TYPE.INT8):
        m = toy("append")
        m.subgraphs[0].tensors[2].type = dtype
        refuse(m, "float32")
    m = toy("append")
    m.subgraphs[0].tensors[2].shapeSignature = [1, 2, -1, 3]
    refuse(m, "dynamic")
    m = toy("append")
    m.subgraphs[0].tensors[2].quantization = S.QuantizationParametersT(scale=[.25])
    refuse(m, "float32")
    m = toy("append")
    g = m.subgraphs[0]
    g.tensors[3].shape[2] += 1
    refuse(m)
    m = toy("append", layers=2)
    g = m.subgraphs[0]
    slices = [o for o in g.operators if len(o.inputs) == 3 and o.inputs[0] == 2]
    slices[1].inputs[1] = slices[0].inputs[1]
    refuse(m, "overlap")
    m = toy("append")
    g = m.subgraphs[0]
    t = g.operators[0].outputs[0]
    g.outputs.append(t)
    refuse(m, "extra cache output")
    g.outputs.pop()
    y = append_tensor(g, "extra", TYPE.FLOAT32, g.tensors[t].shape)
    g.operators.append(operation(m, B.ADD, [t, t], [y], S.AddOptionsT()))
    refuse(m, "consumer")
    m = toy("append", h=1, n=1, d=2)
    m.subgraphs[0].operators[0].inputs[1] = 3
    refuse(m, "another role", vt=True)
    m = toy("append")
    m.signatureDefs[0].inputs[0].name = b"value_T"
    refuse(m, "ambiguous", vt=True)


def test_sequence():
    for split in (True, False):
        for vt in (False, True):
            m = toy(n=20, d=20, layers=2)
            old = runner(pack(m))
            x = inputs(m)
            history = {s: np.zeros_like(x.pop(s)) for s in ("key", "value")}
            changed, lines = rewrite(m, split=split, vt=vt, rows=True)
            assert changed, lines
            data = pack(m)
            new = runner(data)
            layers = layout(data)["signatures"]["step"]
            specs = [layer[k] for layer in layers for k in ("K", "V")]
            cache = {a["input"]: np.zeros(a["shape"], "f") for a in specs}
            assert [s["row_output"] for s in specs] == ["keyNext_row", "valueNext_row"]*2
            assert len(cache) == (4 if split else 2)
            assert layers[-1]["V"]["input"] == "value"+("_L1" if split else "")+("_T" if vt else "")
            rng = np.random.default_rng(13)
            for p in range(20):
                for v in x.values():
                    if v.dtype == np.float32:
                        v[...] = rng.normal(size=v.shape)
                x["mask"][..., p+1:] = -10000
                x[layers[0]["position_input"]][2] = p
                a = old(**x, **history)
                b = new(**x, **cache)
                for j in range(2):
                    np.testing.assert_allclose(a[f"y{j}"], b[f"y{j}"], atol=3e-6, rtol=2e-5)
                for k in history:
                    history[k] = a[k+"Next"]
                for spec in specs:
                    source = b[spec["row_output"]].reshape(-1)
                    i, h = spec["row_offset"], spec["heads"]
                    row = source[i:i+np.prod(spec["row_shape"])].reshape(h, -1)
                    dst = np.moveaxis(cache[spec["input"]], spec["position_axis"], -2)
                    start = spec["head_offset"]
                    dst.reshape(-1, *dst.shape[-2:])[start:start+h, p] = row


def test_adjy():
    for mode in ("append", "update", "blend"):
        for ak, av in ((True, False), (False, True), (True, True)):
            m = toy(mode, ak=ak, av=av, groups=2)
            x = inputs(m)
            expected = runner(pack(m))(**x)["y0"]
            changed, lines = rewrite(m, rows=True)
            assert changed, lines
            np.testing.assert_allclose(runner(pack(m))(**x)["y0"], expected, atol=3e-6, rtol=2e-5)
    m = toy("blend", n=3, ak=True)
    for op in m.subgraphs[0].operators:
        if isinstance(op.builtinOptions, S.BatchMatMulOptionsT):
            op.builtinOptions.adjY = True
    refuse(m, "BATCH_MATMUL adjY")


def test_private_collision():
    m = toy()
    m.subgraphs[0].tensors[0].name = b"value_T"
    assert rewrite(m, rows=True, vt=True)[0] == [0]
    assert layout(pack(m))["signatures"]["step"][0]["V"]["input"] == "value_T"


def test_capture_gate():
    m = toy(h=1, n=3, d=1)
    x = inputs(m)
    x["q0"].fill(0)
    x["mask"].fill(0)
    x["value"].flat[:] = [3e8, 0, 3]
    x["value0"].fill(-3e8)
    src = SimpleNamespace(model=m, data=pack(m), signatures=signatures(m), archive=lambda: None)
    a = cli.parser().parse_args(["kvstep", "old", "new", "--rows"])
    a.inputs = ["loss.npz"]
    with (patch.object(kvstep, "Model", return_value=src),
          patch.object(stream, "load_cases", return_value=[Case(Path("loss.npz"), x)]),
          patch.object(stream, "Interpreter", wraps=Interpreter) as made,
          patch.object(kvstep, "staging", side_effect=AssertionError("entered staging")) as stage):
        errors = io.StringIO()
        with redirect_stderr(errors):
            assert a.function(a) == 1
        assert "Cache comparison failed for y0" in errors.getvalue()
        stage.assert_not_called()
    # The fast ARM kernels would refuse a right file with 8-bit weights.
    plain = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    assert [call.kwargs["experimental_op_resolver_type"] for call in made.call_args_list] == [plain, plain]


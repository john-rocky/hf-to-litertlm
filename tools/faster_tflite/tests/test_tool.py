import os
import struct
import zipfile

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S
from ai_edge_litert.tools import flatbuffer_utils

from faster_tflite import Buckets, pad_and_run
from faster_tflite.cli import main
from faster_tflite.model import Model, append_buffer, append_tensor, operation, write_verified
from faster_tflite.runtime import CpuRunner, _gpu_operator_report, output_metrics


class Builder:
    def __init__(self):
        self.graph = S.SubGraphT(name=b"main", tensors=[], inputs=[], outputs=[], operators=[])
        self.model = S.ModelT(version=3, buffers=[S.BufferT()], operatorCodes=[], subgraphs=[self.graph])

    def tensor(self, label, dims, dtype=S.TensorType.FLOAT32, data=None):
        buffer = append_buffer(self.model, data) if data is not None else 0
        return append_tensor(self.graph, label, dtype, dims, buffer)

    def op(self, builtin, inputs, out, options=None):
        self.graph.operators.append(operation(self.model, builtin, inputs, [out], options))

    def save(self, path, *, named=True, external=False):
        if named:
            def mappings(indices):
                return [S.TensorMapT(name=self.graph.tensors[i].name, tensorIndex=i) for i in indices]
            self.model.signatureDefs = [S.SignatureDefT(signatureKey=b"main", subgraphIndex=0,
                                                       inputs=mappings(self.graph.inputs),
                                                       outputs=mappings(self.graph.outputs))]
        if external:
            write_verified(path, self.model)
        else:
            path.write_bytes(flatbuffer_utils.convert_object_to_bytearray(self.model))
        return path


def fc(path, length=5, *, named=True, external=False, scale=1, with_length=False):
    fixture = Builder()
    x = fixture.tensor("x", (length, 4))
    weights = np.array([[1, 0, 0, 0], [0, -2, 0, 0], [0, 0, 3, 0]], dtype=np.float32) * scale
    w = fixture.tensor("weights", weights.shape, data=weights)
    y = fixture.tensor("y", (length, 3))
    fixture.graph.inputs = [x]
    fixture.graph.outputs = [y]
    if with_length:
        size = fixture.tensor("length", (1,), S.TensorType.INT32)
        fixture.graph.inputs.append(size)
        fixture.graph.outputs.append(size)
    fixture.op(S.BuiltinOperator.FULLY_CONNECTED, [x, w, -1], y,
               S.FullyConnectedOptionsT(keepNumDims=True))
    return fixture.save(path, named=named, external=external)


def batch_matmul(path, dynamic=False):
    fixture = Builder()
    a = fixture.tensor("a", (2, 3, 4))
    b = fixture.tensor("b", (2, 4, 5))
    y = fixture.tensor("y", (2, 3, 5))
    fixture.graph.inputs, fixture.graph.outputs = [a, b], [y]
    if dynamic:
        fixture.graph.tensors[a].shapeSignature = [-1, 3, 4]
    fixture.op(S.BuiltinOperator.BATCH_MATMUL, [a, b], y, S.BatchMatMulOptionsT())
    return fixture.save(path)


def normalization(path, *, rms=False, unusual=False, shared=False, square_kind="square", use_div=False,
                  dims=(1, 4), reduction=-1, eps=0.001):
    fixture = Builder()
    reduced = tuple(1 if i == reduction % len(dims) else dim for i, dim in enumerate(dims))
    x = fixture.tensor("x", dims)
    axis = fixture.tensor("axis", (1,), S.TensorType.INT32, np.array([reduction], dtype="<i4"))
    keep = S.ReducerOptionsT(keepDims=True)
    b = S.BuiltinOperator
    if not rms:
        mean = fixture.tensor("mean", reduced)
        value = fixture.tensor("centered", dims)
        fixture.op(b.MEAN, [x, axis], mean, keep)
        fixture.op(b.SUB, [x, mean], value, S.SubOptionsT())
    else:
        value = x
    square = fixture.tensor("square", dims)
    if square_kind == "square":
        fixture.op(b.SQUARE, [value], square)
    elif square_kind == "multiply":
        fixture.op(b.MUL, [value, value], square, S.MulOptionsT())
    elif square_kind == "difference":
        fixture.op(b.SQUARED_DIFFERENCE, [x, mean], square)
    else:
        exponent = fixture.tensor("exponent", (), data=np.array(2, dtype="<f4"))
        fixture.op(b.POW, [value, exponent], square)
    fixture.graph.inputs = [x]
    if unusual:
        fixture.graph.outputs = [square]
        return fixture.save(path)

    variance = fixture.tensor("variance", reduced)
    epsilon = fixture.tensor("epsilon", (), data=np.array(eps, dtype="<f4"))
    adjusted = fixture.tensor("adjusted", reduced)
    inverse = fixture.tensor("inverse", reduced)
    y = fixture.tensor("y", dims)
    fixture.graph.outputs = [y, square] if shared else [y]
    fixture.op(b.MEAN, [square, axis], variance, keep)
    fixture.op(b.ADD, [epsilon, variance], adjusted, S.AddOptionsT())
    if use_div:
        fixture.op(b.SQRT, [adjusted], inverse)
        fixture.op(b.DIV, [value, inverse], y, S.DivOptionsT())
    else:
        fixture.op(b.RSQRT, [adjusted], inverse)
        fixture.op(b.MUL, [inverse, value], y, S.MulOptionsT())
    return fixture.save(path)


@pytest.fixture
def norm_case(tmp_path):
    path = tmp_path / "norm.npz"
    np.savez(path, x=np.array([[-900, -450, 450, 900]], dtype=np.float32))
    return path


def cli(*args):
    return main([str(arg) for arg in args])


@pytest.mark.parametrize(("rms", "square_kind", "use_div"),
                         [(False, "square", False), (True, "multiply", False),
                          (False, "difference", True), (True, "power", True)])
def test_norm_rewrites_overflow(tmp_path, norm_case, capsys, rms, square_kind, use_div):
    src = normalization(tmp_path / "before.tflite", rms=rms, square_kind=square_kind, use_div=use_div)
    dst = tmp_path / "after.tflite"
    assert cli("look", src, "--inputs", norm_case) == 0
    assert "max abs 810000" in capsys.readouterr().out
    assert cli("norm", src, dst, "--inputs", norm_case) == 0
    printed = capsys.readouterr().out
    assert ("RMSNorm" if rms else "LayerNorm") in printed and "using full pattern" in printed
    assert cli("check", src, dst, "--inputs", norm_case, "--min-db", "120") == 0
    assert "PASS" in capsys.readouterr().out
    assert cli("look", dst, "--inputs", norm_case) == 0
    assert "within float16 range" in capsys.readouterr().out


def exported_normalization(path, *, use_div=False, reduction="mean", maximum=False,
                           third_reader=False, exposed=None, reshape=False, square_kind="difference",
                           eps=1e-5, steps=1):
    fixture, b = Builder(), S.BuiltinOperator
    dims = (1, 3, 4)
    x = fixture.tensor("x", dims)
    axes = fixture.tensor("axes", (2,), S.TensorType.INT32, np.array([0, 2], dtype="<i4"))
    epsilon = fixture.tensor("epsilon", (), data=np.array(eps, dtype="<f4"))
    zero = fixture.tensor("zero", (), data=np.array(0, dtype="<f4"))

    def node(kind, inputs, label, dimensions, options=None):
        result = fixture.tensor(label, dimensions)
        fixture.op(kind, inputs, result, options)
        return result

    def reshaped(value, label, dimensions):
        sizes = fixture.tensor(label + "/shape", (len(dimensions),), S.TensorType.INT32,
                               np.array(dimensions, dtype="<i4"))
        return node(b.RESHAPE, [value, sizes], label, dimensions, S.ReshapeOptionsT(newShape=list(dimensions)))

    m = node(b.MEAN, [x, axes], "mean", (3,), S.ReducerOptionsT())
    view = reshaped(m, "mean_view", (1, 3, 1))
    if square_kind == "difference":
        q = node(b.SQUARED_DIFFERENCE, [x, view], "square", dims)
    else:
        centered = node(b.SUB, [x, view], "centered", dims, S.SubOptionsT())
        if square_kind == "power":
            exponent = fixture.tensor("exponent", (), data=np.array(2, dtype="<f4"))
            q = node(b.POW, [centered, exponent], "square", dims)
        elif square_kind == "multiply":
            q = node(b.MUL, [centered, centered], "square", dims, S.MulOptionsT())
        else:
            q = node(b.SQUARE, [centered], "square", dims)
    if steps == 2:  # as in an exported GroupNorm: first along the last axis, then along the other one
        last = fixture.tensor("last", (1,), S.TensorType.INT32, np.array([2], dtype="<i4"))
        first = fixture.tensor("first", (1,), S.TensorType.INT32, np.array([0], dtype="<i4"))
        half = node(b.MEAN, [q, last], "half_way", (1, 3), S.ReducerOptionsT())
        reduced = node(b.MEAN, [half, first], "variance", (3,), S.ReducerOptionsT())
    else:
        reduced = node(b.MEAN if reduction == "mean" else b.SUM, [q, axes],
                       "variance" if reduction == "mean" else "total", (3,), S.ReducerOptionsT())
    var_dims = (1, 3, 1) if reshape else (3,)
    v = reshaped(reduced, "variance_view", var_dims) if reshape else reduced
    if reduction == "sum":
        factor = fixture.tensor("variance_factor", (), data=np.array(0.5, dtype="<f4"))
        v = node(b.MUL, [factor, v], "variance", var_dims, S.MulOptionsT())
    a = (node(b.MAXIMUM, [epsilon, v], "adjusted", var_dims) if maximum else
         node(b.ADD, [v, epsilon], "adjusted", var_dims, S.AddOptionsT()))
    root_input = reshaped(a, "root_input", (3,)) if reshape else a
    r = node(b.SQRT if use_div else b.RSQRT, [root_input], "root", (3,))
    kind, options = (b.DIV, S.DivOptionsT()) if use_div else (b.MUL, S.MulOptionsT())
    rm = node(kind, [m, r], "scaled_mean", (3,), options)
    n = node(b.SUB, [zero, rm], "negative_mean", (3,), S.SubOptionsT())
    r_view = reshaped(r, "root_view", (1, 3, 1))
    p = node(kind, [x, r_view], "scaled_input", dims, options)
    y = node(b.ADD, [p, reshaped(n, "mean_term", (1, 3, 1))], "y", dims, S.AddOptionsT())
    fixture.graph.inputs, fixture.graph.outputs = [x], [y]
    if third_reader:
        fixture.graph.outputs.append(node(b.NEG, [r], "negative_root", (3,)))
    if exposed == "reader":
        fixture.graph.outputs.append(node(b.NEG, [q], "negative_square", dims))
    elif exposed is not None:
        fixture.graph.outputs.append({"square": q, "reduction": reduced, "epsilon": a, "root": r}[exposed])
    return fixture.save(path)


@pytest.fixture
def exported_case(tmp_path):
    path = tmp_path / "exported.npz"
    np.savez(path, x=np.array([[[-387, -87, 113, 413], [-151, -51, 49, 149], [-23, -3, 17, 37]]],
                             dtype=np.float32))
    return path


@pytest.mark.parametrize("options", [
    {}, {"use_div": True}, {"reduction": "sum", "reshape": True},
    {"maximum": True, "reshape": True}, {"third_reader": True},
    {"square_kind": "square"}, {"square_kind": "multiply"}, {"square_kind": "power"},
    {"steps": 2, "reshape": True},
])
def test_norm_square_to_root(tmp_path, exported_case, capsys, options):
    src = exported_normalization(tmp_path / "exported.tflite", **options)
    dst = tmp_path / "scaled.tflite"
    assert cli("look", src, "--inputs", exported_case) == 0
    printed = capsys.readouterr().out
    assert "Square-to-root graph 0 square max square 160000" in printed
    assert "Run norm with these cases" in printed
    assert cli("norm", src, dst, "--inputs", exported_case) == 0
    printed = capsys.readouterr().out
    assert "using square-to-root" in printed and "max square 160000 to 2500" in printed
    assert cli("check", src, dst, "--inputs", exported_case, "--min-db", "120") == 0
    printed = capsys.readouterr().out
    assert "Square-to-root graph 0 square max square 2500" in printed and "PASS" in printed
    assert not options.get("third_reader") or "negative_root" in printed


@pytest.mark.parametrize("exposed", ["square", "reader", "reduction", "epsilon", "root"])
def test_norm_refuses_exposed_square_path(tmp_path, exported_case, capsys, exposed):
    src = exported_normalization(tmp_path / "exported.tflite", exposed=exposed, reshape=True)
    dst = tmp_path / "scaled.tflite"
    assert cli("norm", src, dst, "--inputs", exported_case) == 2
    error = capsys.readouterr().err
    assert "no recognized normalization pattern" in error
    assert "MEAN -> RESHAPE -> ADD -> RESHAPE -> RSQRT" in error
    assert not dst.exists()


def test_norm_square_to_root_checks_sum_and_epsilon(tmp_path, exported_case, capsys):
    src = exported_normalization(tmp_path / "sum.tflite", reduction="sum")
    dst = tmp_path / "scaled.tflite"
    assert cli("norm", src, dst, "--inputs", exported_case, "--margin", 0) == 0
    assert "scale=2^-2" in capsys.readouterr().out
    tiny = exported_normalization(tmp_path / "tiny.tflite", eps=1e-45)
    refused = tmp_path / "refused.tflite"
    assert cli("norm", tiny, refused, "--inputs", exported_case) == 2
    assert "epsilon cannot be scaled exactly" in capsys.readouterr().err
    assert not refused.exists()


def test_norm_square_to_root_conflicting_bounds(tmp_path, exported_case, capsys):
    src = exported_normalization(tmp_path / "exported.tflite", maximum=True)
    dst = tmp_path / "scaled.tflite"
    flat = tmp_path / "flat.npz"
    np.savez(flat, x=np.zeros((1, 3, 4), np.float32))
    inputs = ("--inputs", exported_case, flat)
    assert cli("norm", src, dst, *inputs) == 2
    assert "cannot keep 2 bits of square room and a root input above 1.6e-05" in capsys.readouterr().err
    assert not dst.exists()
    assert cli("norm", src, dst, *inputs, "--prefer-overflow") == 0
    assert "Warning: kept the overflow margin" in capsys.readouterr().out
    assert cli("check", src, dst, *inputs, "--min-db", "120") == 0


def test_look_invokes_once_per_case_without_copying_outputs(tmp_path, exported_case, monkeypatch):
    src = exported_normalization(tmp_path / "exported.tflite")
    flat = tmp_path / "flat.npz"
    np.savez(flat, x=np.zeros((1, 3, 4), np.float32))
    invoke = CpuRunner.invoke
    calls = []

    def count(runner, values):
        calls.append(runner.signature.key)
        invoke(runner, values)

    def unexpected_copy(*args):
        pytest.fail("look copied a tensor")

    monkeypatch.setattr(CpuRunner, "invoke", count)
    monkeypatch.setattr(CpuRunner, "tensor", unexpected_copy)
    assert cli("look", src, "--inputs", exported_case, flat) == 0
    assert calls == ["main", "main"]


@pytest.mark.parametrize("reason", ["pattern", "shared", "safe", "nonfinite", "missing", "huge"])
def test_norm_refuses_unverified_rewrite(tmp_path, norm_case, capsys, reason):
    src = normalization(tmp_path / "before.tflite", unusual=reason == "pattern", shared=reason == "shared")
    dst = tmp_path / "after.tflite"
    if reason in ("safe", "nonfinite", "huge", "missing"):
        values = {"safe": [[-1, 0, 1, 2]], "nonfinite": [[-100, float("inf"), 100, 0]],
                  "huge": [[-90000, -50000, 80000, 60000]], "missing": [[1, 2, 3, 4]]}[reason]
        np.savez(norm_case, **{"absent" if reason == "missing" else "x": np.array(values, np.float32)})
    assert cli("norm", src, dst, "--inputs", norm_case) == 2
    error = capsys.readouterr().err
    assert {"pattern": "no recognized", "shared": "no recognized", "safe": "representative",
            "nonfinite": "finite CPU", "missing": "matching case", "huge": "already exceeds"}[reason] in error
    assert reason != "pattern" or "no root downstream" in error
    assert not dst.exists()


def test_norm_margin_and_holdout(tmp_path, capsys):
    source = normalization(tmp_path / "source.tflite", eps=1)
    cases = tmp_path / "calibration"
    cases.mkdir()
    np.savez(cases / "a-large.npz", x=np.array([[-240, 0, 0, 240]], np.float32))
    np.savez(cases / "z-small.npz", x=np.array([[-80, 0, 0, 80]], np.float32))
    (cases / "notes.txt").write_text("Only NPZ cases are loaded.")
    holdout = tmp_path / "holdout.npz"
    np.savez(holdout, x=np.array([[-600, 0, 0, 600]], np.float32))
    assert cli("look", source, "--inputs", cases) == 0
    result = capsys.readouterr().out
    assert "max square 57600, 0.09 bits of room" in result and "a-large.npz" in result
    for options, factor, square, room in (([], -2, 22500, "0.77"), (["--margin", 0], -1, 90000, "-0.23")):
        target = tmp_path / f"scaled{factor}.tflite"
        assert cli("norm", source, target, "--inputs", cases, *options) == 0
        result = capsys.readouterr().out
        assert f"scale=2^{factor}" in result and "a-large.npz" in result
        assert cli("check", source, target, "--inputs", holdout) == 0
        result = capsys.readouterr().out
        assert f"max square {square}, {room} bits of room" in result
        assert "less than 1 bit" in result and "holdout.npz" in result


@pytest.mark.parametrize("use_div", [False, True])
def test_norm_scales_up_first_axis(tmp_path, capsys, use_div):
    src = normalization(tmp_path / "source.tflite", dims=(4, 2), reduction=0, eps=1e-5, use_div=use_div)
    dst = tmp_path / "after.tflite"
    case = tmp_path / "case.npz"
    np.savez(case, x=np.array([[3, -1], [3, 0], [3, 1], [3, 2]], np.float32))
    root = "SQRT" if use_div else "RSQRT"
    assert cli("look", src, "--inputs", case) == 0
    assert f"{root} inverse minimum input 1e-05 (below 1.6e-05)" in capsys.readouterr().out
    assert cli("norm", src, dst, "--inputs", case) == 0
    result = capsys.readouterr().out
    assert "scale=2^1" in result and "Minimum root input 1e-05 to 4e-05" in result
    assert cli("look", dst, "--inputs", case) == 0
    assert f"{root} inverse minimum input 4e-05." in capsys.readouterr().out
    assert cli("check", src, dst, "--inputs", case, "--min-db", "120") == 0


def test_look_reports_root_inputs_outside_norms(tmp_path, capsys):
    fixture = Builder()
    b = S.BuiltinOperator
    x = fixture.tensor("x", (2,))
    reciprocal = fixture.tensor("reciprocal", (2,))
    divisor = fixture.tensor("divisor", (2,))
    divided = fixture.tensor("divided", (2,))
    plain = fixture.tensor("plain", (2,))
    fixture.graph.inputs, fixture.graph.outputs = [x], [reciprocal, divided, plain]
    fixture.op(b.RSQRT, [x], reciprocal)
    fixture.op(b.SQRT, [x], divisor)
    fixture.op(b.DIV, [x, divisor], divided, S.DivOptionsT())
    fixture.op(b.SQRT, [x], plain)
    src = fixture.save(tmp_path / "roots.tflite")
    case = tmp_path / "case.npz"
    np.savez(case, x=np.array([1.25e-5, 0.1], np.float32))
    assert cli("look", src, "--inputs", case) == 0
    result = capsys.readouterr().out
    assert "RSQRT reciprocal minimum input 1.25e-05 (below 1.6e-05)" in result
    assert "SQRT divisor minimum input 1.25e-05 (below 1.6e-05)" in result
    assert "SQRT plain minimum input" not in result


def test_norm_rejects_conflicting_bounds_by_default(tmp_path, capsys):
    src = normalization(tmp_path / "source.tflite", eps=1e-5)
    dst = tmp_path / "after.tflite"
    np.savez(tmp_path / "zero.npz", x=np.zeros((1, 4), np.float32))
    np.savez(tmp_path / "large.npz", x=np.array([[-240, 0, 0, 240]], np.float32))
    assert cli("norm", src, dst, "--inputs", tmp_path) == 2
    assert "cannot keep 2 bits of square room and a root input above 1.6e-05" in capsys.readouterr().err
    assert not dst.exists()
    assert cli("norm", src, dst, "--inputs", tmp_path, "--prefer-overflow") == 0
    assert "Warning: kept the overflow margin" in capsys.readouterr().out


@pytest.mark.parametrize(("lhs", "rhs", "adj_x", "adj_y", "count"), [
    ((2, 3), (3, 4), False, False, 1),
    ((2, 3), (4, 3), False, True, 1),
    ((2, 3), (1, 1, 3, 4), False, False, 1),
    ((2, 2, 3), (2, 3, 4), False, False, 2),
    ((2, 1, 3, 2), (1, 3, 4, 3), True, True, 3),
])
def test_fc_constant_matmul(tmp_path, capsys, lhs, rhs, adj_x, adj_y, count):
    fixture = Builder()
    batch = np.broadcast_shapes(lhs[:-2], rhs[:-2])
    x = fixture.tensor("x", lhs)
    w = fixture.tensor("w", rhs, data=np.arange(np.prod(rhs), dtype=np.float32).reshape(rhs) / 7)
    y = fixture.tensor("y", (*batch, lhs[-1 if adj_x else -2], rhs[-2 if adj_y else -1]))
    fixture.graph.inputs, fixture.graph.outputs = [x], [y]
    fixture.op(S.BuiltinOperator.BATCH_MATMUL, [x, w], y, S.BatchMatMulOptionsT(adjX=adj_x, adjY=adj_y))
    src = fixture.save(tmp_path / "matmul.tflite", external=True)
    dst = tmp_path / "dense.tflite"
    case = tmp_path / "case.npz"
    np.savez(case, x=np.arange(np.prod(lhs), dtype=np.float32).reshape(lhs) / 3)
    assert cli("look", src) == 0
    assert "Graph 0 node 0 BATCH_MATMUL y has a constant RHS" in capsys.readouterr().out
    assert cli("fc", src, dst) == 0
    assert f"{count} FULLY_CONNECTED" in capsys.readouterr().out
    assert cli("look", dst) == 0
    result = capsys.readouterr().out
    assert f"FULLY_CONNECTED ×{count}" in result and "BATCH_MATMUL" not in result
    assert cli("check", src, dst, "--inputs", case, "--min-db", "120") == 0


@pytest.mark.parametrize("keep,square", [(True, False), (False, False), (True, True)])
def test_mean_of_a_whole_map(tmp_path, capsys, keep, square):
    fixture, b = Builder(), S.BuiltinOperator
    x = fixture.tensor("x", (1, 64, 1001, 2))
    axes = fixture.tensor("axes", (2,), S.TensorType.INT32, np.array([1, -2], dtype="<i4"))
    dims = (1, 1, 1, 2) if keep else (1, 2)
    total, y = fixture.tensor("total", dims), fixture.tensor("y", dims)
    scale = fixture.tensor("scale", (), data=np.array(1 / (64 * 1001) * (2 if square else 1), dtype="<f4"))
    fixture.op(b.SUM, [x, axes], total, S.ReducerOptionsT(keepDims=keep))
    fixture.op(b.MUL, [total, scale], y, S.MulOptionsT())
    fixture.graph.inputs, fixture.graph.outputs = [x], [y]
    source, target, case = fixture.save(tmp_path / "sum.tflite"), tmp_path / "mean.tflite", tmp_path / "case.npz"
    np.savez(case, x=np.random.default_rng(3).normal(20, 5, (1, 64, 1001, 2)).astype(np.float32))
    if square:   # twice the mean is not a mean
        assert main(["mean", str(source), str(target)]) == 2 and not target.exists()
        return
    assert main(["look", str(source), "--inputs", str(case)]) == 0
    printed = capsys.readouterr().out
    assert "takes 1 mean(s) as SUM" in printed and "from SUM has max abs" in printed
    assert "Run mean to replace this scaled sum" in printed
    assert main(["mean", str(source), str(target)]) == 0
    assert main(["check", str(source), str(target), "--inputs", str(case), "--min-db", "90"]) == 0
    assert main(["look", str(target), "--inputs", str(case)]) == 0
    assert "from SUM" not in capsys.readouterr().out


def test_fc_constant_matmul_in_while(tmp_path, capsys):
    fixture = Builder()
    b, t = S.BuiltinOperator, S.TensorType
    main_graph = fixture.graph
    x = fixture.tensor("x", (2, 3))
    zero = fixture.tensor("zero", (), t.INT32, np.array(0, "<i4"))
    y = fixture.tensor("y", (2, 3))
    done = fixture.tensor("done", (), t.INT32)
    main_graph.inputs, main_graph.outputs = [x], [y, done]
    main_graph.operators.append(operation(fixture.model, b.WHILE, [x, zero], [y, done],
                                          S.WhileOptionsT(condSubgraphIndex=1, bodySubgraphIndex=2)))
    for label in ("condition", "body"):
        fixture.graph = S.SubGraphT(name=label.encode(), tensors=[], inputs=[], outputs=[], operators=[])
        fixture.model.subgraphs.append(fixture.graph)
        x = fixture.tensor("x", (2, 3))
        step = fixture.tensor("step", (), t.INT32)
        fixture.graph.inputs = [x, step]
        if label == "condition":
            limit = fixture.tensor("limit", (), t.INT32, np.array(2, "<i4"))
            keep_going = fixture.tensor("keep_going", (), t.BOOL)
            fixture.op(b.LESS, [step, limit], keep_going, S.LessOptionsT())
            fixture.graph.outputs = [keep_going]
        else:
            w = fixture.tensor("w", (3, 3), data=np.arange(1, 10, dtype=np.float32).reshape(3, 3))
            y = fixture.tensor("body_y", (2, 3))
            one = fixture.tensor("one", (), t.INT32, np.array(1, "<i4"))
            next_step = fixture.tensor("next_step", (), t.INT32)
            fixture.op(b.BATCH_MATMUL, [x, w], y, S.BatchMatMulOptionsT())
            fixture.op(b.ADD, [step, one], next_step, S.AddOptionsT())
            fixture.graph.outputs = [y, next_step]
    fixture.graph = main_graph
    src = fixture.save(tmp_path / "loop.tflite")
    dst = tmp_path / "dense.tflite"
    case = tmp_path / "case.npz"
    np.savez(case, x=np.arange(6, dtype=np.float32).reshape(2, 3))
    assert cli("look", src) == 0
    assert "Graph 2 node 0 BATCH_MATMUL body_y has a constant RHS" in capsys.readouterr().out
    assert cli("fc", src, dst) == 0
    assert "1 FULLY_CONNECTED" in capsys.readouterr().out
    after = Model(dst).model
    body = after.subgraphs[2]
    assert after.operatorCodes[body.operators[0].opcodeIndex].builtinCode == b.FULLY_CONNECTED
    assert cli("check", src, dst, "--inputs", case) == 0
    assert capsys.readouterr().out.count("inf dB") == 2


def test_rank3_and_lift(tmp_path, capsys):
    src = batch_matmul(tmp_path / "rank3.tflite")
    dst = tmp_path / "rank4.tflite"
    case = tmp_path / "case.npz"
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    b = np.arange(40, dtype=np.float32).reshape(2, 4, 5)
    np.savez(case, a=a, b=b)
    assert cli("look", src) == 0
    assert "Rank-3 runtime BATCH_MATMUL" in capsys.readouterr().out
    assert cli("lift", src, dst) == 0
    assert cli("check", src, dst, "--inputs", case) == 0
    assert "inf dB" in capsys.readouterr().out
    assert cli("look", dst) == 0
    assert "RESHAPE ×3" in capsys.readouterr().out


def test_lift_refusals(tmp_path, capsys):
    for src, reason in ((batch_matmul(tmp_path/"dynamic.tflite", dynamic=True), "fixed floating-point"),
                        (fc(tmp_path/"no.tflite"), "runtime tensors")):
        dst = tmp_path / "out.tflite"
        assert cli("lift", src, dst) == 2
        assert reason in capsys.readouterr().err
        assert not dst.exists()


def test_look_reports_indexed_step_as_evidence_not_runtime_fact(tmp_path, capsys):
    fixture = Builder()
    b = S.BuiltinOperator
    x = fixture.tensor("frames", (5, 3))
    step = fixture.tensor("step", (), S.TensorType.INT32)
    weights = fixture.tensor("weights", (1, 3), data=np.ones((1, 3), dtype=np.float32))
    sequence = fixture.tensor("sequence", (5, 3))
    y = fixture.tensor("y", (3,))
    fixture.graph.inputs, fixture.graph.outputs = [x, step], [y]
    fixture.op(b.ADD, [x, weights], sequence, S.AddOptionsT())
    fixture.op(b.GATHER, [sequence, step], y, S.GatherOptionsT(axis=0))
    src = fixture.save(tmp_path / "step.tflite")
    assert cli("look", src) == 0
    output = capsys.readouterr().out
    assert "Possible whole-sequence work before an indexed step on ADD, GATHER." in output
    assert "Profile successive decoder steps" in output


def test_int8_leaves_the_verdict_on_noise_to_the_reader(tmp_path, capsys, monkeypatch):
    from faster_tflite import transforms
    from faster_tflite.accept import ComparisonFailed

    def verdict(broken):
        def verify(*args, **options):
            failed = ComparisonFailed("Keep the source")
            failed.broken = broken
            raise failed
        return verify

    src = fc(tmp_path / "src")
    monkeypatch.setattr(transforms, "verify", verdict(False))
    assert cli("int8", src, tmp_path / "int8") == 0
    assert "On random numbers, some answers differ" in capsys.readouterr().out
    assert cli("half", src, tmp_path / "half") == 2
    monkeypatch.setattr(transforms, "verify", verdict(True))
    assert cli("int8", src, tmp_path / "broken") == 2
    assert not (tmp_path / "broken").exists()


def test_unnamed_half_int8_check_and_time(tmp_path, capsys):
    import json
    src = fc(tmp_path / "src.tflite", named=False, external=True)
    case = tmp_path / "case.npz"
    np.savez(case, x=np.ones((5, 4), dtype=np.float32))
    half, int8 = [tmp_path / (label + ".tflite") for label in ("half", "int8")]
    assert cli("look", src) == 0
    assert "default (unnamed)" in capsys.readouterr().out
    assert cli("half", src, half) == 0
    assert cli("int8", src, int8, "--ops", "FULLY_CONNECTED") == 0
    assert cli("check", src, half, "--inputs", case) == 0
    assert cli("check", src, int8, "--inputs", case, "--min-db", "30") == 0
    for path, want in ((half, "FLOAT16"), (int8, "INT8")):
        assert cli("look", path) == 0
        assert f"{want} 1 buffers" in capsys.readouterr().out
    report = tmp_path / "report.json"
    assert cli("time", src, half, "--inputs", case, "--rounds", 3, "--output", report) == 0
    data = json.loads(report.read_text())
    assert data["rounds"] == 3
    assert len(data["rows"]) == 2
    for row in data["rows"]:
        assert len(row["samples_ms"]) == 3
        assert row["first_ms"] == row["samples_ms"][0]
        assert row["last_ms"] == row["samples_ms"][-1]
    assert cli("time", src, "--inputs", case, "--output", case) == 2
    assert "different from source" in capsys.readouterr().err


def test_join_shares_three_lengths_and_checks_signatures(tmp_path, capsys):
    lengths = [5, 10, 15]
    srcs = [fc(tmp_path / f"length{n}.tflite", n, named=n != 10, external=n != 5, with_length=True)
            for n in lengths]
    joined = tmp_path / "joined.tflite"
    assert cli("join", joined, *(f"{n}={p}" for n, p in zip(lengths, srcs))) == 0
    assert "96 weight bytes shared" in capsys.readouterr().out
    assert cli("look", joined) == 0
    assert "48 weight bytes are already shared" in capsys.readouterr().out
    assert cli("pick", joined, "--lengths", "5,10,15", "6") == 0
    assert capsys.readouterr().out == "10\n"
    buckets = Buckets(joined)
    arr = np.ones((6, 4), dtype=np.float32)
    result = pad_and_run(buckets, 6, {"x": arr}, input_name="x", length_name="length", axis=0)
    assert result["length"].item() == 6
    np.testing.assert_array_equal(result["y"][:6], np.tile([1, -2, 3], (6, 1)))
    np.testing.assert_array_equal(result["y"][6:], 0)
    with pytest.raises(ValueError, match="longer form"):
        pad_and_run(buckets, 5, {"x": arr}, input_name="x", length_name="length", axis=0)
    for n, path in zip(lengths, srcs):
        case = tmp_path / f"{n}.npz"
        np.savez(case, **{f"{n}/x": np.ones((n, 4), np.float32), f"{n}/length": np.array([3], np.int32)})
        assert cli("check", path, f"{joined}:{n}", "--inputs", case) == 0
        assert cli("time", f"{joined}:{n}", "--inputs", case, "--rounds", 1, "--output", tmp_path / f"{n}.json") == 0
    assert cli("pick", joined, "--lengths", "5,10,15", "16") == 2
    assert "longest form" in capsys.readouterr().err


def test_join_leaves_out_graphs_the_signature_does_not_use(tmp_path):
    a, b = fc(tmp_path / "a.tflite", 5), fc(tmp_path / "b.tflite", 3, scale=2)
    both, one = tmp_path / "both.tflite", tmp_path / "one.tflite"
    assert main(["join", str(both), f"5={a}", f"3={b}"]) == 0
    assert main(["join", str(one), f"3={both}:3"]) == 0
    model = Model(one)
    assert len(model.model.subgraphs) == 1 and one.stat().st_size < both.stat().st_size
    x = np.ones((3, 4), np.float32)
    np.testing.assert_array_equal(CpuRunner(model, model.signatures["3"]).call({"x": x})["y"],
                                  CpuRunner(Model(b), Model(b).signatures["main"]).call({"x": x})["y"])


def test_join_refusals_and_layout_difference(tmp_path, capsys):
    a = fc(tmp_path / "a.tflite", scale=1)
    b = fc(tmp_path / "b.tflite", scale=2)
    joined = tmp_path / "joined.tflite"
    assert cli("join", joined, f"a={a}", f"b={b}") == 0
    assert "No byte-identical weight buffers" in capsys.readouterr().out
    output = tmp_path / "bad.tflite"
    assert cli("join", output, f"a={joined}") == 2
    assert "Select the signature" in capsys.readouterr().err
    assert cli("join", output, f"a={joined}:missing") == 2
    assert "Choose a signature" in capsys.readouterr().err
    assert cli("join", output, f"a={a}", f"a={b}") == 2
    assert "unique NAME=FILE" in capsys.readouterr().err
    assert not output.exists()


def test_join_remaps_control_flow_and_preserves_associated_files(tmp_path, capsys):
    head = Builder()
    condition = head.tensor("condition", (), S.TensorType.BOOL)
    x = head.tensor("x", (1,))
    y = head.tensor("y", (1,))
    head.graph.inputs, head.graph.outputs = [condition, x], [y]
    head.op(S.BuiltinOperator.IF, [condition, x], y,
            S.IfOptionsT(thenSubgraphIndex=1, elseSubgraphIndex=2))
    for kind in (S.BuiltinOperator.ADD, S.BuiltinOperator.SUB):
        body = S.SubGraphT(name=b"branch", tensors=[], inputs=[0], outputs=[2], operators=[])
        append_tensor(body, "x", S.TensorType.FLOAT32, (1,))
        one = append_buffer(head.model, np.array([1], dtype="<f4"))
        append_tensor(body, "one", S.TensorType.FLOAT32, (1,), one)
        append_tensor(body, "y", S.TensorType.FLOAT32, (1,))
        options = S.AddOptionsT() if kind == S.BuiltinOperator.ADD else S.SubOptionsT()
        body.operators.append(operation(head.model, kind, [0, 1], [2], options))
        head.model.subgraphs.append(body)
    src = head.save(tmp_path / "conditional.tflite")
    with zipfile.ZipFile(src, "a") as archive:
        archive.writestr("labels.txt", "a\nb\n")
    joined = tmp_path / "joined.tflite"
    assert cli("join", joined, f"first={src}", f"second={src}") == 0
    with zipfile.ZipFile(joined) as archive:
        assert archive.read("labels.txt") == b"a\nb\n"
    options = Model(joined).model.subgraphs[3].operators[0].builtinOptions
    assert (options.thenSubgraphIndex, options.elseSubgraphIndex) == (4, 5)
    cases = []
    for choice in (True, False):
        path = tmp_path / f"{choice}.npz"
        np.savez(path, condition=np.array(choice), x=np.array([5], np.float32))
        cases.append(path)
    assert cli("check", src, joined, "--inputs", *cases) == 0
    assert capsys.readouterr().out.count("inf dB") == 4


def test_completed_timing_round_survives_later_failure(tmp_path, monkeypatch, capsys):
    import json
    from faster_tflite.runtime import CompiledRunner

    src = fc(tmp_path / "a.tflite")
    case = tmp_path / "case.npz"
    np.savez(case, x=np.ones((5, 4), np.float32))
    report = tmp_path / "timing.json"
    real_call = CompiledRunner.call
    calls = 0

    def fail_on_second(self, values):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted after one completed round")
        return real_call(self, values)

    monkeypatch.setattr(CompiledRunner, "call", fail_on_second)
    assert cli("time", src, "--inputs", case, "--output", report, "--rounds", 2) == 2
    assert json.loads(report.read_text())["rounds"] == 1
    assert "interrupted" in capsys.readouterr().err


def test_keep_source_and_failed_checks_leave_no_output(tmp_path, capsys, monkeypatch):
    src = fc(tmp_path / "a.tflite")
    original = src.read_bytes()
    target = tmp_path / "existing.tflite"
    target.write_bytes(b"untouched")
    alias = tmp_path / "alias.tflite"
    alias.hardlink_to(src)
    dst = tmp_path / "converted.tflite"
    assert cli("half", src, src) == 2
    assert cli("half", src, alias) == 2
    assert cli("half", src, target) == 2
    assert target.read_bytes() == b"untouched"
    assert src.read_bytes() == original
    assert cli("int8", src, dst, "--ops", "UNKNOWN") == 2
    assert cli("int8", src, dst, "--ops", "CONV_2D") == 2
    huge = fc(tmp_path / "large-weight.tflite", scale=40000)
    assert cli("half", huge, dst) == 2
    assert "exceeds finite float16 range" in capsys.readouterr().err
    assert not dst.exists()

    from faster_tflite import transforms
    original_write = transforms.write_verified
    def corrupt(path, model, archive):
        original_write(path, model, archive)
        raise ValueError("simulated failed validation")
    monkeypatch.setattr(transforms, "write_verified", corrupt)
    assert cli("half", src, dst) == 2
    assert "failed validation" in capsys.readouterr().err
    assert not dst.exists()
    assert not list(tmp_path.glob(".converted*"))


def test_check_threshold_and_invalid_inputs(tmp_path, capsys):
    a = fc(tmp_path / "a.tflite")
    b = fc(tmp_path / "b.tflite", scale=2)
    case = tmp_path / "case.npz"
    np.savez(case, x=np.ones((5, 4), np.float32))
    assert cli("check", a, b, "--inputs", case) == 1
    output = capsys.readouterr().out
    assert "0.00 dB" in output and "missed the 60 dB threshold" in output
    assert cli("check", a, a, "--inputs", case, "--backend", "cpu16") == 0
    assert "met the 30 dB threshold" in capsys.readouterr().out
    np.savez(case, x=np.ones((5, 4), np.int32))
    assert cli("check", a, b, "--inputs", case) == 2
    assert "dtype FLOAT32" in capsys.readouterr().err
    case.write_text("invalid")
    assert cli("look", a, "--inputs", case) == 2
    assert "readable NPZ" in capsys.readouterr().err


def test_a_near_index_is_another_answer():
    assert output_metrics(np.array([1001], np.int32), np.array([1000], np.int32))[0] == -float("inf")
    assert output_metrics(np.array([1001], np.int32), np.array([1001], np.int32))[0] == float("inf")
    assert output_metrics(np.array([101], np.int8), np.array([100], np.int8))[0] > 40
    assert output_metrics(np.array([1001], np.float32), np.array([1000], np.float32))[0] > 60


def test_only_gpu_delegate_report_supplies_operator_names():
    log = """INFO: Not a delegate rejection
Following operations are not supported by GPU delegate:
BATCH_MATMUL: unsupported rank
MY_CUSTOM_OP: unsupported op
4 operations will run on the GPU, and the remaining 2 operations will run on the CPU.
ERROR: unrelated compilation log
"""
    assert _gpu_operator_report(log) == ["BATCH_MATMUL", "MY_CUSTOM_OP"]
    assert _gpu_operator_report("BATCH_MATMUL: unsupported rank") == []


def test_large_external_offset_and_bad_bounds(tmp_path, capsys):
    fixture = Builder()
    x = fixture.tensor("x", (1,), data=np.array([7], dtype="<f4"))
    fixture.graph.outputs = [x]
    fixture.model.buffers[1] = S.BufferT(offset=(1 << 31) + 32, size=4)
    src = tmp_path / "large.tflite"
    with src.open("wb") as stream:
        stream.write(flatbuffer_utils.convert_object_to_bytearray(fixture.model))
        stream.seek((1 << 31) + 32)
        stream.write(struct.pack("<f", 7))
    dest = tmp_path / "joined.tflite"
    assert cli("join", dest, f"large={src}") == 0
    assert np.frombuffer(Model(dest).model.buffers[1].data, "<f4").item() == 7
    invalid = tmp_path / "invalid.tflite"
    invalid.write_bytes(b"invalid")
    assert cli("look", invalid) == 2
    assert "TFLite FlatBuffer" in capsys.readouterr().err


@pytest.mark.skipif(not os.environ.get("FASTER_TFLITE_LARGE_TEST"),
                    reason="enable to copy and verify a payload over 2 GiB")
def test_write_and_read_more_than_2gib(tmp_path):
    fixture = Builder()
    n = 1 << 31
    x = fixture.tensor("x", (32768, 65536), S.TensorType.UINT8)
    fixture.model.buffers.append(S.BufferT(offset=4096, size=n))
    fixture.graph.tensors[x].buffer = 1
    y = fixture.tensor("y", (1,), data=np.array([7], dtype="<f4"))
    fixture.graph.outputs = [x, y]
    fixture.model.buffers[2] = S.BufferT(offset=4096 + n, size=4)
    src = tmp_path / "large.tflite"
    with src.open("wb") as stream:
        stream.write(flatbuffer_utils.convert_object_to_bytearray(fixture.model))
        stream.seek(4096 + n)
        stream.write(struct.pack("<f", 7))
    dst = tmp_path / "joined.tflite"
    assert cli("join", dst, f"large={src}") == 0
    assert dst.stat().st_size > n
    unpacked = Model(dst).model
    assert len(unpacked.buffers[1].data) == n
    assert np.frombuffer(unpacked.buffers[2].data, "<f4").item() == 7
    del unpacked
    marked = tmp_path / "marked.tflite"
    assert cli("cpu16", dst, marked) == 0
    assert marked.stat().st_size > n
    result = Model(marked).model
    assert len(result.buffers[1].data) == n
    assert np.frombuffer(result.buffers[2].data, "<f4").item() == 7
    assert bytes(result.buffers[result.metadata[0].buffer].data) == b"fp16accfp16"


def test_optional_torch_export(tmp_path):
    litert_torch = pytest.importorskip("litert_torch")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)

    class BatchedProduct(torch.nn.Module):
        def forward(self, a, b):
            return torch.bmm(a, b)

    a, b = torch.ones(2, 3, 4), torch.ones(2, 4, 5)
    model = litert_torch.convert(BatchedProduct().eval(), (a, b))
    src = tmp_path / "torch.tflite"
    model.export(str(src))
    assert cli("look", src) == 0

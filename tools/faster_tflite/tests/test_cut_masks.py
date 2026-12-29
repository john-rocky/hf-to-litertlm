"""Mask outputs that do not depend on the signal tensor."""
from contextlib import nullcontext
import unittest
from faster_tflite.model import Error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from faster_tflite import cli, cut, stream
from faster_tflite.model import (
    OP, TYPE, Signature, append_buffer, append_tensor, operation, schema as S, signatures,
)
from faster_tflite.runtime import Case
from faster_tflite.transforms import _signature_entry


def model(n, width, integer=False, reverse=False, ramp=True):
    g = S.SubGraphT(name=b"test", tensors=[], operators=[], inputs=[0, 1], outputs=[2, 4])
    m = S.ModelT(version=3, buffers=[S.BufferT()], operatorCodes=[], subgraphs=[g])
    kind = TYPE.INT32 if integer else TYPE.FLOAT32
    append_tensor(g, "x", TYPE.FLOAT32, (1, n))
    append_tensor(g, "length", kind, (1,))
    append_tensor(g, "y", TYPE.FLOAT32, (1, n))
    data = np.arange(width, dtype="i" if integer else "f") + int(not ramp)
    append_tensor(g, "positions", kind, (1, width), append_buffer(m, data))
    append_tensor(g, "mask", TYPE.BOOL, (1, width))
    g.operators.append(operation(m, OP.RELU, [0], [2]))
    if reverse:
        g.operators.append(operation(m, OP.GREATER, [1, 3], [4]))
    else:
        g.operators.append(operation(m, OP.LESS, [3, 1], [4]))
    sig = Signature("main", 0, {"x":0, "length":1}, {"y":2, "mask":4})
    m.signatureDefs = [_signature_entry(sig, "main", 0)]
    return SimpleNamespace(model=m, signatures=signatures(m), data=stream.pack(m))


def test_tables():
    for integer in (True, False):
        for reverse in (True, False):
            for ramp in (True, False):
                src = model(8, 8, integer, reverse, ramp)
                with cut.mask_outputs(*(["mask"] if ramp else [])):
                    cut.add_forms(src, {"short":("main", {8:4})})
                src.data = stream.pack(src.model)
                for key, n in (("main", 8), ("short", 4)):
                    y = stream.reference(src, src.signatures[key])(
                        x=np.ones((1,n),"f"), length=np.array([3],"i" if integer else "f"))
                    expected = np.arange(n if ramp else 8) + int(not ramp) < 3
                    np.testing.assert_array_equal(y["mask"], expected[None])


def test_guard():
    def runner(src, sig, **kw):
        invoke = stream.reference(src, sig)
        return SimpleNamespace(call=lambda values: invoke(**values))

    case = Case(Path("test.npz"), dict(x=np.ones((1,4),"f"), length=np.array([3],"f")))
    for width, allow, status in ((8, False, 1), (8, True, 0), (4, False, 0)):
        args = cli.parser().parse_args(["check", "a", "b", "--zero-pad", "--inputs", "test.npz"]
                                       + ["--allow-longer-outputs"]*allow)
        with patch.object(cli, "Model", side_effect=[model(8,8), model(4,width)]), \
                patch.object(cli, "CpuRunner", side_effect=runner):
            assert cli.check.__wrapped__(args, cases=[case]) == status


def _independent(kind):
    src = model(8, 8, True)
    g = src.model.subgraphs[0]
    g.tensors[3].name = b"tokens" if kind == OP.EQUAL else b"other_positions"
    g.operators[-1] = operation(src.model, kind, [3, 1], [4])
    cut.add_forms(src, {"short": ("main", {8: 4})})
    src.data = stream.pack(src.model)

    def run(key, n):
        return stream.reference(src, src.signatures[key])(
            x=np.ones((1, n), "f"), length=np.array([6], "i"))["mask"]

    np.testing.assert_array_equal(run("main", 8), run("short", 4))


def test_token_lookup():
    _independent(OP.EQUAL)


def test_other_axis():
    _independent(OP.LESS)


def _prefix(n):
    base = model(8, 8)
    g = base.model.subgraphs[0]
    i = append_tensor(g, "table", TYPE.FLOAT32, [1, 8], append_buffer(base.model, np.arange(8, dtype="f")))
    g.operators[-1] = operation(base.model, OP.RELU, [i], [4])
    g.tensors[4].type = TYPE.FLOAT32
    base.data = stream.pack(base.model)
    sig = base.signatures["main"]
    a = dict(x=np.ones((1, 8), "f"), length=np.array([3], "f"))
    b = dict(a, x=a["x"][:, :4])
    full = stream.reference(base, sig)(**a)
    return cli.longer_outputs(base, sig, a, b, full, dict(full, y=full["y"][:, :n]))


def test_constant_width():
    assert not _prefix(4)


def test_wrong_prefix():
    assert _prefix(3) == {"y"}


def _marked_cut(unchecked):
    full, small = model(8, 8), model(4, 4)
    if not unchecked:
        small.model.subgraphs[0].operators[0] = operation(small.model, OP.NEG, [0], [2])
        small.data = stream.pack(small.model)

    def candidate(*args, undecided, **kw):
        if unchecked:
            undecided.append("other signature")
        return dict(signature="main", bytes=len(small.data), operands=0, tables=1,
                    inputs={}, outputs={}, notes=[])

    def runner(src, sig, **kw):
        invoke = stream.reference(src, sig)
        return SimpleNamespace(call=lambda values: invoke(**values))

    case = Case(Path("case"), dict(x=np.ones((1, 8), "f"), length=np.array([3], "f")))
    args = cli.parser().parse_args(["cut", "old", "new", "8=4", "--inputs", "case"])
    with (patch.object(cli, "ensure_destination"), patch.object(cli, "Model", side_effect=[full, small]),
          patch.object(cli.tempfile, "TemporaryDirectory", return_value=nullcontext(".")),
          patch.object(cli, "load_cases", return_value=[case]), patch.object(cli, "cut", candidate),
          patch.object(cut, "_model", side_effect=lambda x: x), patch.object(cut, "CpuRunner", runner),
          patch.object(cli, "publish") as publish):
        assert args.function(args) == 1
    # The requested name is only given to a form that passed.
    assert publish.call_args.args[1].name == f"new.{'unchecked' if unchecked else 'failed'}"


def framed_mask():
    """Pairs of samples make frames, and an exported mask counts the frames."""
    from test_fuse_attention import Tiny

    b = Tiny()
    x, length = b.input([1, 16, 8]), b.input([1])
    y = b.emit(OP.RESHAPE, [x, b.const([1, 8, 2, 8])], [1, 8, 2, 8], S.ReshapeOptionsT())
    mask = b.tensor("mask", [8], TYPE.BOOL)
    b.op(OP.LESS, [b.const(np.arange(8), TYPE.FLOAT32), length], mask)
    copied = b.emit(OP.CAST, [mask], [8], S.CastOptionsT(inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32))
    b.graph.outputs = [y, mask, copied]
    return b, x


def stale(b, dims, *sizes, **kw):
    sig = Signature("main", 0, {"x": b.graph.inputs[0]}, dict(enumerate(b.graph.outputs)))
    full = {k: np.ones(b.dims(i)) for k, i in sig.outputs.items()}
    return cli.longer_outputs(b, sig, {"x": np.ones(b.dims(b.graph.inputs[0]))}, {"x": np.ones(dims)},
                              full, {k: np.ones(n) for k, n in enumerate(sizes)}, **kw)


def test_mask_copies_follow_the_mask():
    b, _ = framed_mask()
    assert not stale(b, [1, 8, 8], [1, 4, 2, 8], [4], [4])
    assert stale(b, [1, 8, 8], [1, 4, 2, 8], [8], [4]) == {1}


def test_two_lengths_for_one_mask():
    b, x = framed_mask()
    with cut.mask_outputs("mask"), unittest.TestCase().assertRaisesRegex(Error, "ambiguous mask length"):
        cut.Cutter(b.model, 0).run({x: (1, 8, 2)})


def test_independent_output_beside_unknown_operator():
    from test_fuse_attention import Tiny

    b = Tiny()
    x, z = b.input([1, 8, 2]), b.input([1, 8])
    v, i = b.tensor("v", [1, 8, 1]), b.tensor("i", [1, 8, 1], TYPE.INT32)
    b.graph.operators.append(operation(b.model, OP.TOPK_V2, [x, b.const(1)], [v, i], S.TopKV2OptionsT()))
    b.graph.outputs = [v, b.emit(OP.RELU, [z], [1, 8])]
    assert not stale(b, [1, 4, 2], [1, 4, 1], [1, 8])
    assert stale(b, [1, 4, 2], [1, 8, 1], [1, 8]) == {0}


def test_failed_cut():
    _marked_cut(False)


def test_unchecked_cut():
    _marked_cut(True)

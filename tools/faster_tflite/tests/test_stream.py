"""Small decoder graphs. All models stay in memory."""
import json
import io
import unittest
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

import faster
from faster_tflite.runtime import Case
from faster_tflite import stream as st
from faster_tflite.model import (
    OP, TYPE, Error, Signature, append_buffer, append_tensor, operation, schema as S, signatures,
)


from faster_tflite.transforms import _signature_entry


class Graph:
    def __init__(self, dims=(1, 12, 1, 1), dtype=TYPE.FLOAT32):
        self.g = S.SubGraphT(name=b"test", tensors=[], operators=[], inputs=[0], outputs=[0])
        self.m = S.ModelT(version=3, buffers=[S.BufferT()], operatorCodes=[], subgraphs=[self.g])
        self.x = append_tensor(self.g, "x", dtype, dims)
        self.d = list(dims)

    def c(self, value, dtype=TYPE.INT32):
        a = np.asarray(value, st.NUMPY_TYPES[dtype])
        return append_tensor(self.g, "c", dtype, a.shape, append_buffer(self.m, a))

    def f(self, x):
        return self.c(x, TYPE.FLOAT32)

    def op(self, kind, ins, dims=None, opt=None, version=1, dtype=TYPE.FLOAT32):
        if dims is not None:
            self.d = list(dims)
        self.x = append_tensor(self.g, f"v{len(self.g.tensors)}", dtype, self.d)
        self.g.operators.append(operation(self.m, kind, ins, [self.x], opt, version))
        self.g.outputs = [self.x]
        return self

    def pad(self, left, right=0, value=None, cat=False):
        dims = list(self.d)
        dims[1] += left+right
        if cat:
            prefix = self.f(np.zeros(st.changed(self.d, 1, left)))
            return self.op(OP.CONCATENATION, [prefix, self.x], dims, S.ConcatenationOptionsT(axis=1))
        ins = [self.x, self.c([[0, 0], [left, right], [0, 0], [0, 0]])]
        if value is not None:
            return self.op(OP.PADV2, ins+[self.f(value)], dims)
        return self.op(OP.PAD, ins, dims)

    def conv(self, k=3, stride=1, dilation=1, depth=False, same=False):
        w = self.f(np.arange(k, dtype="f").reshape(1, k, 1, 1)+1)
        n = self.d[1] if same else self.d[1]-(k-1)*dilation
        dims = st.changed(self.d, 1, (n+stride-1)//stride)
        opt = dict(padding=S.Padding.SAME if same else S.Padding.VALID,
                   strideH=stride, strideW=1, dilationHFactor=dilation, dilationWFactor=1)
        options = S.DepthwiseConv2DOptionsT(depthMultiplier=1, **opt) if depth else S.Conv2DOptionsT(**opt)
        return self.op(OP.DEPTHWISE_CONV_2D if depth else OP.CONV_2D,
                       [self.x, w, self.f([.125])], dims, options, 2 if depth and dilation>1 else 1)

    def up(self, same=False, k=7, stride=2, activation=0):
        n = stride*self.d[1]+(0 if same else k-stride)
        dims = st.changed(self.d, 1, n)
        w = self.f(np.arange(1, k+1, dtype="f").reshape(1, k, 1, 1))
        return self.op(OP.TRANSPOSE_CONV, [self.c(dims), w, self.x, self.f([.25])], dims,
                       S.TransposeConvOptionsT(padding=S.Padding.SAME if same else S.Padding.VALID,
                                               strideH=stride, strideW=1,
                                               fusedActivationFunction=activation), 4 if activation else 3)

    def crop(self, size, start=0, strided=False):
        dims = st.changed(self.d, 1, size)
        ins = [self.x, self.c([0, start, 0, 0]), self.c(dims)]
        if strided:
            stop = self.c(st.changed(dims, 1, start+size))
            return self.op(OP.STRIDED_SLICE, [*ins[:2], stop, self.c([1]*4)], dims, S.StridedSliceOptionsT())
        return self.op(OP.SLICE, ins, dims)

    def resize(self, n=24):
        return self.op(OP.RESIZE_NEAREST_NEIGHBOR, [self.x, self.c([n, 1])],
                       [1, n, 1, 1], S.ResizeNearestNeighborOptionsT())

    def mul(self, table):
        return self.op(OP.MUL, [self.x, self.f(np.asarray(table).reshape(1, -1, 1, 1))], opt=S.MulOptionsT())

    def plan(self, chunk=4, **kw):
        src = SimpleNamespace(model=self.m, signatures=signatures(self.m), data=st.pack(self.m))
        return st.Plan(src, chunk, **kw)


def hifi(n):
    rng = np.random.default_rng(77)
    g = Graph((1, n, 1, 8))

    def weight(*dims):
        return g.f(rng.normal(0, .1, dims))

    def activate():
        g.op(OP.LEAKY_RELU, [g.x], opt=S.LeakyReluOptionsT(alpha=.1))

    activate()
    dims = [1, 2*n+4, 1, 4]
    g.op(OP.TRANSPOSE_CONV, [g.c(dims), weight(4, 6, 1, 8), g.x, weight(4)], dims,
         S.TransposeConvOptionsT(padding=S.Padding.VALID, strideH=2, strideW=1), 3)
    g.crop(2*n, 2)
    root = g.x
    branches = []
    for k in (3, 7, 11):
        g.x = root
        for d in (1, 3, 5):
            skip = g.x
            for dilation in (d, 1):
                activate()
                opt = S.Conv2DOptionsT(padding=S.Padding.SAME, strideH=1, strideW=1,
                                       dilationHFactor=dilation, dilationWFactor=1)
                g.op(OP.CONV_2D, [g.x, weight(4, k, 1, 4), weight(4)], opt=opt)
            g.op(OP.ADD, [skip, g.x], opt=S.AddOptionsT())
        branches.append(g.x)
    for x in branches[:-1]:
        g.op(OP.ADD, [g.x, x], opt=S.AddOptionsT())
    return g.op(OP.MUL, [g.x, g.f([1/3])], opt=S.MulOptionsT())


class Ends(unittest.TestCase):
    def compare(self, make, delay):
        p = make(12).plan(4, axis="x:1", lookahead=True)
        run = st.Stream(st.pack(p.build()))
        self.assertEqual(run.info["delay"], delay)
        full = st.reference(p.src, p.sig)
        for n in range(1, 9):
            ref = make(n).plan()
            x = np.random.default_rng(n).standard_normal(ref.original(0), dtype="f")
            y, = st.reference(ref.src, ref.sig)(x=x).values()
            padded = np.pad(x, [(0, 0), (0, 12-n), (0, 0), (0, 0)])
            fixed, = full(x=padded).values()
            for window, expected in [(False, y), (True, fixed[:, :y.shape[1]])]:
                parts = [run.push(x[:, i:i+1]) for i in range(n)]
                self.assertEqual(sum(v.shape[1] for v in parts),
                                 max(0, n//4*run.info["advance"]-delay))
                out = np.concatenate(parts+[run.flush(window=window)], 1)
                np.testing.assert_allclose(out, expected, rtol=2e-5, atol=2e-6)

    def test_block(self):
        self.compare(hifi, 62)
        p = hifi(47).plan(4, axis="x:1", lookahead=True)
        st.verify(p, st.pack(p.build()))

    def test_stack(self):
        def stack(n):
            g = Graph((1, n, 1, 1)).conv(same=True)
            g.op(OP.LOGISTIC, [g.x])
            g.pad(3, 3, value=.375).conv(dilation=3, depth=True)
            g.op(OP.MUL, [0, g.x], opt=S.MulOptionsT())
            g.conv(dilation=5, same=True)
            return g.op(OP.CONCATENATION, [0, g.x], [1, n, 1, 2], S.ConcatenationOptionsT(axis=3))
        self.compare(stack, 9)
        self.compare(lambda n: Graph((1, n, 1, 1)).conv(same=True).up(True), 4)
        self.compare(lambda n: Graph((1, n, 1, 1)).up().crop(2*n, 2).conv(same=True), 3)
        self.compare(lambda n: Graph((1, n, 1, 1)).pad(1, 1).conv(stride=2), 1)

    def test_inputs(self):
        g = Graph()
        y = append_tensor(g.g, "y", TYPE.FLOAT32, (1, 1, 12, 1))
        v = append_tensor(g.g, "v", TYPE.FLOAT32, (1,))
        g.g.inputs.extend([y, v])
        g.op(OP.TRANSPOSE, [y, g.c([0, 2, 1, 3])])
        g.conv(same=True)
        g.op(OP.ADD, [g.x, 0], opt=S.AddOptionsT())
        g.op(OP.MUL, [g.x, v], opt=S.MulOptionsT())
        axes = ["v:none", "x:1", "y:-2"]
        p = g.plan(lookahead=True, axis=axes, keep=True)
        data = st.pack(p.build())
        st.verify(p, data)
        run = st.Stream(data)
        x = np.arange(12, dtype="f").reshape(1, 12, 1, 1)
        values = dict(x=x, y=x.transpose(0, 2, 1, 3), v=np.array([.5], "f"))
        ref, = st.reference(p.src, p.sig)(**values).values()
        bits = [run.push(dict(x=x[:, i:i+3], y=values["y"][:, :, i:i+3], v=values["v"]))
                for i in range(0, 12, 3)]
        np.testing.assert_array_equal(np.concatenate(bits+[run.flush()], 1), ref)
        with self.assertRaisesRegex(Error, "rate"):
            g.plan(axis=["x:1", "y:1", "v:none"], lookahead=True).build()

    def test_terminal_pad(self):
        self.compare(lambda n: Graph((1, n, 1, 1)).pad(1, 2, -.25), 0)


class Tests(unittest.TestCase):
    def check(self, g, chunk=4, **kw):
        p = g.plan(chunk, **kw)
        data = st.pack(p.build())
        with redirect_stdout(io.StringIO()):
            st.verify(p, data)
        run = st.Stream(data, 1)
        call = st.reference(p.src, p.sig)
        x = np.arange(np.prod(p.original(0)), dtype="f").reshape(p.original(0))
        y, = call(x=x).values()
        for _ in range(2):
            pieces = [run.push(st.part(x, run.a, i, i+1)) for i in range(x.shape[run.a])]
            out = np.concatenate(pieces+[run.flush()], run.b)
            np.testing.assert_allclose(out, y, rtol=1e-5, atol=1e-6)
        return run

    def reject(self, g, message, **kw):
        with self.assertRaisesRegex(Error, message):
            g.plan(**kw).build()

    def test_same_alignment(self):
        self.reject(Graph((1, 8, 1, 1)).conv(same=True, stride=2),
                    "length-dependent", lookahead=True)
        self.check(Graph().conv(k=2, same=True, stride=2), lookahead=True)
        self.check(Graph().up(True, k=5).conv(same=True, stride=2), lookahead=True)

    def test_mask_rate(self):
        p = Graph((1, 8, 1, 1)).pad(0, 2, -1).conv().plan(4, lookahead=True)
        m = p.build()
        b = m.buffers[m.metadata[-1].buffer]
        info = json.loads(bytes(b.data))
        info["masks"][0]["rates"] = [[1, 2, 0], [2, 1, 0]]
        b.data = np.frombuffer(json.dumps(info).encode(), "u1")
        with self.assertRaisesRegex(Error, "timing metadata"):
            st.verify(p, st.pack(m))

    def test_padding(self):
        for cat in (True, False):
            self.check(Graph().pad(2, cat=cat).conv(), 5)
        run = self.check(Graph().pad(6, value=-.25).conv(4, 2, 2, True), 2)
        self.assertEqual(run.info["states"][0]["start"], -.25)

    def test_overlap(self):
        self.check(Graph().up(), 2)
        self.check(Graph().up().crop(24).pad(2).conv(), 2)
        self.check(Graph().crop(9, strided=True), 2)

    def test_chain(self):
        g = Graph().resize().mul([1, 0]*12).pad(3, 3).conv(4).crop(24)
        g.op(OP.RELU, [g.x])
        g.op(OP.TRANSPOSE, [g.x, g.c([0, 2, 1, 3])], [1, 1, 24, 1])
        g.op(OP.RESHAPE, [g.x, g.c([1, 24, 1])], [1, 24, 1])
        g.op(OP.FULLY_CONNECTED, [g.x, g.f([[1.], [-1.]]), g.f([.5, 1.])],
             [1, 24, 2], S.FullyConnectedOptionsT(keepNumDims=True), 5)
        g.op(OP.ADD, [g.x, g.f([1., -2.])], opt=S.AddOptionsT())
        self.check(g, axis="x:1")
        run = self.check(g, keep=True, signature="default")
        self.assertEqual(set(run.engine.get_signature_list()), {"stream", "default"})
        self.assertEqual(run.info["samples_per_frame"], 2)

    def test_tables(self):
        self.check(Graph().mul([2]*12).resize(), 5)
        for table in ([2], [2]*12, list(range(12))):
            self.check(Graph().mul(table), 5)
            g = Graph()
            self.check(g.op(OP.ADD, [0, g.f(np.reshape(table, (1, -1, 1, 1)))],
                            opt=S.AddOptionsT()), 5)
        run = self.check(Graph().mul([1, 0]*6), 5)
        with self.assertRaisesRegex(Error, "exceeds the window"):
            run.push(np.ones((1, 13, 1, 1), np.float32))
        self.check(Graph().resize().mul([0, 1]*12), 5)
        self.reject(Graph().resize(23), "RESIZE")
        self.reject(Graph().pad(2).conv(stride=3), "stride 3")

    def test_delay(self):
        self.check(Graph().conv(same=True), 5, lookahead=True)
        self.check(Graph().pad(2, 2, value=.5).conv(5), 1, lookahead=True)
        self.check(Graph().conv(), 5, lookahead=True)
        self.check(Graph().op(OP.RELU, [0]).conv(same=True), lookahead=True)

    def test_future(self):
        self.reject(Graph().conv(same=True), "CONV_2D.*1 input")
        self.reject(Graph().conv(), "CONV_2D.*2 input")
        self.reject(Graph().pad(1, 1).conv(), "CONV_2D.*1 input")
        self.reject(Graph().up(True), "TRANSPOSE_CONV.*1 input")
        g = Graph().crop(10, start=2)
        self.reject(g.op(OP.RELU, [g.x]), "SLICE.*start crop")
        g = Graph().pad(2)
        g.g.operators[0].opcodeIndex = st.operation(g.m, OP.MIRROR_PAD, [], []).opcodeIndex
        self.reject(g, "MIRROR_PAD")

    def test_reductions(self):
        g = Graph()
        self.check(g.op(OP.MEAN, [0, g.c([3])], [1, 12, 1], S.ReducerOptionsT()))
        g = Graph()
        self.reject(g.op(OP.MEAN, [0, g.c([1])], [1, 1, 1], S.ReducerOptionsT()), "MEAN.*time")
        for kind in (OP.SOFTMAX, OP.L2_NORMALIZATION):
            self.reject(Graph((1, 12)).op(kind, [0]), "over time")

    def test_unsafe(self):
        self.reject(Graph().op(OP.BATCH_MATMUL, [0, 0]), "BATCH_MATMUL.*attention")
        self.reject(Graph().op(OP.UNIDIRECTIONAL_SEQUENCE_LSTM, [0]), "LSTM.*recurrent")
        self.reject(Graph().op(OP.QUANTIZE, [0], dtype=TYPE.INT8), "QUANTIZE.*quantised")
        self.reject(Graph(dtype=TYPE.INT8), "INPUT.*quantised")
        g = Graph().pad(2)
        g.g.tensors[g.x].shapeSignature = [1, -1, 1, 1]
        self.reject(g, "PAD.*dynamic")
        self.reject(Graph().op(OP.RELU, [0]), "Specify", axis="bad:1")
        g = Graph()
        w = g.c(np.ones((1, 3, 1, 1)), TYPE.INT8)
        g.g.tensors[w].quantization = S.QuantizationParametersT(scale=[1/128], zeroPoint=[0])
        g.pad(2).op(OP.CONV_2D, [g.x, w, g.f([.125])], [1, 12, 1, 1],
                    S.Conv2DOptionsT(padding=S.Padding.VALID, strideH=1, strideW=1), 5)
        self.reject(g, "CONV_2D.*whole window")
        g = Graph().crop(4, -4, strided=True)
        g.g.operators[-1].builtinOptions.endMask = 15
        self.reject(g, "from the end of the window")
        g = Graph().conv(5)
        g.op(OP.RESHAPE, [g.x, g.c([1, 4, 2])], [1, 4, 2])
        self.reject(g, "fractional time grouping", lookahead=True)
        self.reject(Graph().op(OP.RELU, [0]), "signature", signature="bad")

    def test_cli(self):
        src = Graph().pad(2).conv().plan().src
        src.archive = lambda: None
        output = Mock()
        output.read_bytes.side_effect = lambda: output.write_bytes.call_args.args[0]
        case = Case(Path("capture.npz"), {"default/x": np.ones((1, 12, 1, 1), "f")})
        with patch.object(st, "Model", return_value=src), patch.object(st, "ensure_destination"), \
                patch.object(st, "staging", return_value=nullcontext(output)), \
                patch.object(st, "load_cases", return_value=[case]):
            args = ["stream", "old", "new", "--chunk", "4", "--axis", "x:1"]
            self.assertEqual(faster.main(args+["--dry-run"]), 0)
            output.write_bytes.assert_not_called()
            self.assertEqual(faster.main(args+["--inputs", "capture.npz"]), 0)
            self.assertEqual(st.layout(output.read_bytes())["chunk"], 4)

            src = Graph().conv(same=True).plan().src
            with patch.object(st, "Model", return_value=src):
                self.assertEqual(faster.main(args+["--lookahead", "--dry-run"]), 0)

    def test_more_layouts(self):
        g = Graph((1, 12, 2))
        g.op(OP.FULLY_CONNECTED, [0, g.f([[1., 2.]]), g.f([1.])],
             [12, 1], S.FullyConnectedOptionsT())
        self.check(g)
        g = Graph((1, 12, 1, 2))
        g.op(OP.PAD, [0, g.c([[0, 0], [0, 0], [0, 1], [0, 0]])], [1, 12, 2, 2])
        g.op(OP.RESHAPE, [g.x, g.c([1, 24, 1, 2])], [1, 24, 1, 2])
        self.check(g)
        self.reject(Graph((1, 12, 12)).op(OP.RELU, [0]), "ambiguous")
        g = Graph().pad(2, cat=True)
        g.m.buffers[1] = S.BufferT(data=np.ones(2, "f").view(np.uint8))
        self.reject(g, "nonzero prefix")

    def test_partial_overlap_bias_and_fused_activation(self):
        for k in (1, 3, 4, 5, 7):
            for activation in (0, S.ActivationFunctionType.RELU6):
                g = Graph((1, 5, 1, 1))
                g.op(OP.ADD, [0, g.f([2.])], opt=S.AddOptionsT())
                self.check(g.up(k=k, activation=activation), 2)
        for k in (1, 2, 3, 4, 7):
            self.check(Graph((1, 5, 1, 1)).up(same=True, k=k), 2, lookahead=True)
        self.check(Graph((1, 5, 1, 1)).conv(k=1, stride=2).up(k=3), 2)

    def test_grouped_dilated_fused_convolution(self):
        g = Graph((1, 5, 1, 4)).pad(4, value=-.25)
        o = S.Conv2DOptionsT(padding=S.Padding.VALID, strideH=2, strideW=1,
                             dilationHFactor=2, dilationWFactor=1,
                             fusedActivationFunction=S.ActivationFunctionType.RELU6)
        weights = (np.arange(24, dtype=np.float32)-12).reshape(4, 3, 1, 2)/4
        g.op(OP.CONV_2D, [g.x, g.f(weights), g.f([.5, 1., -1., 2.])],
             [1, 3, 1, 4], o, 6)
        self.check(g, 2)

    def test_fanout_and_unequal_tails(self):
        g = Graph((1, 5, 1, 1))
        a = g.up(k=3).x
        g.x, g.d = 0, [1, 5, 1, 1]
        b = g.resize(10).pad(0, 1).x
        self.check(g.op(OP.ADD, [a, b], opt=S.AddOptionsT()), 2)
        g = Graph((1, 5, 1, 1))
        a = g.pad(3).conv(stride=2).x
        g.x, g.d = 0, [1, 5, 1, 1]
        b = g.pad(2).conv(stride=2, depth=True).x
        self.check(g.op(OP.ADD, [a, b], opt=S.AddOptionsT()), 2)
        g = Graph().pad(2)
        x, dims = g.x, g.d[:]
        a = g.conv().x
        g.x, g.d = x, dims
        b = g.conv(depth=True).x
        self.check(g.op(OP.ADD, [a, b], opt=S.AddOptionsT()), 5)

    def test_crops_padding_and_empty_flush(self):
        for strided in (False, True):
            self.check(Graph((1, 5, 1, 1)).crop(3, start=1, strided=strided), 2)
            self.check(Graph((1, 5, 1, 1)).up(k=5).crop(4, start=3, strided=strided), 2)
        g = Graph((1, 5, 1, 1))
        g.op(OP.PADV2, [0, g.c([[0, 0], [2, 2], [1, 0], [0, 0]]), g.f(-.5)],
             [1, 9, 2, 1])
        run = self.check(g.conv(), 2, axis="x:1")
        self.assertEqual(run.info["drain"], 2)
        self.assertEqual(run.flush().size, 0)
        self.assertEqual(run.flush().size, 0)

    def test_output_is_also_consumed(self):
        g = Graph((1, 5, 1, 1)).op(OP.RELU, [0])
        y = g.x
        g.op(OP.REVERSE_V2, [y, g.c([1])])
        g.g.outputs = [y]
        self.check(g, 2, keep=True)

    def test_signatures_and_rebuild(self):
        for ahead in (False, True):
            self.rebuild(ahead)

    def rebuild(self, ahead):
        g = Graph().conv(k=3 if ahead else 1, same=ahead)
        g.m.subgraphs.append(deepcopy(g.g))
        g.m.signatureDefs = [
            _signature_entry(Signature(key, index, {"x": 0}, {"result": g.x}), key, 0)
            for key, index in (("stream", 0), ("second", 1), ("stream_2", 0))
        ]
        payload = np.frombuffer(b"opaque", np.uint8)
        g.m.metadata = [S.MetadataT(name=b"extra", buffer=append_buffer(g.m, payload))]
        self.reject(g, "Select a decoder")
        p = g.plan(signature="second", keep=True, lookahead=ahead)
        data = st.pack(p.build())
        run = st.Stream(data)
        self.assertEqual(set(run.engine.get_signature_list()), {"stream", "second", "stream_2", "stream_3"})
        self.assertEqual(run.info["signature"], "stream_3")
        x = np.arange(12, dtype=np.float32).reshape(1, 12, 1, 1)
        expected = run.engine.get_signature_runner("second")(x=x)["result"]
        np.testing.assert_array_equal(np.concatenate([run.push(x), run.flush()], 1), expected)
        m = st.flatbuffer.convert_bytearray_to_object(data)
        self.assertEqual(bytes(m.buffers[m.metadata[0].buffer].data), b"opaque")
        src = SimpleNamespace(model=m, signatures=signatures(m), data=data)
        with self.assertRaisesRegex(Error, "original decoder"):
            st.Plan(src, 2, signature="stream_3")
        rebuilt = st.Plan(src, 2, signature="stream", keep=True, lookahead=ahead).build()
        self.assertEqual(len(rebuilt.subgraphs), 3)
        self.assertEqual(st.layout(st.pack(rebuilt))["signature"], "stream_3")
        stripped = st.pack(st.Plan(src, 2, signature="second", lookahead=ahead).build())
        run = st.Stream(stripped)
        self.assertEqual(set(run.engine.get_signature_list()), {"stream"})
        m = st.flatbuffer.convert_bytearray_to_object(stripped)
        with self.assertRaisesRegex(Error, "original decoder"):
            st.Plan(SimpleNamespace(model=m, signatures=signatures(m)), 2)

    def test_silent_random_pass_is_not_enough(self):
        g = Graph((1, 5, 1, 1))
        g.op(OP.ADD, [0, g.f([-4.])], opt=S.AddOptionsT())
        g.op(OP.RELU, [g.x])
        p = g.plan(2)
        m = p.build()
        bias = m.subgraphs[0].tensors[1].buffer
        m.buffers[bias] = S.BufferT(data=np.array([-3.], np.float32).view(np.uint8))
        log = io.StringIO()
        with redirect_stdout(log), self.assertRaisesRegex(Error, "limit"):
            st.verify(p, st.pack(m))
        self.assertIn("random inf dB bitwise True", log.getvalue())
        self.assertIn("stress 12.04 dB bitwise False", log.getvalue())

    def test_late_history_and_short_window(self):
        for length in (2, 5):
            g = Graph((1, length, 1, 1)).pad(2).conv()
            conv = g.g.operators[-1]
            g.m.buffers[g.g.tensors[conv.inputs[1]].buffer].data = np.array([1., 0., 0.], np.float32).view(np.uint8)
            g.m.buffers[g.g.tensors[conv.inputs[2]].buffer].data = np.zeros(1, np.float32).view(np.uint8)
            p = g.plan(1)
            m = p.build()
            graph = m.subgraphs[0]
            update = next(op for op in graph.operators if op.outputs[0] == graph.outputs[1])
            graph.tensors[update.inputs[1]].buffer = append_buffer(m, np.zeros(4, np.int32))
            log = io.StringIO()
            with redirect_stdout(log), self.assertRaisesRegex(Error, "invalid update"):
                st.verify(p, st.pack(m))
            self.assertIn(f"random {'inf' if length == 2 else '0.00'} dB bitwise {length == 2}",
                          log.getvalue())

    def test_gate(self):
        g = Graph().pad(2).conv()
        p = g.plan()
        m = p.build()
        m.buffers[m.subgraphs[0].tensors[3].buffer] = S.BufferT(data=np.zeros(12, np.uint8))
        with self.assertRaisesRegex(st.ComparisonFailed, "limit"):
            st.verify(p, st.pack(m))

    def test_each_call_is_scored(self):
        # With a delay, the last sample comes alone from flush. Damage only that one.
        p = Graph().conv(same=True).plan(4, lookahead=True)
        self.assertEqual(p.build() and p.delay, 1)
        data, flush = st.pack(p.m), st.Stream.flush

        def damaged(run, window=False):
            y = flush(run, window)
            y[:, -1:] *= 1.001
            return y

        output = io.StringIO()
        with patch.object(st.Stream, "flush", damaged), redirect_stdout(output), \
                self.assertRaises(st.ComparisonFailed):
            st.verify(p, data)
        self.assertRegex(output.getvalue(), r"random .* worst piece 60\.00 dB")


class Delayed(unittest.TestCase):
    check = Tests.check

    def test_crossings(self):
        for size in (1, 2, 4):
            def start():
                return Graph((1, 5, 1, 1)).conv(same=True)

            g = start()
            g.op(OP.ADD, [g.x, g.f([2.])], opt=S.AddOptionsT())
            self.check(g.up(k=5), size, lookahead=True)
            self.check(start().mul(range(5)).pad(2, 2, -.5).conv(), size, lookahead=True)
            for strided in (False, True):
                self.check(start().up(k=5).crop(4, 3, strided), size, lookahead=True)
            g = start()
            y = g.x
            g.op(OP.REVERSE_V2, [y, g.c([1])])
            g.g.outputs = [y]
            self.check(g, size, lookahead=True, keep=True)
            g = start()
            a = g.up(k=3).x
            g.x, g.d = 0, [1, 5, 1, 1]
            b = g.resize(10).pad(0, 1).x
            self.check(g.op(OP.ADD, [a, b], opt=S.AddOptionsT()), size, lookahead=True)
            if size > 1:
                self.check(start().conv(k=1, stride=2).up(k=3), size, lookahead=True)

    def test_delayed_silence(self):
        g = Graph().conv(same=True)
        g.op(OP.ADD, [g.x, g.f([-16.])], opt=S.AddOptionsT())
        t = g.g.operators[-1].inputs[1]
        g.op(OP.RELU, [g.x])
        p = g.plan(2, lookahead=True)
        m = p.build()
        m.subgraphs[0].tensors[t].buffer = append_buffer(m, np.array([-12.], "f"))
        with self.assertRaisesRegex(Error, "limit"):
            st.verify(p, st.pack(m))

    def test_delayed_history(self):
        for length in (2, 5):
            g = Graph((1, length, 1, 1)).pad(2).conv().conv(same=True)
            p = g.plan(1, lookahead=True)
            m = p.build()
            graph = m.subgraphs[0]
            update = next(op for op in graph.operators if op.outputs[0] == graph.outputs[1])
            graph.tensors[update.inputs[1]].buffer = append_buffer(m, np.zeros(4, np.int32))
            with self.assertRaisesRegex(Error, "invalid update"):
                st.verify(p, st.pack(m))


if __name__ == "__main__":
    unittest.main()


class Count(unittest.TestCase):
    """The app also tells the old file how many frames are real."""

    def graph(self, kind="select", fill=0., extra=0):
        g = Graph()
        self.n = append_tensor(g.g, "n", TYPE.INT32, (1,))
        g.g.inputs.append(self.n)

        def mask(count, scale):
            x, dims, size = g.x, list(g.d), g.d[1]
            line = g.c(np.arange(size).reshape(size, 1, 1))
            if kind == "inverse":
                late = g.op(OP.LESS_EQUAL, [count, line], [size, 1, 1], S.LessEqualOptionsT(), dtype=TYPE.BOOL).x
                return g.op(OP.SELECT_V2, [late, g.f(fill), x], dims)
            real = g.op(OP.LESS, [line, count], [size, 1, 1], S.LessOptionsT(), dtype=TYPE.BOOL).x
            if kind == "product":
                factor = g.op(OP.CAST, [real], [size, 1, 1], S.CastOptionsT(), dtype=TYPE.FLOAT32).x
                return g.op(OP.MUL, [x, factor], dims, S.MulOptionsT())
            return g.op(OP.SELECT_V2, [real, x, g.f(fill)], dims)

        g.d = [1, 12, 1, 1]
        mask(self.n, 1).conv(same=True)
        mask(self.n, 1).up(same=True, k=4)
        x, dims = g.x, g.d
        twice = g.op(OP.MUL, [self.n, g.c([2])], [1], S.MulOptionsT(), dtype=TYPE.INT32).x
        if extra:
            twice = g.op(OP.ADD, [twice, g.c([extra])], [1], S.AddOptionsT(), dtype=TYPE.INT32).x
        g.x, g.d = x, dims
        mask(twice, 2).conv(k=5, same=True)
        x, dims = g.x, g.d
        twice = g.op(OP.RESHAPE, [twice, g.c([1, 1, 1])], [1, 1, 1], S.ReshapeOptionsT(newShape=[1, 1, 1]), dtype=TYPE.INT32).x
        g.x, g.d = x, dims
        return mask(twice, 2)

    def test_same_sound_for_every_number_of_frames(self):
        for kind in ("select", "inverse", "product"):
            p = self.graph(kind).plan(4, lookahead=True)
            data = st.pack(p.build())
            with redirect_stdout(io.StringIO()):
                self.assertGreater(st.verify(p, data)[0], 100)
            run, whole = st.Stream(data), st.reference(p.src, p.sig)
            self.assertEqual((run.info["count"], list(run.info["inputs"])), ("n", ["x"]))
            for n in range(1, 13):
                x = np.random.default_rng(n).standard_normal((1, 12, 1, 1), dtype="f")
                old, = whole(x=x, n=np.array([n], np.int32)).values()
                for window in (False, True):
                    new = np.concatenate([run.push(x[:, i:i+1]) for i in range(n)]+[run.flush(window=window)], 1)
                    self.assertEqual(new.shape[1], 2*n)
                    np.testing.assert_allclose(new, old[:, :2*n], rtol=2e-5, atol=2e-6)
                self.assertFalse(old[:, 2*n:].any())

    def test_a_mask_that_ends_elsewhere(self):
        with self.assertRaisesRegex(Error, "does not mask the frames after the first n"):
            self.graph(extra=1).plan(4, lookahead=True).build()

    def test_a_fill_that_is_not_one_value(self):
        with self.assertRaisesRegex(Error, "more than one value"):
            self.graph(fill=np.arange(12, dtype="f").reshape(1, 12, 1, 1)).plan(4, lookahead=True).build()

    def test_the_stream_counts_by_itself(self):
        run = st.Stream(st.pack(self.graph().plan(4, lookahead=True).build()))
        with self.assertRaisesRegex(Error, "Leave out n"):
            run.push(dict(x=np.zeros((1, 4, 1, 1), "f"), n=np.array([4])))

    def test_captures_with_fewer_real_frames(self):
        p = self.graph().plan(4, lookahead=True)
        data = st.pack(p.build())
        x = np.random.default_rng(5).standard_normal((1, 12, 1, 1), dtype="f")
        for n, ok in [(7, True), (13, False)]:
            pairs = {p.sig.key: [(Case(Path("speech.npz"), {}), dict(x=x, n=np.array([n], np.int32)))]}
            with patch.object(st, "load_cases", lambda paths: [None]), patch.object(st, "matched", lambda *args: pairs):
                out = io.StringIO()
                with redirect_stdout(out), nullcontext() if ok else self.assertRaisesRegex(Error, "fits the window"):
                    st.verify(p, data, ["speech.npz"])
            self.assertEqual("speech.npz" in out.getvalue(), ok)

    def test_a_choice_between_two_sounds(self):
        g = self.graph()
        x, dims = g.x, g.d
        real = g.op(OP.LESS, [g.c(np.arange(24).reshape(24, 1, 1)), self.n], [24, 1, 1], S.LessOptionsT(), dtype=TYPE.BOOL).x
        other = g.op(OP.NEG, [x], dims).x
        g.op(OP.SELECT_V2, [real, x, other], dims)
        with self.assertRaisesRegex(Error, "mixes the number of frames"):
            g.plan(4, lookahead=True).build()

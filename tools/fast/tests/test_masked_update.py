"""A short convolution counts tokens while the update masks its inputs."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_int2 import Bonsai, Decoder
from test_linear import HIDDEN, WIDTHS
from test_sliced_filter import composite
from tiny_file import OP, TYPE

from fast.errors import Refused
from fast.read_lm import read
from fast.rewrite import Rewrite


class Masked(Bonsai):
    def attention(self, x, layer):
        if layer >= 2:
            return Decoder.attention(self, x, layer)
        g, t, n = self.g, self.t, sum(WIDTHS)
        if not layer:
            self.masks = {}
            pad = 256 if t > 1 and self.s["fault"] == "padding" else 257
            self.real = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.ints(pad)], [1, t], TYPE.BOOL)
        conv = f"kv_cache_c_{layer}"
        row = g.mul(g.product(x, f"{layer}.conv"), self.real_tokens(1, t, 1))
        args = [row, self.port(conv, [1, 3, n]), g.floats(self.model.weights[f"{layer}.taps"], [1, 4, n])]
        if t > 1:
            flag = g.add(OP.CAST, [self.real], [1, t], options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32)
            total = g.add(OP.SUM, [flag, g.ints(1)], [1], options="ReducerOptions")
            count = g.add(OP.CAST, [total], [1], TYPE.INT32, "CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32)
            args.append(g.ints(t) if self.s["fault"] == "count" else count)
        attrs = dict(conv_L_cache=4, is_gated=False, use_silu=True)
        mixed, self.outputs[conv] = composite(g, "odml.short_conv_step", args, attrs, self.mix)
        out = self.after_conv(x, layer, mixed)
        return g.mul(out, self.real_tokens(1, t, 1)) if self.s["fault"] == "extra" else out

    port = Decoder.port

    def mix(self, b, x, history, weight, count=None):
        t, n = self.t, sum(WIDTHS)
        x, w = b.transpose(x, 0, 2, 1), b.transpose(weight, 2, 0, 1)
        joined = b.concat([b.transpose(history, 0, 2, 1), x], 2)
        if count is None:
            y = b.add(OP.SUM, [b.mul(joined, b.reshape(w, 1, n, 4)), b.ints(2)], [1, n, 1], options="ReducerOptions", keepDims=True)
            out = b.slice(joined, [0, 0, 1], [1, n, 3])
        else:
            w = b.reshape(w, n, 4)
            for i in range(4):
                j = 1 - i if self.s["fault"] == "tap" and i < 2 else i
                part = b.mul(x if i == 3 else b.slice(joined, [0, 0, i], [1, n, t]), b.slice(w, [0, j], [n, 1]))
                y = b.plus(y, part) if i else part
            at = b.add(OP.ADD, [count, b.ints(0, 1, 2)], [3], TYPE.INT32, "AddOptions")
            out = b.add(OP.GATHER, [joined, at], [1, n, 3], options="GatherOptions", axis=2)
        return b.transpose(b.mul(y, b.add(OP.LOGISTIC, [y], b.shapes[y])), 0, 2, 1), b.transpose(out, 0, 2, 1)


class MaskedUpdate(unittest.TestCase):
    def file(self, fault=""):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name, "masked.litertlm")
        with mock.patch.object(tiny_file, "_Decoder", Masked):
            tiny_file.write_tiny_file(path, layers=3, hidden=HIDDEN, cache=64, prompts=(5, 1), fault=fault)
        return path

    def test_masked(self):
        old = self.file()
        plan = Rewrite(old)
        self.assertLess(max(plan.proved_old, plan.proved_new), 1e-11)
        new = old.with_name("new.litertlm")
        plan.write(new)
        self.assertTrue(plan.compare(new)["same"])
        self.assertLess(read(new).prove(), 1e-11)

    def test_faults(self):
        for fault, why in (("count", "gate projections"), ("tap", "wrong projection"), ("padding", "same padding token"),
                           ("extra", "outside its linear attention")):
            with self.subTest(fault=fault), self.assertRaisesRegex(Refused, why):
                read(self.file(fault)).prove()

    def test_padding_notes(self):
        from test_empty_places import named

        old = self.file()
        other = named(old, old.with_name("notes.litertlm"), [11])
        with self.assertRaisesRegex(Refused, "notes.*11.*257"):
            read(other).prove()
        matching = named(old, old.with_name("matching.litertlm"), [257])
        self.assertLess(read(matching).prove(), 1e-11)

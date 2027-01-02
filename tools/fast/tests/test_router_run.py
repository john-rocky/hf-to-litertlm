"""Change just the router of a seeded random file, in one signature."""
from types import SimpleNamespace
from unittest.mock import patch

from fast import moe_layer, reading
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.check_model import Numbers
from fast.check_products import Products
from fast.check_rounding import compare_with_original
from fast.errors import Refused, Unusable
from tests import test_plain_checks as sigmoid
from tests.choice_model import config, write
from tests.test_original import Folder


class Router(Folder):
    def changed(self, change, tokens=1):
        path = self.folder / (change + ".litertlm")
        original = moe_layer.choose

        def choose(call, layer, x):
            g = call.g
            start = len(g.sub.operators)
            ids, shares = original(call, layer, x)
            if layer or call.t != tokens:
                return ids, shares
            steps = g.sub.operators[start:]
            k = call.c.mixture.chosen
            if change == "swap":
                shares = g.gather(shares, g.integers([1, 0, *range(2, tokens)]), axis=1)
            elif change == "fixed":
                steps[-2].inputs[1] = g.integers(range(k))
            elif change == "axis":
                values = steps[-1].inputs[0]
                shares = g.reshape(g.softmax(g.reshape(values, [k, 1])), [1, 1, k])
            elif change == "double":
                shares = g.multiply(shares, g.number(2))
            elif change == "common bias":
                n = call.c.mixture.experts
                steps[0].inputs[2] = g.constant([1.] * n, [n])
            elif change == "activation":
                steps[0].builtinOptions.fusedActivationFunction = 1
            return ids, shares

        with patch.object(moe_layer, "choose", choose):
            if change == "double":
                author = sigmoid.checkpoint(self.folder)
                sigmoid.write(path, author, False)
            else:
                author = SimpleNamespace(config=config(), weights={})
                write(self.folder, author.config, {path.name: ["experts.by_rank"] if change == "fixed" else []})
        signature = "decode" if tokens == 1 else f"prefill_{tokens}"
        reason = rf"router.*layer 0.*{signature}.*(shares|numbers).*expert [0-9]+"
        with self.subTest("tables"), self.assertRaisesRegex(Refused, reason):
            tables_by_layer(File(path).decoder, "decode", rebuild=True, mixture=author.config.mixture)
        with self.subTest("products"), self.assertRaisesRegex(Refused, reason):
            Products(File(path), author)
        with self.subTest("logits"), self.assertRaisesRegex(Refused, reason):
            Numbers(File(path), author, None, [])
        if change == "double":
            line = compare_with_original(File(path), self.folder, 1)
            self.assertFalse(line.passed)
            self.assertRegex(line.sentence, reason)
        else:
            with self.subTest("plain"), self.assertRaisesRegex(Unusable, reason):
                reading.of_the_file(path)

    def test_exchanged_tokens(self):
        self.changed("swap", 16)

    def test_fixed_indices(self):
        self.changed("fixed")

    def test_softmax_axis(self):
        self.changed("axis")

    def test_doubled_sigmoids(self):
        self.changed("double")

    def test_fused_activation(self):
        self.changed("activation")

    def test_common_bias(self):
        self.changed("common bias")


class DirectRouter(Folder):
    def test_old_normalizations(self):
        from dataclasses import replace
        from fast.graph import OP, filled, tfl

        c = config(f=64)
        m = replace(c.mixture, shares="sigmoid", total=2.5, bias=True, direct=True)
        c = replace(c, mixture=m)
        original = moe_layer.choose

        def changed(call, layer, x):
            g = call.g
            other = replace(m, direct=False, total=2.5 if floor else 0.)
            with patch.object(call, "c", replace(c, mixture=other)):
                ids, shares = original(call, layer, x)
            if not floor:
                shape = [1, call.t, 1]
                total = g.op(OP.SUM, [shares, g.integers([-1])], shape, options=filled(tfl.ReducerOptionsT(), keepDims=True))
                inverse = g.op(OP.DIV, [g.number(1.), total], shape, options=tfl.DivOptionsT())
                shares = g.multiply(g.multiply(shares, inverse), g.number(m.total))
            return ids, shares

        for floor in (True, False):
            with self.subTest(floor=floor), patch.object(moe_layer, "choose", changed):
                name = f"old-{floor}.litertlm"
                write(self.folder, c, {name: []})
                with self.assertRaisesRegex(Refused, "overflow"):
                    tables_by_layer(File(self.folder / name).decoder, "decode", rebuild=True, mixture=m)

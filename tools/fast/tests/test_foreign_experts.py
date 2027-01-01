"""Small files with independently stored scales and router operations."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import moe_layer, reading
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.check_products import Products
from fast.check_weights import compare_weights
from fast.errors import Refused, Unusable
from fast.expert_weights import Tables
from fast.graph import INT32, OP, tfl
from fast.plans import Whole
from fast.replace import write_replacement
from tests.choice_model import config, write
from tests import test_dense_checks as dense
from tests.test_original import Folder


class Foreign(Folder):
    def setUp(self):
        super().setUp()
        self.path = self.folder / "old.litertlm"

    def test_scales(self):
        original = moe_layer.write

        def separate(call, layer, x):
            result = original(call, layer, x)
            graph = call.g.sub
            op = graph.operators[-1]
            for i in (3, 5):
                code, scales = (graph.tensors[j] for j in op.inputs[i:i + 2])
                scales.shape[-1] = 1
                q = code.quantization.details
                q.blockSize, q.blockShape = 64, [1, 1, 1, 64]
            return result

        c = config(f=128)
        with patch.object(moe_layer, "write", separate), patch.object(Tables, "block_for", lambda t, bank: 32 if t.names[bank].endswith("down") else 0):
            write(self.folder, c, {self.path.name: []})
        old = File(self.path)
        with self.subTest("comparison reader"):
            parts = tables_by_layer(old.decoder, "decode")[0]
            self.assertEqual([parts[k].block for k in ("gate", "up", "down")], [64, 64, 32])
        plan = Whole(str(self.path))
        copy, other = (self.folder / name for name in ("copy.litertlm", "replace.litertlm"))
        plan.write(str(copy))
        self.assertTrue(plan.compare(str(copy))["same"])
        args = SimpleNamespace(old=str(self.path), new=str(self.path), out=str(other))
        self.assertEqual(write_replacement(args, {}), 0)
        for path in (copy, other):
            line = compare_weights(old, File(path), 1)
            self.assertTrue(line.passed, line)

    def test_router(self):
        c = config()
        for change in ("bias", "sigmoid", "scale", "clip", "beta"):
            with self.subTest(change=change):
                path = self.folder / (change + ".litertlm")
                with patch.object(moe_layer, "choose", router(change)):
                    write(self.folder, c, {path.name: []})
                with self.assertRaisesRegex(Unusable, "router.*layer 1"):
                    reading.of_the_file(path)
                with self.assertRaisesRegex(Refused, "router.*layer 1"):
                    Products(File(path), SimpleNamespace(config=c, weights={}))

    def test_flat_scores(self):
        author = dense.checkpoint(self.folder, 1)
        c = author.config
        author = replace(author, config=replace(c, mixture=replace(c.mixture, chosen=8)))
        for change in ("flat", "rank", "swap"):
            with self.subTest(change=change):
                path = self.folder / (change + ".litertlm")
                with patch.object(moe_layer, "choose", router(change)):
                    dense.write(path, author, False, fault="swap" if change == "swap" else None)
                if change == "swap":
                    with self.assertRaises(Refused):
                        tables_by_layer(File(path).decoder, "prefill_16")
                    with self.assertRaises(Refused):
                        Whole(str(path))
                else:
                    self.assertTrue(Whole(str(path)).report()["experts"])
                    for name in ("decode", "prefill_16"):
                        self.assertEqual(tables_by_layer(File(path).decoder, name)[0]["up"].inside, 1)


def router(change):
    def choose(call, layer, x):
        g, t, m = call.g, call.t, call.c.mixture
        n, k = m.experts, m.chosen
        weight = g.weight(f"{layer}.expert_router", [n, call.c.hidden])
        bias = g.constant(np.arange(n) / 8, [n]) if change == "bias" else -1
        scores = g.linear(x, weight, bias)
        if change == "scale":
            scores = g.multiply(scores, g.number(2))
        if change == "clip":
            scores = g.op(OP.MAXIMUM, [scores, g.number(-1)], [1, t, n])
        if change in ("flat", "swap", "rank"):
            scores = g.reshape(scores, [t, n])
        shape = [*g.shapes[scores][:-1], k]
        if change == "rank" and t == 1:
            from fast.choice import by_rank
            line, ids = by_rank(g, scores, n, k)
            values = g.gather(scores, line, axis=1)
        else:
            values = g.op(OP.TOPK_V2, [scores, g.constant([k], [], INT32)], shape, options=tfl.TopKV2OptionsT())
            ids = g.tensor(shape, INT32)
            g.sub.operators[-1].outputs.append(ids)
        if change == "swap" and t > 1:
            values = g.gather(values, g.integers(range(t - 1, -1, -1)), axis=0)
        shares = g.each(OP.LOGISTIC, values) if change == "sigmoid" else g.softmax(values)
        if change == "beta":
            g.sub.operators[-1].builtinOptions.beta = 2.
        return g.reshape(ids, [1, t, k]), g.reshape(shares, [1, t, k])

    return choose

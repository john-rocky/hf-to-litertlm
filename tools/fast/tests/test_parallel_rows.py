"""Equivalent ways to gather a joined row and to multiply by groups of output rows."""
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

import tiny_file
from test_turned_row import old_way
from fast.decoder import Call
from fast.errors import Refused
from fast.read_lm import read
from fast.rewrite import Rewrite
from fast.weight_map import stored


class Rows(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.old = Path(temp.name, "old.litertlm")
        self.new = self.old.with_name("new.litertlm")

    def split(self, bits=4, fault=""):
        original = tiny_file._Graph.product

        def product(g, x, name):
            if not name.endswith(".down"):
                return original(g, x, name)
            names = [name + str(i) for i in range(2)]
            for key, part in zip(names, (slice(0, 16), slice(16, None))):
                g.model.weights[key] = tuple(a[part] for a in g.model.weights[name])
            first, second = [original(g, x, key) for key in names]
            if fault == "scale" and g.sub.name != b"decode":
                weight = g.sub.operators[-1].inputs[1]
                q = g.sub.tensors[weight].quantization
                q.scale = q.scale * 2
            if fault == "order" and g.sub.name != b"decode":
                first, second = second, first
            if fault == "repeat":
                second = first
            return g.concat([first, second], len(g.shapes[x]) - 1)

        with patch.object(tiny_file._Graph, "product", product):
            tiny_file.write_tiny_file(self.old, bits=bits, hidden=32)

    def test_down(self):
        for bits in (8, 4):
            with self.subTest(bits=bits):
                self.split(bits)
                plan = Rewrite(self.old)
                self.assertEqual(len(stored(plan.old.matrices["0.down"])["scales"]), 2)
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                self.new.unlink()

    def test_draft(self):
        from composite_draft import make
        from draft_fixture import draft

        for source in (self.split, self.turned):
            with self.subTest(source=source.__name__):
                source()
                old = self.new if source == self.turned else self.old
                model = make(old, old.parent / "draft")
                new = old.with_name(source.__name__ + ".litertlm")
                done = draft(old.parent, old, model, new, "--no-test")
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_down_faults(self):
        for fault in ("order", "repeat", "scale"):
            with self.subTest(fault=fault), self.assertRaises(Refused):
                self.split(bits=8, fault=fault)
                Rewrite(self.old)

    def turned(self, fault=""):
        def swap(call, row):
            g, c = call.g, call.c
            pairs = np.arange(c.joined).reshape(-1, c.head_dim)
            pairs = np.roll(pairs, c.head_dim // 2, axis=1)
            if fault == "head":
                pairs[1] = pairs[0]
            cos, sin = call.waves[True]
            factors = np.ones_like(pairs, dtype="f4")
            factors[-c.kv_heads:] = 0
            if fault == "sign":
                factors[0] = -1
            if fault == "value":
                factors[-1] = 1
            sin = g.multiply(sin, g.constant(factors, [1, 1, c.joined]))
            return g.add(g.multiply(row, cos), g.multiply(g.gather(row, g.integers(pairs.ravel()), 2), sin))

        with patch.object(tiny_file, "_Decoder", old_way(16, 1)):
            tiny_file.write_tiny_file(self.old)
        self.new.unlink(missing_ok=True)
        # Only the malformed fixtures need to get past the writer.
        build = patch("fast.rewrite.prove_graph", return_value=0.0) if fault else nullcontext()
        with patch.object(Call, "turn_row", swap), build:
            Rewrite(self.old).write(self.new)

    def test_turn(self):
        self.turned()
        read(self.new).prove()
        for fault in ("head", "value", "sign"):
            with self.subTest(fault=fault):
                self.turned(fault)
                with self.assertRaises(Refused):
                    read(self.new).prove()

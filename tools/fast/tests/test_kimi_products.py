"""Half-width projections still feed full-width gates, norms and attention."""
from unittest.mock import patch

import numpy as np

from test_kimi import Calls
from fast import forms, read_hf
from test_forms import EIGHT
from fast.check_agreement import next_scores
from fast.check_file import TYPE
from fast.check_half import cpu_path, fault
from fast.check_product_range import Ranges
from fast.half_products import KIMI

ALL = ("kimi.block", "kimi_prompt.long", "kimi_step.pair", "kimi_groups.compact", "kimi_norm.joined", "kimi_products.fp16")


class Products(Calls):
    def test_queries(self):
        file = self.packed("kimi_products.fp16")
        self.assertEqual(file.kimi_products, "only")
        self.assertTrue(file.half_products and file.only_on_a_gpu)
        sub = file.decoder.subgraph("decode")
        found = set()
        full = {"b", "forget", "output_gate", "kva", "qkv"}
        for op in sub.operators:
            if file.decoder.name(op) != "FULLY_CONNECTED":
                continue
            role = sub.tensors[op.inputs[1]].name.decode().rpartition(".")[2]
            if role in KIMI | full:
                found.add(role)
                actual = sub.tensors[op.outputs[0]]
                self.assertEqual(actual.type, TYPE.FLOAT32 if role in full else TYPE.FLOAT16)
                with patch.object(actual, "type", TYPE.FLOAT16 if role in full else TYPE.FLOAT32):
                    self.assertIsNotNone(fault(file))
        self.assertEqual(found, KIMI | full)
        with patch.object(file, "kimi_products", False):
            self.assertIsNotNone(fault(file))
        with cpu_path(file) as path:
            copy = type(file)(path)
            self.assertFalse(copy.half_products or copy.kimi_products)
            self.assertIsNone(fault(copy))
        self.compare(file)

    def test_range(self):
        original = read_hf.read_model(self.folder, 256)
        ranges = Ranges(original, kimi="only")
        next_scores(original, list(range(64)), 1, ranges)
        self.assertEqual(set(ranges.maxima), KIMI)
        self.assertTrue(ranges.line().passed)
        ranges = Ranges(original, kimi="only")
        for role in KIMI:
            ranges.matrix("0." + role, np.ones(2), np.array([70000.]))
        self.assertEqual(set(ranges.maxima), KIMI)
        self.assertFalse(ranges.line().passed)
        self.assertIn("kimi_products.fp16", ranges.line().details["now"])

    def test_together(self):
        file = self.packed(*ALL)
        self.compare(file)

    def test_first_five(self):
        self.compare(self.packed(*ALL[:-1]))

    def test_split_cache(self):
        """Its rows are values too. The trial with a very large key must not leave the range of 16 bits."""
        for name in ("products.fp16", "kimi_products.fp16"):
            with self.subTest(name=name):
                self.packed("kimi_cache.split", name)
                (self.folder / "4.litertlm").unlink()

    def test_with_existing_products(self):
        file = self.packed("products.fp16", *ALL[:-1])
        self.assertTrue(file.half_products)
        self.assertFalse(file.kimi_products)
        self.compare(file)

    def test_extended_products(self):
        file = self.packed("products.fp16", *ALL)
        self.assertEqual(file.kimi_products, "also")
        self.compare(file)

    def test_selection(self):
        for name in ALL:
            with self.subTest(name=name), self.assertRaises(forms.LedgerError):
                forms.choose(EIGHT, "", 4, switches=[name])
        for bits, path, switch in ((4, "cpu", ALL[-1]), (8, None, ALL[-1]), (4, None, "decode:" + ALL[-1])):
            with self.assertRaises(forms.LedgerError):
                forms.choose(self.c, "", bits, path=path, switches=[switch])

"""Small squared ReLU experts, including routes the sample never takes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_gpu_steps import DENSE, SHORT, choose, config
from test_nemotron_experts import Folder, make, write_original

from fast import decoder, forms, metadata, model, pack, read_hf, read_lm
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_original import _lines
from fast.check_product_range import Ranges
from fast.check_products import Products
from fast.check_rounding import compare_with_original
from fast.errors import Refused
from fast.squared_relu import Factors, LABEL, SQUARE, recover


class Checks(Folder):
    def setUp(self):
        super().setUp()
        self.weights = make(self.folder, "EM")

    def original(self):
        config = self.folder / "config.json"
        before = config.read_bytes()
        write_original(self.folder, "llama", self.weights)
        config.write_bytes(before)
        return read_hf.read_model(self.folder, 256)

    def write(self, *switches, square=SQUARE, schedule="EM"):
        self.path = self.folder / f"{square.gate}-{square.up}-{'-'.join(switches)}.litertlm"
        author = self.original()
        c, form = choose(config(3, 4, 8, schedule), switches)
        c = replace(c, mixture=replace(c.mixture, square=square))
        options = SimpleNamespace(bits=8, threads=1, scales="32", table=8, output_bits=8)
        with ThreadPoolExecutor(1) as pool:
            matrices = model.Rounding(options, None).plain(replace(author, config=c), pool)
            sections, _, _ = metadata.describe(self.folder, c)
            items = dict(model_type="tf_lite_prefill_decode", nemotron_h=schedule, prefer_activation_type="fp32")
            pack.write_file(self.path, decoder.write_graph(c, form, (16, 1)), matrices | author.vectors,
                            sections, items=items, runtime=forms.EXPERT_RUNTIME)
        return author, File(self.path)

    def shrink(self, group, factor):
        for name, values in self.weights.items():
            if group in name:
                if "up_proj" in name:
                    values *= factor
                elif "down_proj" in name:
                    values /= factor**2

    def test_activation(self):
        for group, switches in ((".experts.", ()), (".shared_experts.", (DENSE,))):
            with self.subTest(group=group):
                self.weights = make(self.folder, "EM")
                self.shrink(group, .03)
                original, file = self.write(*switches)
                products = Products(file, original, activation_only=True)
                next_scores(original, list(range(96)), 1, products)
                line = products.line()
                self.assertFalse(line.passed, line)
                self.assertIn("squared ReLU", line.sentence)
                self.assertIn("allowed: 1 %", line.sentence)
                self.assertIn("shared part" if switches else "expert", line.sentence)

    def test_floors(self):
        self.shrink(".experts.", .03)
        self.weights["backbone.layers.0.mixer.experts.0.up_proj.weight"][0] = 0
        original, _ = self.write()
        lines = _lines(self.path, None, original, 1, False)
        name, weights = next(lines)
        self.assertEqual(name, "weights")
        self.assertTrue(weights.passed, weights)
        self.assertIn("up 2^-11 (255 rows raised)", weights.sentence)
        self.assertIn("down 2^-14", weights.sentence)
        name, warning = next(lines)
        self.assertEqual(name, "look at")
        self.assertIn("255 of 255", warning.sentence)

    def test_missed_expert(self):
        self.weights["backbone.layers.0.mixer.gate.e_score_correction_bias"][:] = [2, 2, 2, 0, 0, 0, 0, 0]
        self.weights["backbone.layers.0.mixer.experts.7.up_proj.weight"] *= 1000
        original = self.original()
        ranges = Ranges(original)
        tokens = list(range(64))
        np.testing.assert_array_equal(next_scores(original, tokens, 1, ranges), next_scores(original, tokens, 1))
        line = ranges.line()
        self.assertFalse(line.passed)
        self.assertIn("routed product", line.sentence)
        self.assertEqual(line.details["experts"][0], dict(reached=3, tried=5, total=8))
        self.assertGreater(line.details["maxima"]["routed product"]["write"], 65504)

    def test_rare_choices_use_the_largest_inputs(self):
        ranges = Ranges(self.original())
        x = np.arange(40, dtype="f4")[:, None]
        selected = {e: (np.arange(count), np.zeros(count, "i4")) for e, count in enumerate((1, 15, 16, 17))}
        trials = ranges.trials(0, x, selected)
        self.assertEqual(set(trials), {0, 1, 4, 5, 6, 7})
        for inputs in trials.values():
            np.testing.assert_array_equal(inputs, x[-16:][::-1])

    def test_small_products(self):
        self.shrink(".shared_experts.", .001)
        original = self.original()
        ranges = Ranges(original)
        next_scores(original, list(range(64)), 1, ranges)
        line = ranges.line()
        self.assertFalse(line.passed, line)
        self.assertIn("change by 7.7 %", line.sentence)
        self.assertEqual(line.details["now"], "rebuild without --form products.fp16")
        self.assertGreater(line.details["underflow"]["shared layer 0"], .001)
        self.assertIn("turn small products", line.sentence)

    def test_down_weights_decide_the_loss(self):
        for down, expected in (([0., 1.], 0.), ([1., 0.], 1.)):
            ranges = Ranges(self.original())
            product = np.array([[2.**-25, 2.**-24]])
            matrix = np.array([down])
            ranges.record("routed product", write=product)
            ranges.small(0, "routed", product, matrix, product @ matrix.T)
            line = ranges.line()
            self.assertEqual(line.details["underflow"]["routed layer 0"], expected)
            self.assertEqual("turn small products" in line.sentence, bool(expected))

    def test_short_without_prompt_experts(self):
        self.weights = make(self.folder, "ME")
        original, file = self.write(SHORT, schedule="ME")
        self.assertEqual(read_lm.read(self.path).config.mixture.square, SQUARE)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        # Only the combined multiplier and the scale ratio remain in an unlabelled graph.
        unlabelled = self.folder / "unlabelled.litertlm"
        unlabelled.write_bytes(self.path.read_bytes().replace(LABEL.encode(), b"x" * len(LABEL)))
        file = File(unlabelled)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        self.assertEqual(Products(file, original, activation_only=True).config.mixture.square, SQUARE)
        self.assertLess(read_lm.read(unlabelled).prove(), 1e-10)

    def test_invalid_multiplier(self):
        _, file = self.write(square=Factors(128., 1/4, .3))
        weights = compare_with_original(file, self.folder, 1)
        self.assertFalse(weights.passed)
        self.assertIn("powers of two", weights.sentence)
        with self.assertRaisesRegex(Refused, "powers of two"):
            read_lm.read(self.path)

    def test_factors(self):
        for square in (Factors(32., 1/16, .5), Factors(64., 1/4, 1/16), Factors(128., 1/4, 1/32), SQUARE):
            for switches in ((), (SHORT,), (SHORT, DENSE)):
                with self.subTest(square=square, switches=switches):
                    original, file = self.write(*switches, square=square)
                    weights = compare_with_original(file, self.folder, 1)
                    self.assertTrue(weights.passed, weights)
                    read = read_lm.read(self.path)
                    self.assertEqual(read.config.mixture.square, square)
                    self.assertEqual(read.config.mixture.total, 2.5)
                    products = Products(file, original, activation_only=True)
                    self.assertEqual(products.config.mixture.square, square)
                    next_scores(original, list(range(64)), 1, products)
                    self.assertTrue(products.line().passed)
        for gate, up, weight in ((32, .0625, .3), (32, .03, .5), (32, .0625, 1.), (0, 0, .5)):
            with self.assertRaisesRegex(Refused, "powers of two"):
                recover(np.array([gate]), np.array([up]), weight)

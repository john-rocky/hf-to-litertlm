"""The same block before and after widening its scale."""
from types import SimpleNamespace
import unittest

import numpy as np

from fast import check_rounding as check
from fast.check_products import Products
from fast.quantize import block_scales


def rows(x, y, scales, block=0, text=False):
    matrix = SimpleNamespace(rows=len(x), columns=x.shape[1], bits=4, block=block, bias=None,
                             scales=scales, raw_scales=scales.astype("f2") if block else scales,
                             floats=lambda a, b: y[a:b])
    original = SimpleNamespace(data=x, floats=lambda a, b: x[a:b])
    return check._compare("decode", [("q", original, None)], [matrix], SimpleNamespace(map=map), text)[0]


class Widened(unittest.TestCase):
    def test_same_limits(self):
        for width in (32, 64, 128):
            for value in (1.01, .0001):
                with self.subTest(width=width, value=value):
                    x = np.full((2, width), value, "f4")
                    scale = block_scales(x, width, "error")
                    y = np.rint(x / scale) * scale
                    for block in (width, 0):
                        self.assertIsNone(rows(x, y, scale, block))
                        self.assertIsNone(rows(x, y, scale, block, True))

    def test_nearest_half_scale(self):
        for width in (32, 64, 128):
            x = np.full((1, width), 1.01, "f4")
            scale = (x[:, :1] / 7).astype("f2").astype("f4")
            self.assertIsNone(rows(x, scale * np.full_like(x, 7), scale))

    def test_products(self):
        for width in (32, 64, 128):
            x = np.full((3, width), .0001, "f4")
            scales = block_scales(x, width, "error")
            scales[2] = x.max() / 7
            y = np.rint(x / scales) * scales
            p = Products.__new__(Products)
            p.stacks = {"q": ([SimpleNamespace(rows=3, bits=4, block=0, scales=scales, floats=lambda a, b: y[a:b])], 1)}
            p.sums = {"q": np.zeros((2, 2))}
            p.add("q", 0, x[1:], np.eye(width, dtype="f4"), x[1:].T)
            self.assertTrue(p.line().passed)
            self.assertLess(p.sums["q"][1, 1], p.sums["q"][1, 0] / 10)

    def test_wrong_rows(self):
        for width in (32, 64, 128):
            x = np.full((1, width), 7., "f4")
            x[:, ::3] = -4
            unit = np.ones((1, 1), "f4")
            next_half = np.nextafter(np.float16(1), np.float16(2))
            wrong = [
                (x, x * 2, unit * 2), (x, x * next_half, unit * next_half),
                (x, x * 1.00001, unit * 1.00001), (x, -x, unit),
                (x, x * 0, unit), (x, x + 1, unit), (x, x - 1, unit),
                (x, np.roll(x, 1), unit), (x, np.roll(x, 2), unit),
                (x * 2**-16, x * 2**-15, unit * 2**-15),
                (x * 2**-16, x * 0, unit * 2**-15),
                (x * 0, x, unit), (x, x * .5, unit * .5),
            ]
            for i, (original, changed, scale) in enumerate(wrong):
                with self.subTest(width=width, fault=i):
                    self.assertIsNotNone(rows(original, changed, scale))
                    # An adjacent block must not relax this row.
                    self.assertIsNotNone(rows(np.vstack([x, original]), np.vstack([x, changed]), np.vstack([unit, scale])))

    def test_small_row_with_a_float_scale(self):
        for width in (32, 64, 128, 96):
            x = np.full((1, width), .0001, "f4")
            scale = np.full((1, 1), 2**-14, "f4")
            if width != 96:
                scale = np.nextafter(scale, np.float32(1))
            self.assertIsNotNone(rows(x, 2 * scale + x * 0, scale, text=True))

    def test_other_widths_keep_the_row_limit(self):
        x = np.full((2, 96), 7., "f4")
        scale = np.array([[1.], [1.01]], "f4")
        self.assertIsNotNone(rows(x, x * scale, scale))

    def test_each_comparison(self):
        for width in (32, 64, 128):
            for value, substitute, expected in (
                (1.01, None, (True, True, True)),
                (.0001, None, (True, True, True)),
                (10.4658203125, 1.5, (False, True, True)),
                (0., None, (False, False, False)),
                (.000001, 2**-13, (False, False, False)),
                (.000001, None, (True, True, True)),
            ):
                x = np.full((1, width), value, "f4")
                scale = block_scales(x, width, "error")
                if substitute:
                    scale[:] = substitute
                y = np.rint(x / scale) * scale
                if not value:
                    y[0, 0] = scale.item()
                for joined in (False, True):
                    with self.subTest(width=width, value=value, scale=scale.item(), joined=joined):
                        self.assertEqual(self.comparisons(x, y, scale, joined), expected)

    def comparisons(self, x, y, scales, joined):
        width = x.shape[1]

        def matrix(numbers, steps):
            return SimpleNamespace(rows=len(numbers), columns=width, bits=4, block=0, bias=None,
                                   scales=steps, floats=lambda a, b: numbers[a:b])

        def part(name, numbers):
            return name, SimpleNamespace(data=numbers, floats=lambda a, b: numbers[a:b]), None

        if joined:
            # The middle part begins one row in and ends in the next matrix.
            pad = np.full_like(x, 7.)
            pad_scale = np.ones_like(scales)
            x = np.vstack([pad, x])
            stack = [matrix(np.vstack([pad, pad]), np.vstack([pad_scale, pad_scale])),
                     matrix(np.vstack([y, pad]), np.vstack([scales, pad_scale]))]
            parts = [part("q", pad), part("k", x), part("v", pad)]
        else:
            stack, parts = [matrix(y, scales)], [part("k", x)]
        weights = [check._compare("decode", parts, stack, SimpleNamespace(map=map), text)[0] for text in (False, True)]
        p = Products.__new__(Products)
        p.stacks = {"k": (stack, int(joined))}
        p.sums = {"k": np.zeros((2, len(x)))}
        p.add("k", 0, x, np.eye(width, dtype="f4"), x.T)
        return weights[0] is None, weights[1] is None, p.line().passed

    def test_experts(self):
        from fast.check_expert_weights import PARTS, Table, _text_matrix
        from fast.record import Mixture

        for width in (32, 64, 128):
            for value, scale, code, valid in ((0., 2**-14, 1, False), (1e-6, 2**-13, 0, False),
                                              (1e-6, 2**-14, 0, True), (.0001, 2**-14, 2, True)):
                with self.subTest(width=width, value=value, scale=scale):
                    x = np.eye(width, dtype="f4") * 7
                    x[0] = value
                    q = np.eye(width, dtype="i1") * 7
                    q[0] = code
                    table = Table.__new__(Table)
                    table.width = table.block = width
                    table.bits = 4
                    table.scales = np.ones((width, 4, 1), "f2")
                    table.scales[0] = scale
                    table.codes = np.repeat(((q[:, ::2] & 15) | (q[:, 1::2] << 4))[:, None], 4, 1)
                    self.assertEqual(_text_matrix(x, table, 0)[0] is None, valid)
                    self.assertEqual(rows(x, table.floats(0), table.steps(0), width) is None, valid)

                    p = Products.__new__(Products)
                    p.config = SimpleNamespace(mixture=Mixture(4, 1, width, bits=4), activation="silu")
                    p.tables = {0: dict.fromkeys(PARTS, table)}
                    weights = {"0.expert_" + part: SimpleNamespace(expert=lambda e: x) for part in PARTS}
                    p.original = SimpleNamespace(config=p.config, weights=weights)
                    p.sums, p.reached, p.file = {}, {}, SimpleNamespace(map=None)
                    p.experts(0, np.eye(width, dtype="f4"), np.zeros((width, 4), "f4"), SimpleNamespace(map=map))
                    self.assertEqual(p.line().passed, valid)

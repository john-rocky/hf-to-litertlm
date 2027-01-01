"""Bounds on the scores, rounding error and storage of small picture graphs."""
from collections import Counter
from dataclasses import replace
from math import prod
from unittest import TestCase

import numpy as np

from fast import check_pictures, picture_graph, pictures, pixtral, qwen_eye, qwen_graph
from fast.container import Source
from fast.errors import Refused
from fast.old_graph import BITS, Model
from tests.test_qwen_pictures import eye


def live(graph):
    """Count ports throughout the call and temporary tensors through their last use."""
    uses = Counter(t for op in graph.operators for t in op.inputs)
    ports = set(graph.inputs + graph.outputs)
    current = set(ports)
    peak = 0
    for op in graph.operators:
        if op.kind != "DEQUANTIZE":
            current.update(op.outputs)
        peak = max(peak, sum(prod(t.shape)*BITS[t.type]//8 for t in current))
        for t in op.inputs:
            uses[t] -= 1
            if not uses[t] and t not in ports:
                current.discard(t)
    return peak


class Limits(TestCase):
    def test_sizes(self):
        for count in range(1, 2049):
            shapes = check_pictures.grids(count)
            self.assertIn((1, 1), shapes)
            self.assertEqual(len(shapes), len(set(shapes)))
            self.assertTrue(all(0 < h*w <= count for h, w in shapes))
            if count >= 3:
                self.assertIn((min(2, count//3), 3), shapes)

    def test_boundary_in_last_head_and_last_part(self):
        c = eye()[0]
        q = np.zeros((513, c.hidden))
        k = np.zeros_like(q)
        phases = np.ones((len(q), c.head//2))
        k[:, -1] = 1
        q[-1, -1] = -9974
        lows = []
        check_pictures.attend(q, k, q, phases, c, lowest=lows)
        self.assertEqual(lows, [-9974])
        q[-1, -1] = -9976
        with self.assertRaisesRegex(Refused, "-9976.*-10000"):
            check_pictures.attend(q, k, q, phases, c, lowest=[])

    def test_filter_rounds_to_float_before_half(self):
        scale = 1 + 2**-11 + 2**-26
        c = replace(eye()[0], patch=1, hidden=1, bits=16, std=(.5/scale,)*3)
        rgb = np.full((2, 2, 3), 255, "u1")
        kernel = np.array([1, 0, 0], "f4").reshape(1, 3, 1, 1)
        coefficient = picture_graph.patch_filter(c, kernel)[0].astype("f2")[0, 0]
        self.assertEqual(coefficient, 1)
        self.assertEqual(check_pictures.filtered(c, kernel, rgb, True)[0, 0], coefficient)

    def test_half_the_signal(self):
        for bits in (8, 16):
            expected = np.ones(2)
            for fraction in (.51, .5):
                got = fraction * expected
                args = got, expected, got, "1 by 1", "encoder", bits
                if fraction == .5:
                    with self.assertRaisesRegex(Refused, f"{bits}-bit.*relative error 0.5"):
                        check_pictures.compare(*args)
                else:
                    check_pictures.compare(*args)

    def test_memory(self):
        c = eye()[0]
        pix = pixtral.Vision(64, 128, 1, 16, 2, 1e4, 1e-5, 64, 1e-6, c.mean, c.std, (), 5, 513, 8, smaller=(512,))
        for size in (replace(c, side=48), replace(c, hidden=8, heads=1, patch=1, text=4096, cells=12),
                     replace(c, hidden=64, heads=16, cells=513, smaller=(512,)), pix):
            with self.subTest(model=size.name, cells=size.cells):
                rng = np.random.default_rng(16)
                weights = {k: rng.standard_normal(shape, dtype="f4") for k, shape in size.shapes()}
                if isinstance(size, qwen_eye.Vision):
                    packed = qwen_graph.encoder(size, weights)
                else:
                    marks = rng.standard_normal((2, size.text), dtype="f4")
                    packed = picture_graph.encoder(size, weights, marks)
                model = Model(Source(b"".join(packed.graph())))
                graphs = [model.signature(name).graph for name, _ in size.graphs()]
                buffers = {t.place for g in graphs for t in g.tensors if t.place}
                stored = sum(length for _, length, _ in buffers)
                stored += sum(12*t.shape[0] for g in graphs for t in g.tensors if t.type == "INT8")
                estimated = pictures.memory(size)
                for key, counted in (("live_bytes", sum(map(live, graphs))), ("stored_bytes", stored)):
                    self.assertAlmostEqual(estimated[key], counted, delta=counted/3)
                biggest = max(4*prod(op.outputs[0].shape) for g in graphs for op in g.operators if op.kind == "SOFTMAX")
                self.assertEqual(estimated["attention_bytes"], biggest)
                if size.smaller:
                    self.assertEqual(biggest, 1 << 28)
                    self.assertGreaterEqual(estimated["live_bytes"], 2 * sum(pictures.memory(one)["attention_bytes"] for _, one in size.graphs()))

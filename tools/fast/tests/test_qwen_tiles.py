"""Ordered Qwen picture slices, shared projections and memory at page size."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import arguments, check_picture_numbers, check_qwen_eye, picture_graph as pg, pictures, qwen_eye, qwen_graph
from fast.container import Source
from fast.errors import Refused, Unusable
from fast.graph import Graph
from fast.old_graph import Model
from fast.picture_numbers import ACCUM, Replay
from tests.picture_counts import COMMON
from tests.qwen_memory import header, page, walk
from tests.test_original import Folder
from tests.test_picture_forms import MASK, MANY, NORM, packed, selected
from tests.test_qwen3_vl import tower
from tests.test_qwen_pictures import eye


class Tiles(Folder):
    def write(self, c, weights):
        path = self.folder / "eye"
        path.write_bytes(packed(qwen_graph, c, weights))
        return path

    def test_graphs(self):
        for make in (eye, tower):
            base, weights = make()
            for bits, forms in ((8, (pg.TILES,)), (16, (pg.TINY, *COMMON, NORM, MANY))):
                c = selected(replace(base, cells=13, smaller=(1, 7), bits=bits), *forms)
                with patch.dict(pg.MAP_LIMITS, {forms[0]: 2*52*11}):
                    path = self.write(c, weights)
                    model = Model(Source(path))
                    counts = walk(model)
                    estimate = pictures.memory(c)
                    self.assertEqual(counts["attention_bytes"], estimate["attention_bytes"])
                    self.assertEqual(counts["largest_bytes"], estimate["largest_bytes"])
                    self.assertLessEqual(counts["live_bytes"], estimate["live_bytes"])
                    self.assertEqual(counts["expanded_bytes"], estimate["expanded_bytes"])
                checks = check_qwen_eye.verify(c, weights, [path], 1)
                self.assertLess(max(r["unexplained"] for r in checks), 1.e-5)
                self.assertEqual({r["tokens"] for r in checks if r["cells"] == 13} & {12, 13}, {12, 13})
                steps = model.signature("vision_13").graph.operators
                maps = [op.outputs[0].shape for op in steps if op.kind == "SOFTMAX"]
                self.assertEqual(maps, [(1, 2, n, 52) for n in (11, 11, 11, 11, 8)] * c.layers)
                self.assertEqual([o.outputs[0].shape[1:] for o in steps if o.kind == "ONE_HOT"],
                                 [(n, 13) for n in (4, 4, 4, 1) for _ in range(2)])
                matrices = {op.outputs[0]: op.inputs[0] for op in steps if op.kind == "DEQUANTIZE"}
                products = [op for op in steps if op.kind == "FULLY_CONNECTED"]
                for key, shape in c.shapes():
                    if len(shape) != 2:
                        continue
                    uses = [op for op in products if matrices.get(op.inputs[1], op.inputs[1]).name == key]
                    self.assertEqual(len({op.inputs[1] for op in uses}), 1, key)
                    if key == qwen_eye.TABLE:
                        sizes = [16, 16, 16, 4]
                    elif "merger" in key:
                        sizes = [4, 4, 4, 1]
                    elif "attn.proj" in key:
                        sizes = [52]
                    else:
                        sizes = [13]*4
                    self.assertEqual([op.inputs[0].shape[1] for op in uses], sizes, key)

    def test_broken_pieces(self):
        c, weights = tower()
        c = selected(replace(c, cells=13, layers=1, deepstack=(0,)), pg.TILES)
        add, concat = Graph.add, Graph.concat

        def bad_mask(g, x, y):
            if g.shapes[x] == [1, 2, 8, 52]:
                y = g.number(0, [1]*4)
            return add(g, x, y)

        def change(shape, axis, drop):
            def wrong(g, parts, along):
                if along == axis and g.shapes[parts[0]] == shape:
                    a, b, *rest = parts
                    parts = [a if drop else b, a, *rest]
                return concat(g, parts, along)
            return wrong

        with patch.dict(pg.MAP_LIMITS, {pg.TILES: 2*52*11}):
            for shape, axis in (([1, 2, 11, 16], 2), ([1, 13, 32], 1), ([1, 16, 32], 1),
                                ([1, 4, 64], 1), ([1, 1, 16, 16], 2)):
                for drop in (False, True):
                    with self.subTest(shape=shape, drop=drop), patch.object(Graph, "concat", change(shape, axis, drop)):
                        path = self.write(c, weights)
                        with self.assertRaisesRegex(Refused, "encoder join order"):
                            check_qwen_eye.verify(c, weights, [path], 1)
            with patch.object(Graph, "add", bad_mask):
                path = self.write(c, weights)
            with self.assertRaisesRegex(Refused, "attention mask"):
                check_qwen_eye.verify(c, weights, [path], 1)

    def test_last_key(self):
        c, weights = eye()
        padding = qwen_graph.padding

        def wrong(g, c, x):
            last = g.add(x, g.constant([0]*(c.cells-1) + [1], [1, c.cells], pg.INT32))
            return padding(g, c, last)

        for forms in ((pg.TILES,), (pg.TILES, MASK)):
            config = selected(c, *forms)
            with patch.object(qwen_graph, "padding", wrong):
                path = self.write(config, weights)
            with self.assertRaisesRegex(Refused, "unused cells"):
                check_qwen_eye.verify(config, weights, [path], 1)

    def test_precision(self):
        base, weights = eye()
        c = selected(replace(base, cells=7, smaller=(4,)), pg.TILES, ACCUM, MANY, *COMMON)
        path = self.write(c, weights)
        self.assertEqual(check_picture_numbers.fit(c, path), c)
        rows = check_picture_numbers.verify(c, weights, path)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all("half_sums" not in r and np.isfinite(r["half"]) for r in rows))
        x = np.zeros((1, c.cells, c.pixels), "f4")
        position = np.array([[(i, 0) for i in range(c.cells)]], "i4")
        trace = Replay()
        trace.run(Model(Source(path)).signature("vision_7"), images=x, positions_xy=position)
        name = "visual.blocks.0.mlp.linear_fc2.weight"
        peaks = [v for k, v in trace.ranges.items() if k.endswith(name + " in0")]
        self.assertEqual(len(peaks), 4)
        self.assertEqual(trace.linear_inputs[name], max(peaks))

    def test_page(self):
        c = page()
        peaks = []
        for form, rows in ((MANY, 391), (pg.TILES, 165), (pg.TINY, 41)):
            config = selected(c, MANY, form)
            estimate = pictures.memory(config)
            measured = walk(header(config))
            self.assertEqual(measured["attention_bytes"], 4*12*6256*rows)
            for key in ("largest_bytes", "expanded_bytes", "attention_bytes"):
                self.assertEqual(estimate[key], measured[key])
            for key in ("stored_bytes", "live_bytes"):
                self.assertLessEqual(measured[key], estimate[key])
                self.assertLess(estimate[key], 1.02*measured[key])
            peaks.append(measured["live_bytes"])
        self.assertLess(peaks[1], peaks[0] - 130_000_000)
        self.assertLess(peaks[2], peaks[1] - 70_000_000)
        for form in (pg.TILES, "picture_parts.few"):
            with self.assertRaisesRegex(Unusable, "Choose either"):
                arguments.picture_forms((pg.TINY, form))

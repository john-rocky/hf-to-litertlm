"""Non-square pictures, tied coordinates and the buffers of each signature."""
from dataclasses import replace
from math import prod
from unittest.mock import patch

import numpy as np

from fast import check_minicpm, check_ocr, minicpm_graph, minicpm_slices, ocr_eye, picture_graph, pictures, pixtral, qwen_graph, read_hf
from fast.container import Source
from fast.errors import Refused
from fast.graph import INT32, OP, tfl
from fast.old_graph import Model
from tests import picture_model, test_minicpm_pictures as mini, test_qwen3_vl
from tests.test_original import Folder
from tests.test_picture_limits import live


class Rasters(Folder):
    def test_long_strip(self):
        from ai_edge_litert.interpreter import Interpreter
        from fast.graph import Model as Builder

        # Nine 32-cell tiles, each cell 56 pixels wide. Run just the horizontal lookup.
        side, width, cells = 56, 9*32*56, 1280
        g = Builder().graph("serving_default")
        extent = g.tensor([1, 1], INT32)
        pos = minicpm_slices.source_pixels(g, extent, width, side, [1, width])
        picture_graph.signed(g, {"cells": extent}, {"pixels": pos})
        runtime = Interpreter(model_content=g.model.serialize(), num_threads=1)
        result = runtime.get_signature_runner()(cells=np.array([[cells]], "i4"))
        expected = np.floor((np.arange(width) + .5)*cells*side/width)
        np.testing.assert_array_equal(result["pixels"][0], expected)

    def test_half_mask_and_marks(self):
        from fast.check_picture_numbers import check_rows
        from fast.picture_numbers import half

        picture_model.checkpoint(self.folder)
        c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 6, 8)
        packed = np.random.default_rng(42).standard_normal((1, 2, 6, c.text), dtype="f4")
        result = dict(mask=np.arange(c.slots)[None] < 6, features=half(packed))
        check_rows(c, packed, result, 2, 2, "two rows")
        result["mask"][0, 5] = False
        with self.assertRaisesRegex(Refused, "mask"):
            check_rows(c, packed, result, 2, 2, "two rows")
        result["mask"][0, 5] = True
        result["features"][0, 0, 2] = result["features"][0, 0, 5]
        with self.assertRaisesRegex(Refused, "marks"):
            check_rows(c, packed, result, 2, 2, "two rows")

    def test_halfway_on_the_canvas(self):
        mini.checkpoint(self.folder)
        c = mini.settings(self.folder, (225,), grid=(2, 2))
        coords = minicpm_slices.layout(c)[1:226, 1:3].reshape(15, 15, 2)
        np.testing.assert_array_equal(coords[7, 7], [14, 14])
        np.testing.assert_array_equal(coords[-1, -1], [29, 29])

    def test_stretched_grid(self):
        from ai_edge_litert.interpreter import Interpreter

        weights, marks = mini.checkpoint(self.folder)
        c = mini.settings(self.folder, (4,), grid=(1, 2))
        data = b"".join(minicpm_graph.encoder(c, weights, marks).graph())
        runtime = Interpreter(model_content=data, num_threads=1)
        encode = runtime.get_signature_runner()
        size = 2*c.patch
        # The input is three cells tall and two wide. The grid wants two by four.
        rgb = np.random.default_rng(42).integers(256, size=(3*size, 2*size, 3), dtype="u1")
        images = np.ones((1, c.slots, c.pixels), "f4")
        places = np.full((1, c.slots, 2), -1, "i4")
        for i, (y, x) in enumerate(np.ndindex(3, 2)):
            tile = rgb[y*size:(y+1)*size, x*size:(x+1)*size]
            images[0, i] = tile.ravel()/127.5 - 1
            places[0, i] = x, y
        got = encode(images=images, positions_xy=places)
        rows = got["features"][got["mask"]]
        stretched = np.repeat(rgb.reshape(-1, 3, 2*size, 3)[:, [0, 2]].reshape(2*size, 2*size, 3), 2, axis=1)
        crops = check_minicpm.crops(c, stretched)
        self.assertEqual([x.shape[:2] for x in crops], [(size, 3*size), (2*size, 2*size), (2*size, 2*size)])
        views = [check_minicpm.reference(c, weights, x, True).reshape(len(x)//size, -1, c.text) for x in crops]
        expected, _, _ = check_minicpm.expected(c, views, marks)
        np.testing.assert_allclose(rows[:, :c.text], expected, atol=1e-5)

    def test_misplaced_overview(self):
        mini.checkpoint(self.folder)
        c = mini.settings(self.folder, (4,), grid=(1, 2))
        rgb = np.zeros((4*c.patch, 8*c.patch, 3), "u1")
        with patch.object(type(c), "views", [(3, 1), (2, 2), (2, 2)]), self.assertRaisesRegex(Refused, "overview size"):
            check_minicpm.crops(c, rgb)

    def test_unused_cells(self):
        weights, marks = mini.checkpoint(self.folder)
        c = mini.settings(self.folder, (6,))

        def leak(images, positions_xy):
            mask = np.arange(c.slots)[None] < 7
            features = np.full((1, c.slots, c.width), images[0, 5, 0], "f4")
            return dict(mask=mask, features=features)

        with self.assertRaisesRegex(Refused, "unused cells"):
            check_minicpm.run(c, weights, marks, None, leak)

    def test_grey_page(self):
        rgb = np.random.default_rng(1).random((27, 18, 3))
        expected = ocr_eye.pad_page(rgb, 16)
        with patch.object(ocr_eye, "cubic", side_effect=AssertionError):
            got = check_ocr.overview(rgb, 16)
        np.testing.assert_allclose(got, expected, atol=1e-12)
        np.testing.assert_equal(got[:, :2], 127/255)
        np.testing.assert_equal(got[:, 13:], 127/255)


class Memory(Folder):
    def check(self, c, data):
        schema = tfl.ModelT.InitFromPackedBuf(data, 0)
        sizes = []
        for signature in schema.signatureDefs:
            sub = schema.subgraphs[signature.subgraphIndex]
            sizes.append(sum(4*prod(sub.tensors[op.outputs[0]].shape) for op in sub.operators
                             if schema.operatorCodes[op.opcodeIndex].builtinCode == OP.DEQUANTIZE))
        estimate = pictures.memory(c)
        self.assertEqual(estimate["expanded_bytes"], sum(sizes))
        self.assertEqual(estimate["estimated_bytes"], sum(sizes) + estimate["live_bytes"] + estimate["stored_bytes"])

    def test_several_sizes(self):
        for bits in (8, 16):
            c, weights = test_qwen3_vl.tower()
            c = replace(c, cells=6, smaller=(1, 4), bits=bits)
            self.check(c, b"".join(qwen_graph.encoder(c, weights).graph()))
            weights, marks = mini.checkpoint(self.folder)
            c = mini.settings(self.folder, (1, 4), bits=bits, grid=(1, 2))
            self.check(c, b"".join(minicpm_graph.encoder(c, weights, marks).graph()))

    def test_pixel_slice(self):
        picture_model.checkpoint(self.folder)
        c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 6, 8, (1, 4))
        data = b"".join(picture_graph.encoder(c, picture_model.pictures(), np.ones((2, c.text), "f4")).graph())
        self.check(c, data)
        model = Model(Source(data))
        count = sum(live(model.signature(key).graph) for key in model.signature_names)
        self.assertAlmostEqual(pictures.memory(c)["live_bytes"], count, delta=count*.03)

"""Half-width picture operators and the notes of accepted files."""
from dataclasses import replace
import json

import numpy as np

from fast import check_picture_numbers as check, check_pictures, check_qwen_eye, pictures, pixtral, qwen_graph, read_hf
from fast.container import Container, Source
from fast.errors import Refused
from fast.old_graph import Model
from fast.picture_numbers import HALF, LIMIT, HalfSums, Replay, half
from tests.picture_model import pictures as random_weights
from tests.test_lighton import lighton
from tests.test_original import Folder, run_model
from tests.test_picture_forms import packed, pix, selected
from tests.test_qwen_pictures import eye, small


class Numbers(Folder):
    def test_channel(self):
        c, weights = eye()
        c = selected(c, HALF)
        weights["visual.patch_embed.proj.bias"][0] = 400
        path = self.folder / "eye"
        path.write_bytes(packed(qwen_graph, c, weights))
        with self.assertRaisesRegex(Refused, "Leave out --form picture_numbers.half.*MUL"):
            check.verify(c, weights, path)
        scaled = check.fit(c, path)
        self.assertEqual(scaled.divisor, 4)
        path.write_bytes(packed(qwen_graph, scaled, weights))
        result = check.verify(scaled, weights, path)
        self.assertEqual(len(result), 5)
        self.assertLess(max(r["peak"] for r in result), LIMIT)
        rows = check_qwen_eye.verify(c, weights, [path], 1)
        self.assertLess(max(r["unexplained"] for r in rows), 1e-5)

    def test_gather_bounds(self):
        from unittest.mock import Mock, patch

        op = Mock(kind="GATHER", option=lambda field: 1)
        x = np.arange(6).reshape(2, 3)
        gather = lambda indices: Replay().apply("lookup", op, x, np.array(indices))
        np.testing.assert_array_equal(gather([2, 0]), x[:, [2, 0]])
        with patch.object(np, "take", side_effect=AssertionError):
            for bad in (-1, 3):
                with self.subTest(index=bad), self.assertRaisesRegex(Refused, "GATHER"):
                    gather([0, bad])

    def test_replay(self):
        from ai_edge_litert.interpreter import Interpreter

        c, weights = eye()
        c = selected(replace(c, cells=6, deepstack=(1,)), HALF, "picture_norm.mean_first", "picture_rotation.shared")
        # Add a second copy of the merger with a joint norm for the four patches.
        for key in list(weights):
            if key.startswith("visual.merger."):
                value = weights[key]
                weights[key.replace("merger.", "deepstack_merger_list.0.")] = np.tile(value, 4) if ".norm." in key else value
        data = packed(qwen_graph, c, weights)
        runtime = Interpreter(model_content=data, num_threads=1)
        runtime.allocate_tensors()
        sig = Model(Source(data)).signature("serving_default")
        images, xy = check_pictures.inputs(c, check_pictures.pixels(c, 2, 2), 2, 2)
        given = dict(images=images, positions_xy=xy)
        wanted = runtime.get_signature_runner()(**given)
        trace = Replay()
        got = trace.run(sig, **given)
        self.assertEqual(len(trace.squares), 2*c.layers+2)
        np.testing.assert_array_equal(got["mask"], wanted["mask"])
        np.testing.assert_allclose(got["features"], wanted["features"], atol=1e-5)

    def test_pixtral_factors(self):
        lighton(self.folder)
        c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 7, 8)
        weights = random_weights()
        marks = np.ones((2, c.text), "f4")
        path, adapter = self.folder / "eye", self.folder / "rows"
        adapter.write_bytes(pix.output_rows(c.cells, c.text, "serving_default"))
        for extra in ([], ["picture_feed_forward.joined", "picture_patches.one_filter", "picture_mask.in_scores"]):
            scaled = replace(selected(c, HALF, *extra), divisor=4, route=2, up_divisor=4)
            path.write_bytes(packed(pix, scaled, weights, marks))
            self.assertEqual(len(check.verify(scaled, weights, path)), 5)
            rows = check_pictures.verify(c, weights, marks, [path, adapter], 1)
            self.assertLess(max(r["unexplained"] for r in rows), 1e-5)

    def test_operator_rounding(self):
        with np.errstate(over="ignore"):
            values = half(np.array([2**-26, 2049, 400**2], "f4"))
        np.testing.assert_array_equal(values, [0, 2048, np.inf])
        a = np.array([[2048., 1., 1.]], "f4")
        b = np.ones((3, 1), "f4")
        self.assertEqual(HalfSums().product("dot", a, b).item(), 2048)
        self.assertEqual(Replay(True).product("dot", a, b).item(), 2050)
        stress = HalfSums()
        self.assertEqual(stress.product("cancel", np.array([[9000, 9000, -9000]], "f4"), b).item(), 9000)
        with self.assertRaisesRegex(Refused, "cancel partial"):
            check.safe(stress, "probe")
        r = Replay()
        x = np.array([[200, 1], [1, 200]], "f4")
        r.product("matrix", x, np.array([[100], [-50]], "f4"))
        self.assertEqual(r.ranges["matrix products"], 20000)
        with self.assertRaisesRegex(Refused, "matrix products"):
            check.safe(r, "probe")
        for value in (LIMIT, np.nan, np.inf):
            r.ranges["matrix products"] = value
            with self.assertRaises(Refused):
                check.safe(r, "probe")

    def test_vectors(self):
        c, _ = eye()
        a = np.ones((3, 2*c.text))
        b = a + .125
        check.errors(c, a, b, b + .25, "probe")
        result = b.copy()
        result[1, c.text:] += .251
        with self.assertRaisesRegex(Refused, "cell 1 vector 1"):
            check.errors(c, a, b, result, "probe")

    def test_written(self):
        for make in (lighton, small):
            make(self.folder)
            path = self.folder / f"{make.__name__}.litertlm"
            report = path.with_suffix(".json")
            args = self.folder, path, "--pictures", "--bits", 8, "--threads", 1, "--context", 256
            sizes = "6" if make is lighton else "2,6"
            status, text = run_model(*args, "--picture-cells", sizes, "--form", HALF, "--json", report)
            self.assertEqual(status, 0, text)
            box = Container(path)
            box.check_hashes()
            notes = {s.model_type: s.items for s in box.sections if s.kind == "TFLiteModel"}
            self.assertEqual(notes[pictures.ENCODER]["prefer_activation_type"], "fp16")
            if make is lighton:
                self.assertEqual(notes[pictures.ADAPTER]["prefer_activation_type"], "fp16")
                self.assertEqual(notes[pictures.ADAPTER]["backend_constraint"], "cpu")
            rows = json.loads(report.read_text())["pictures"]["half"]["checks"]
            self.assertEqual(len(rows), len(sizes.split(","))*5)
            self.assertEqual({r["sample"] for r in rows}, {"small print", "black", "white", "edge", "photo"})

    def test_large_pictures(self):
        lighton(self.folder)
        path = self.folder / "large.litertlm"
        with self.assertRaisesRegex(Refused, "Leave out --form picture_numbers.half.*65 cells"):
            run_model(self.folder, path, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", 65, "--form", HALF)
        self.assertFalse(path.exists())

    def test_refused_file(self):
        # With 16-bit weights this model has very little weight error to spend.
        small(self.folder)
        path = self.folder / "refused.litertlm"
        with self.assertRaisesRegex(Refused, "Leave out --form picture_numbers.half.*from weights"):
            run_model(self.folder, path, "--pictures", "--bits", 8, "--threads", 1, "--context", 256,
                      "--picture-cells", 6, "--picture-bits", 16, "--form", HALF)
        self.assertFalse(path.exists())

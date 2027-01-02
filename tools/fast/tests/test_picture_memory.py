"""Check smaller picture graphs and CPU token lookup on random weights."""
import argparse
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np

from fast import arguments, check_pictures, check_written, picture_graph as pix, pictures, pixtral, read_hf, read_lm
from fast.check_file import File, tables
from fast.check_rounding import compare_with_original
from fast.container import Container, Source
from fast.errors import Refused, Unusable
from fast.old_graph import Model
from fast.picture_numbers import ACCUM, HALF, Replay
from fast.pictures import ADAPTER, CPU_TABLE, ENCODER
from tests.picture_model import pictures as weights
from tests.test_lighton import lighton
from tests.test_original import Folder, run_model
from tests.test_picture_forms import JOIN, MANY, MASK, packed, selected
from tests.test_pictures import png
from tests.test_pixtral_runtime import replies
from tests.test_qwen_pictures import small


class Memory(Folder):
    def setUp(self):
        super().setUp()
        lighton(self.folder)
        self.c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 12, 8)

    def write(self, name, *forms, extra=()):
        path = self.folder / (name + ".litertlm")
        report = path.with_suffix(".json")
        switches = [arg for form in forms for arg in ("--form", form)]
        status, said = run_model(self.folder, path, "--pictures", "--picture-cells", "4,8,12", "--bits", 4,
                                 "--threads", 1, "--context", 448, "--json", report, *switches, *extra)
        self.assertEqual(status, 0, said)
        box = Container(path)
        box.check_hashes()
        for form in forms:
            self.assertIn("--form " + form, box.system["made_with"])
        check = compare_with_original(File(path), self.folder, 1)
        self.assertTrue(check.passed, check.sentence)
        result = json.loads(report.read_text())
        self.assertEqual(set(result["pictures"].get("forms", [])), set(forms))
        return path, result

    def test_table(self):
        original, _ = self.write("original")
        changed, report = self.write("cpu", CPU_TABLE)
        for path, port in ((original, "tokens"), (changed, "embeddings")):
            file = File(path)
            graph = file.decoder
            self.assertEqual(set(graph.ports("decode")[0]) & {"tokens", "embeddings"}, {port})
            self.assertEqual([m.bits for m in tables(file)], [8])
            self.assertEqual(any(graph.name(op) == "EMBEDDING_LOOKUP" for op in graph.subgraph("decode").operators),
                             port == "tokens")
            self.assertIn("embeddings", graph.ports("prefill_128")[0])
        self.assertFalse(report["table_shared"])
        _, shared = self.write("shared", CPU_TABLE, extra=("--table", 4))
        self.assertTrue(shared["table_shared"])
        message = dict(role="user", content=[png(self.folder / "page.png", 100, 30), dict(type="text", text="Read")])
        before, after = replies(original, message), replies(changed, message)
        for size, (length, ids, vectors) in before.items():
            self.assertGreater(len(ids), 1)
            self.assertEqual(after[size][:2], (length, ids))
            self.assertTrue(vectors)
            for name, value in vectors.items():
                np.testing.assert_array_equal(after[size][2][name], value)
        expected = read_lm.read(original).matrices
        self.assertTrue(check_written.compare(changed, expected, cpu_table=True)["same"])
        offset = Container(changed).weights_of("tf_lite_embedder").begin
        with changed.open("r+b") as output:
            output.seek(offset)
            flipped = output.read(1)[0] ^ 1
            output.seek(offset)
            output.write(bytes([flipped]))
        self.assertFalse(check_written.compare(changed, expected, cpu_table=True)["same"])

    def test_tiles(self):
        marks = np.ones((2, self.c.text), "f4")
        original = weights()
        encoder, rows = self.folder / "eye", self.folder / "rows"
        rows.write_bytes(pix.output_rows(self.c.cells, self.c.text, "serving_default"))
        for bits in (8, 16):
            c = replace(self.c, bits=bits)
            for extra in ((), (JOIN, MASK, MANY)):
                tiled = selected(c, pix.TILES, *extra)
                with patch.dict(pix.MAP_LIMITS, {pix.TILES: 4*48*11}):
                    encoder.write_bytes(packed(pix, tiled, original, marks))
                checks = check_pictures.verify(tiled, original, marks, [encoder, rows], 1)
                self.assertLess(max(row["unexplained"] for row in checks), 1e-5)
                graph = Model(Source(encoder.read_bytes())).signature("serving_default").graph
                maps = [op.outputs[0].shape[-2] for op in graph.operators if op.kind == "SOFTMAX"]
                self.assertEqual(maps, [10, 10, 10, 10, 8]*c.layers)
                products = [op for op in graph.operators if op.kind == "FULLY_CONNECTED" and op.inputs[1].shape == (c.hidden, c.inner)]
                self.assertEqual(len(products), 4*c.layers)
                self.assertEqual(len({op.inputs[1] for op in products}), c.layers)
                self.assertTrue(all(op.inputs[0].shape[1] == c.cells for op in products))
                self.assertEqual(pictures.memory(tiled)["matrix_values"], pictures.memory(c)["matrix_values"])

    def test_page(self):
        page = replace(self.c, cells=1564, hidden=768, heads=12, inner=3072, patch=16, text=1024)
        for extra in ((), (JOIN, MASK)):
            before = pictures.memory(selected(page, MANY, *extra))
            after = pictures.memory(selected(page, MANY, pix.TILES, *extra))
            self.assertEqual(before["attention_bytes"], 4*12*391*6256)
            self.assertEqual(after["attention_bytes"], 4*12*165*6256)
            self.assertLessEqual(after["attention_bytes"], 48 << 20)
            self.assertLess(after["live_bytes"], before["live_bytes"])
            self.assertEqual(after["stored_bytes"], before["stored_bytes"])

    def test_combined(self):
        with patch.dict(pix.MAP_LIMITS, {pix.TILES: 4*48*11}):
            path, report = self.write("all", CPU_TABLE, pix.TILES, ACCUM, JOIN, MASK, MANY)
        notes = {s.model_type: s.items for s in Container(path).sections if s.kind == "TFLiteModel"}
        self.assertEqual(notes[ENCODER]["prefer_activation_type"], "fp16_fp32_accum")
        self.assertEqual(notes[ADAPTER]["backend_constraint"], "cpu")
        self.assertNotIn("prefer_activation_type", notes[ADAPTER])
        self.assertNotIn("prefer_activation_type", notes["tf_lite_prefill_decode"])
        checks = report["pictures"]["half"]["checks"]
        self.assertEqual(len(checks), 15)
        self.assertTrue(all("half_sums" not in row and "half" in row for row in checks))
        self.assertEqual(report["pictures"]["parts"][-1]["count"], 5)

    def test_first_tile_sets_range(self):
        c = selected(self.c, pix.TILES)
        g = pix.Model().graph("part")
        x = g.tensor([1, 4*c.cells, c.hidden], name="x")
        prefix = "vision_tower.transformer.layers.0."
        out = pix.feed_forward(g, c, x, prefix)
        pix.signed(g, {"x": x}, {"y": out})
        raw = b"".join(pix.bound([g], c, weights(), 8, pix.pixtral_matrix).graph())
        trace = Replay()
        data = np.zeros(g.shapes[x], "f4")
        data[:, :c.cells] = 1
        trace.run(Model(Source(raw)).signature("part"), x=data)
        self.assertGreater(trace.linear_inputs[prefix + "feed_forward.down_proj.weight"], 0)

    def test_options(self):
        for name in (CPU_TABLE, pix.TILES, ACCUM):
            with self.assertRaises(argparse.ArgumentTypeError):
                arguments.form_name("decode:" + name)
            with self.assertRaisesRegex(Unusable, "need --pictures"):
                run_model(self.folder, self.folder / "none.litertlm", "--bits", 4, "--form", name)
        for pair in ((CPU_TABLE, "decode:input.tokens"), (pix.TILES, "picture_parts.few"), (ACCUM, HALF)):
            with self.assertRaisesRegex(Unusable, "Choose either"):
                arguments.picture_forms(pair)
        small(self.folder)
        for name in (CPU_TABLE, pix.TILES):
            path, _ = self.write(name, name)
            self.assertEqual(read_lm.read(path).config.decode_input, "embeddings" if name == CPU_TABLE else "tokens")
        with self.assertRaisesRegex(Refused, "picture_numbers.half_accum.*from weights"):
            self.write("unsafe", ACCUM, extra=("--picture-bits", 16))
        self.assertFalse((self.folder / "unsafe.litertlm").exists())

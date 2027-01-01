"""Small graphs with a fault confined to one size, shape or position."""
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np

from fast import check_pictures, check_qwen_eye, decoder, picture_graph, pixtral, qwen_graph, read_hf
from fast.check_file import File
from fast.check_limits import Limits
from fast.check_run import Program
from fast.check_short import Beginning, _read_vocabulary, own_scores
from fast.errors import Refused
from fast.graph import BOOL, INT32, OP
from fast.prove_new import prove_graph
from tests.picture_model import checkpoint, pictures, save
from tests.test_original import Folder, run_model
from tests.test_qwen_pictures import VISION, eye, small


def write(path, bound):
    with path.open("wb") as stream:
        stream.writelines(bound.graph())
    return path


class Pictures(Folder):
    def verify(self, c, data):
        path = write(self.folder / "eye", qwen_graph.encoder(c, data))
        return check_qwen_eye.verify(c, data, [path], 1)

    def test_one_weight(self):
        c, data = eye()
        c = replace(c, cells=64, smaller=(40, 48))
        key = "visual.blocks.1.attn.proj.weight"
        data["changed"] = data[key].copy()
        data["changed"][3, 5] = 100
        linear = qwen_graph.linear

        def wrong(g, x, name, width):
            return linear(g, x, "changed" if g.sub.name == "vision_48" and name == key else name, width)

        with patch.object(qwen_graph, "linear", wrong), self.assertRaisesRegex(Refused, "encoder"):
            self.verify(c, data)

    def test_one_shape(self):
        c, data = eye()
        c = replace(c, cells=64, smaller=(40,))
        learned, standing = qwen_graph.learned, qwen_graph.standing

        def row(g, c, x, y, width, height):
            correct = learned(g, c, x, y, width, height)
            lower = learned(g, c, x, g.add(y, qwen_graph.integer(g, 1)), width, height)
            one = g.op(OP.EQUAL, [height, qwen_graph.integer(g, 1)], [1, 1], BOOL)
            return g.select(g.reshape(one, [1, 1, 1]), lower, correct)

        def wide(g, c, x, y, width, height):
            correct = learned(g, c, x, y, width, height)
            order = np.arange(4*c.cells).reshape(-1, 4)[:, [0, 2, 1, 3]].ravel()
            swapped = g.gather(correct, g.integers(order), 1)
            long = g.op(OP.GREATER, [width, qwen_graph.integer(g, 10)], [1, 1], BOOL)
            return g.select(g.reshape(long, [1, 1, 1]), swapped, correct)

        def longer(g, c, x, y, width, height):
            _, places = standing(g, c, x, y, width, height)
            end = g.add(g.multiply(width, height), qwen_graph.integer(g, 1))
            numbers = g.constant(np.arange(c.cells), [1, c.cells], INT32)
            return g.op(OP.LESS, [numbers, end], [1, c.cells], BOOL), places

        def last(g, c, *args):
            mask, places = standing(g, c, *args)
            return mask, [*places[:3], g.add(places[3], places[3])]

        def three(g, c, x, y, width, height):
            mask, places = standing(g, c, x, y, width, height)
            bad = g.cast(g.op(OP.EQUAL, [width, qwen_graph.integer(g, 3)], [1, 1], BOOL))
            return mask, [g.add(places[0], bad), *places[1:]]

        def leak(g, c, x):
            return g.constant(np.zeros(4*c.cells), [1, 1, 1, 4*c.cells])

        for name, fault, message in (("learned", row, "5 by 1 cells at encoder"), ("learned", wide, "11 by 2 cells at encoder"),
                                     ("standing", three, "3 by 2 cells at places"),
                                     ("standing", longer, "mask"), ("standing", last, "places"), ("padding", leak, "unused cells")):
            with self.subTest(fault=fault.__name__), patch.object(qwen_graph, name, fault), self.assertRaisesRegex(Refused, message):
                self.verify(c, data)

    def test_merged_rows(self):
        checkpoint(self.folder)
        c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 24, 8)
        marks = np.ones((2, c.text), "f4")
        data = pictures()
        rows = self.folder / "rows"
        rows.write_bytes(picture_graph.output_rows(c.cells, c.text, "serving_default"))
        linear = picture_graph.linear

        def wrong(g, x, name, width):
            if name == pixtral.MERGE:
                x = g.gather(x, g.integers([1, 0, *range(2, c.slots)]), 1)
            return linear(g, x, name, width)

        with patch.object(picture_graph, "linear", wrong):
            encoder = write(self.folder / "encoder", picture_graph.encoder(c, data, marks))
        with self.assertRaisesRegex(Refused, "projected cells"):
            check_pictures.verify(c, data, marks, [encoder, rows], 1)

    def test_large_pixtral(self):
        checkpoint(self.folder)
        c = replace(pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 24, 8), cells=256)
        data = pictures()
        marks = np.ones((2, c.text), "f4")
        encoder, shape = write(self.folder / "encoder", picture_graph.encoder(c, data, marks)), self.folder / "rows"
        shape.write_bytes(picture_graph.output_rows(c.cells, c.text, "serving_default"))
        rows = check_pictures.verify(c, data, marks, [encoder, shape], 1)
        self.assertLess(max(r["unexplained"] for r in rows), 1e-5)
        image = check_pictures.pixels(c, 16, 16)
        exact = check_pictures.reference(c, data, image, False)
        measured = check_pictures.measured(c, data, image, None, check_pictures.reference)
        self.assertLess(check_pictures.error(measured, exact), 1e-5)

    def test_large_picture(self):
        c, data = eye(VISION | dict(depth=1))
        c = replace(c, cells=1000, smaller=(40,))
        checks = self.verify(c, data)
        self.assertEqual(len(checks), 12)
        full = next(r for r in checks if r["tokens"] == 1000)
        self.assertLess(full["unexplained"], 1e-5)
        image = check_pictures.pixels(c, 25, 40)
        exact = check_qwen_eye.reference(c, data, image, False)
        measured = check_pictures.measured(c, data, image, None, check_qwen_eye.reference)
        self.assertLess(check_pictures.error(measured, exact), 1e-5)

        def overflow(*args, single=False):
            if single:
                return np.square(np.array([1e30], "f4"))
            return exact

        self.assertIs(check_pictures.measured(c, data, image, None, overflow), exact)


class Prompts(Folder):
    def test_one_length(self):
        from tests.test_late import BASE, weights

        c = replace(BASE, cache=256)
        first = decoder.Call.first_places

        def wrong(call, written):
            k, v = first(call, written)
            if call.t == 32:
                k = call.g.add(k, call.g.integers([0, 0, 1, 0]))
            return k, v

        with patch.object(decoder.Call, "first_places", wrong):
            graph = decoder.write_graph(c, "max", (16, 32, 64))
        with self.assertRaisesRegex(Refused, "prefill_32"):
            prove_graph(graph, c, weights(c))

    def test_first_attention(self):
        cfg, data = small(self.folder)
        cfg["text_config"]["num_hidden_layers"] += 1
        cfg["text_config"]["layer_types"].append("full_attention")
        data.update({k.replace("layers.3.", "layers.4."): v for k, v in data.items() if "layers.3." in k})
        (self.folder / "config.json").write_text(json.dumps(cfg))
        save(self.folder, data)
        path = self.folder / "example.litertlm"
        code, text = run_model(self.folder, path, "--pictures", "--bits", 8, "--threads", 1, "--context", 256,
                               "--picture-cells", 12, "--prompt-lengths", "64,16")
        self.assertEqual(code, 0, text)
        graph = File(path).decoder
        program = Beginning(graph, "prefill_64")
        decode = Program(graph, "decode")
        rows = cfg["text_config"]["vocab_size"]
        expected = own_scores(program, np.arange(rows), 1)
        limits = Limits(None, decode)
        bound = _read_vocabulary(program, rows, limits, 1, alone=True)
        self.assertLess(bound, expected.min())
        self.assertFalse(limits.faults)
        # The zero row must turn no head. Change only that row.
        table = next(p.matrix for group in program.products.values() for p in group if p.table)
        with patch.object(table, "codes", table.codes.copy()):
            table.codes[0].view("f4")[:] = 1e4
            limits = Limits(None, decode)
            self.assertIsNone(_read_vocabulary(program, rows, limits, 1, alone=True))
            self.assertTrue(limits.faults)
        # Large gains put genuine scores below the cut. Check the exact count too.
        split = next(o for o in program.sub.operators if graph.name(o) == "odml.qkv_norm_rope")
        for i in split.inputs[2:4]:
            tensor = program.sub.tensors[i]
            graph.model.buffers[tensor.buffer].data = (graph.constant(tensor) * 1000).view("u1")
        program = Beginning(graph, "prefill_64")
        expected = own_scores(program, np.arange(rows), 1)
        limits = Limits(None, decode)
        self.assertIsNone(_read_vocabulary(program, rows, limits, 1, alone=True))
        self.assertTrue(limits.faults)
        for fault in limits.faults.values():
            self.assertEqual(fault["entries"], int((expected < fault["limit"] + 25).sum()))
            self.assertEqual(fault["token"], int(expected.argmin()))

        # Leave just one bad word, beyond every row of the first batch.
        helper, = [g for g in graph.file.helpers if any("embeddings" in g.ports(n)[1] for n in g.signatures)]
        embedding, = [m for m in helper.matrices.values() if m.rows == rows]
        last = np.zeros_like(embedding.codes)
        last[-1] = embedding.codes[expected.argmin()]
        with patch.object(embedding, "codes", last):
            full, checked = Limits(None, decode), Limits(None, decode)
            _read_vocabulary(program, rows, full, 1)
            self.assertIsNone(_read_vocabulary(program, rows, checked, 1, alone=True))
            self.assertTrue(full.faults)
            self.assertEqual(full.faults, checked.faults)
            for fault in checked.faults.values():
                self.assertEqual((fault["entries"], fault["token"]), (1, rows - 1))

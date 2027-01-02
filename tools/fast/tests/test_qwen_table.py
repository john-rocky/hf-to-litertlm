"""Word rows and reply positions after two pictures."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_written, decoder, embedder, places, read_lm
from fast.arguments import CPU_TABLE
from fast.check_file import File, tables
from fast.check_rounding import compare_with_original
from fast.check_run import look_up
from fast.errors import Refused
from fast.old_graph import Tensor
from fast.picture_graph import TILES
from fast.picture_numbers import ACCUM
from fast.pictures import ENCODER
from fast.prove_new import prove_graph
from tests import test_qwen_pictures, test_qwen3_vl
from tests.test_original import Folder, run_model
from tests.test_pictures import png
from tests.test_pixtral_runtime import replies
from tests.test_writer import random_weights


class Table(Folder):
    def write(self, name, *forms, bits=8):
        path = self.folder / (name + ".litertlm")
        flags = [arg for form in forms for arg in ("--form", form)]
        status, said = run_model(self.folder, path, "--pictures", "--picture-cells", "4,8,12", "--bits", 4, "--table", bits,
                                 "--output-bits", 4, "--threads", 1, "--context", 256, "--prompt-lengths", "16", *flags)
        self.assertEqual(status, 0, said)
        return path

    def compare(self, padding, bits, *forms):
        # Both files ask for the same floats, so both keep the matrices of the pictures in the graph. A CPU computes those outside another way.
        base = self.write("tokens", *(f for f in forms if f == ACCUM), bits=bits)
        path = self.write("cpu", CPU_TABLE, TILES, *forms, bits=bits)
        file = File(path)
        result = compare_with_original(file, self.folder, 1)
        self.assertTrue(result.passed, result.sentence)
        self.assertEqual([m.bits for m in tables(file)], [bits])
        old = read_lm.read(base)
        new = read_lm.read(path)
        if ACCUM in forms:
            notes = {s.model_type: s.items for s in new.container.sections if s.kind == "TFLiteModel"}
            self.assertEqual(notes[ENCODER]["prefer_activation_type"], "fp16_fp32_accum")
            self.assertNotIn("prefer_activation_type", notes["tf_lite_prefill_decode"])
        self.assertEqual(new.config, replace(old.config, decode_input="embeddings"))
        self.assertIsNone(new.front)
        self.assertNotIn("embed", new.matrices)
        self.assertLess(new.prove(), 1.e-10)
        width = new.config.hidden + padding
        for name in new.model.signature_names:
            inputs = new.model.signature(name).inputs
            self.assertNotIn("tokens", inputs)
            self.assertEqual(inputs["embeddings"].shape[-1], width)
        self.assertFalse(any(o.kind == "EMBEDDING_LOOKUP" for o in new.decode.graph.operators))
        table = embedder.table_of(new.container, new.config, padding=padding)
        self.assertEqual(table.at == new.matrices["head"].at, bits == 4)
        self.assertTrue(check_written.compare(path, old.matrices, cpu_table=True)["same"])
        a, b = png(self.folder / "a.png", 48, 32), png(self.folder / "b.png", 32, 48)
        message = dict(role="user", content=[a, dict(type="text", text="and"), b, dict(type="text", text="Read")])
        before, after = replies(base, message), replies(path, message)
        for size, (length, ids, vectors) in before.items():
            self.assertGreater(len(ids), 1)
            self.assertEqual(after[size][:2], (length, ids))
            self.assertTrue(vectors)
            captured = after[size][2]
            self.assertEqual({key for key in captured if key.startswith("prefill")}, vectors.keys())
            steps = sorted((key for key in captured if key.startswith("decode")), key=lambda key: int(key.split("_")[-1].split(".")[0]))
            reply = np.stack([captured[key] for key in steps])
            self.assertFalse(reply[:, -padding:].any())
            expected = look_up(tables(file)[0], np.array(ids[:-1]))
            np.testing.assert_allclose(reply[-len(expected):, :-padding], expected, atol=1e-7)
            for key, rows in vectors.items():
                got = after[size][2][key]
                np.testing.assert_array_equal(got.reshape(-1, width)[:, -4:], rows.reshape(-1, width)[:, -4:])
                np.testing.assert_allclose(got, rows, atol=2e-6, rtol=2e-5)

        original = Tensor.values

        def bad(t):
            values = original(t)
            if values.shape == (1, padding):
                values = values.copy()
                values[0, -1] = 1
            return values

        with patch.object(Tensor, "values", bad):
            self.assertIn("zeros", check_written.compare(path, old.matrices, cpu_table=True)["after"]["why"])
        with path.open("r+b") as output:
            output.seek(table.at)
            flipped = output.read(1)[0] ^ 1
            output.seek(table.at)
            output.write(bytes([flipped]))
        self.assertFalse(check_written.compare(path, old.matrices, cpu_table=True)["same"])

    def test_positions(self):
        test_qwen_pictures.small(self.folder)
        self.compare(4, 8, ACCUM, "picture_parts.many")

    def test_deepstack(self):
        test_qwen3_vl.small(self.folder)
        self.compare(196, 4)

    def test_proof_rejects_lost_reply_offset(self):
        from fast.record import Config
        from tests.test_moe_layer import SIZES
        c = Config(**SIZES, prefill_input="embeddings", decode_input="embeddings", places=(6, 5, 5))
        begin = places.begin

        def shifted(call, x):
            h = begin(call, x)
            if call.decode:
                call.positions = call.g.reshape(call.input_pos, [1, 1])
            return h

        for stack in ((), (0, 1, 2)):
            config = replace(c, vectors_between=stack)
            graph = decoder.write_graph(config, "published", [16])
            self.assertLess(prove_graph(graph, config, random_weights(config)), 1.e-10)
            with patch.object(places, "begin", shifted):
                wrong = decoder.write_graph(config, "published", [16])
            with self.assertRaises(Refused):
                prove_graph(wrong, config, random_weights(config))

"""products.fp16 together with the switches that shorten the work for one token of a block schedule."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import test_gpu_steps as steps
import test_nemotron_experts as fixture
from test_original import Folder
from fast import half_products, read_lm
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.check_half import for_cpu
from fast.check_logits import Question, Text, ask
from fast.check_run import Program

HALF = "products.fp16"
CPU = "--threads", "1", "--no-gpu"


def answers(file):
    tokens, found = np.random.default_rng(9).integers(0, 128, 64), {}
    for name in file.decoder.signatures:
        program = Program(file.decoder, name)
        q = Question(program, 0, program.count)
        ask([q], Text(tokens), 1, on_cache=lambda *a: None)
        found[name] = q.answers.get("logits")
    return found


def products(file):
    graph, found = file.decoder, {}
    sub = graph.subgraph("decode")
    for op in sub.operators:
        if graph.name(op) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
            m = graph.matrix(sub, op)
            found[m.label] = m.bits, m.codes.tobytes(), None if m.scales is None else m.scales.tobytes()
    return found


class Together(Folder):
    def test_proofs(self):
        for k, pieces, bits in ((3, 1, 4), (6, 2, 4), (6, 4, 8)):
            with self.subTest(k=k, pieces=pieces, bits=bits):
                c, form = steps.choose(steps.config(k, pieces, bits), (*steps.ALL, HALF))
                self.assertEqual({form[x]["products"] for x in ("prompt", "decode")}, {"fp16"})
                self.assertEqual((form["decode"]["steps"], form["decode"]["experts"]), ("short", "with_dense"))
                form["prompt"]["end"] = "logits"
                gap = fixture.proof(c, form, steps.LENS)
                self.assertGreater(gap, 1e-5)
                self.assertLess(gap, half_products.LIMIT)

    def test_plain(self):
        """The file has the shared part inside its experts, and a checkpoint does not say so. The range is that of the products of the file."""
        command = fixture.Models.command
        steps.make(self.folder, 3, 1, "EM*E")
        path = self.folder / "plain.litertlm"
        flags = [word for name in (*steps.ALL, HALF) for word in ("--form", name)]
        log = command(self, "model", self.folder, path, "--bits", "8", "--context", "256", *CPU, *flags)
        again = command(self, "test", self.folder, path, *CPU)
        ranges = [next(x for x in text.splitlines() if x.startswith("range")) for text in (log, again)]
        self.assertEqual(*ranges)
        self.assertIn("routed down", ranges[0])
        self.assertNotIn("shared", ranges[0])

    def test_files(self):
        """The products in 16 bits change the casts alone: the same weights, and on a CPU the same scores to the last bit."""
        command = fixture.Models.command
        steps.make(self.folder, 6, 2, "EM*EM-E")
        flags = [word for name in steps.ALL for word in ("--form", name)]
        text = "--rounding", "text", "--text", self.folder / "text.json", "--scales", "row"
        files, logs = [], []
        for name, more in (("full", ()), ("half", ("--form", HALF))):
            path = self.folder / f"{name}.litertlm"
            logs.append(command(self, "model", self.folder, path, "--bits", "4", "--context", "256", *CPU, *flags, *more, *text))
            files.append(path)
        for line in ("products  ok", "texts     ok", "answers   ok", "range     ok"):
            self.assertIn(line, logs[1])
        full, half = map(File, files)
        self.assertEqual((full.half_products, half.half_products), (False, True))
        self.assertEqual(products(full), products(half))
        half = for_cpu(half)
        one, other = (tables_by_layer(x.decoder, "decode") for x in (full, half))
        for layer, tables in one.items():
            for key, table in tables.items():
                for field in ("codes", "scales"):
                    np.testing.assert_array_equal(getattr(table, field), getattr(other[layer][key], field))
        a, b = answers(full), answers(half)
        self.assertEqual(a.keys(), b.keys())
        for name in a:
            if a[name] is not None:
                np.testing.assert_array_equal(a[name], b[name])
        self.assertIn(HALF, command(self, "look", files[1]))
        self.assertIn("range     ok", command(self, "test", self.folder, files[1], *CPU))
        new = self.folder / "copy.litertlm"
        command(self, "file", files[1], new, "--form", "decode:attention.two_products", *CPU)
        self.assertTrue(File(new).half_products)
        self.assertEqual(read_lm.read(new).config.mixture.inside, 2)


if __name__ == "__main__":
    unittest.main()

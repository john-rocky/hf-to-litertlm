"""Round-trip both dense gates and check their interaction with the three expert switches."""
import json
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import numpy as np

from fast import awake, forms, model, read_hf
from fast.check_file import File
from fast.check_logits import Comparison, Question, Text, _keep_rows, ask
from fast.check_rounding import compare_with_original
from fast.check_run import Program
from fast.check_weights import compare_weights
from fast.decoder import Call
from fast.errors import Refused
from fast.graph import OP
from fast.parts import forms_of
from fast.plans import plan_for
from fast.read_lm import read
from tests import choice_model, test_expert_weights as weights
from tests.test_expert_checks import graph_lines
from tests.test_original import Folder, run_model

ONE, FOUR = "gate.one_row", "gate.four_rows"
RANK, JOIN, DENSE = "experts.by_rank", "router.with_gate", "experts.with_dense"


def scores(file):
    text = Text(np.arange(25) + 3)
    prompt, decode = (Program(file.decoder, n) for n in ("prefill_16", "decode"))
    result = []
    for start in [0, *range(16, len(text.tokens))]:
        p = decode if start else prompt
        q = Question(p, start, p.count, writes=True)
        ask([q], text, 1, lambda q, name, before, after: _keep_rows(q, name, after, text))
        if "logits" in q.answers:
            result.append(q.answers["logits"])
    return np.stack(result)


def late_gate(call, x, prefix):
    g = call.g
    score = g.linear(x, g.weight(prefix + "shared_gate", [4, call.c.hidden]))
    return g.slice(g.each(OP.LOGISTIC, score), [0, 0, 0], [1, call.t, 1])


class Gate(Folder):
    def setUp(self):
        super().setUp()
        with patch.object(weights, "N", 16), patch.object(weights, "K", 8):
            weights.checkpoint(self.folder, f=32, s=32)

    def make(self, tag, *switches, cache=128):
        path = self.folder / (tag + ".litertlm")
        args = [x for name in switches for x in ("--form", name)]
        code, text = run_model(self.folder, path, "--threads", 1, "--bits", 4, "--context", cache, *args)
        self.assertEqual(code, 0, text)
        file = File(path)
        self.assertIsNone(file.activation_note)
        line = compare_with_original(file, self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        return file

    def test_default(self):
        c = choice_model.config()
        for switches, expected in (([], "four_rows"), ([ONE], "one_row"), ([FOUR, JOIN], None)):
            for parts in forms.choose(c, "", 4, switches=switches)[0].values():
                self.assertEqual(parts.get("gate"), expected)
        for parts in forms.choose(replace(c, gated_shared=()), "", 4)[0].values():
            self.assertNotIn("gate", parts)
        with self.assertRaises(ValueError):
            forms_of({"decode": {"gate": "four_rows"}})
        with self.assertRaises(forms.LedgerError):
            forms.choose(c, "", 4, switches=["prompt:" + ONE])

    def test_pairs(self):
        for inside in (False, True):
            tag = str(inside)
            with self.subTest(inside=inside):
                switches = [DENSE] * inside
                one = self.make("old" + tag, ONE, *switches)
                four = self.make("new" + tag, *switches)
                self.assertTrue(compare_weights(one, four, 1).passed)
                np.testing.assert_allclose(scores(one), scores(four), rtol=2e-5, atol=2e-6)
                for name, line in graph_lines(four.path, read_hf.read_model(self.folder, 128)):
                    self.assertTrue(line.passed, (name, line.sentence))
                for line in Comparison(one, four, 1).run():
                    self.assertTrue(line.passed, line.sentence)
                self.rewrite(one, four, tag)

    def rewrite(self, one, four, tag):
        plan = plan_for(str(one.path))
        path = self.folder / ("copy" + tag + ".litertlm")
        self.assertEqual(plan.form["decode"]["gate"], "four_rows")
        plan.write(path)
        self.assertTrue(plan.compare(path)["same"])
        self.assertTrue(compare_weights(one, File(path), 1).passed)
        before, after = plan.old.matrices, read(path).matrices
        self.assertEqual(before.keys(), after.keys())
        for name, old in before.items():
            new = after[name]
            for attr in ("codes", "scales"):
                self.assertEqual(bytes(getattr(old, attr)(0, old.shape[0])), bytes(getattr(new, attr)(0, new.shape[0])), name)
            if name.endswith(".shared_gate"):
                self.assertEqual(old.tensor.shape, (1, 64))
                self.assertEqual(new.tensor.shape, (4, 64))
                self.assertFalse(new.tensor.values()[1:].any())
        self.assertTrue(compare_weights(four, File(path), 1).passed)
        back = plan_for(str(path), [ONE])
        again = self.folder / ("back" + tag + ".litertlm")
        back.write(again)
        self.assertTrue(back.compare(again)["same"])
        self.assertEqual(read(again).matrices["0.shared_gate"].tensor.shape[0], 1)

    def test_join(self):
        # Fit a chain in a small checkpoint without changing the graph's prompt threshold.
        with patch.object(awake, "EVERY", 2), patch.object(forms, "expert_bytes", return_value=40 << 30), patch.object(model, "LENGTHS", (512, 16, 1)):
            author = read_hf.read_model(self.folder, 640)
            for inside in (False, True):
                with self.subTest(inside=inside):
                    switches = [RANK, JOIN, "experts.awake", FOUR] + [DENSE] * inside
                    file = self.make(f"joined-{inside}", *switches, cache=640)
                    self.assertTrue(dict(file.decoder.awake_lines())["awake"].passed)
                    old = read(file.path)
                    self.assertGreater(old.config.expert_bytes, 0)
                    self.assertEqual(old.config.gated_shared, old.config.expert_layers)
                    for part in old.experts.parts["decode"].values():
                        self.assertTrue(part.choice.by_rank and part.with_gate)
                        self.assertEqual(part.inside, int(inside))
                    self.assertFalse(any(n.endswith(".shared_gate") for n in old.matrices))
                    for name, line in graph_lines(file.path, author):
                        self.assertTrue(line.passed, (name, line.sentence))

    def test_late(self):
        for inside in (False, True):
            with self.subTest(inside=inside), patch.object(Call, "dense_gate", late_gate):
                file = self.make("late" + str(inside), *([DENSE] * inside))
            plan = plan_for(str(file.path), [ONE, RANK])
            new = self.folder / f"early{inside}.litertlm"
            plan.write(new)
            self.assertTrue(plan.compare(new)["same"])
            self.assertTrue(compare_weights(file, File(new), 1).passed)

    def test_faults(self):
        for inside in (False, True):
            with self.subTest(inside=inside):
                self.faults(self.make("right" + str(inside), *([DENSE] * inside)))

    def faults(self, file):
        old = read(file.path)
        for fault in ("row one", "nonzero", "second score", "another layer"):
            with self.subTest(fault=fault):
                data = bytearray(file.path.read_bytes())
                a, b = (np.frombuffer(data, "<f4", 4 * 64, old.matrices[f"{i}.shared_gate"].at).reshape(4, 64) for i in range(2))
                if fault == "row one":
                    a[[0, 1]] = a[[1, 0]]
                elif fault == "nonzero":
                    a[3, 17] = 1
                elif fault == "second score":
                    fc = old.roles.steps["0.shared_gate"]
                    cut, = old.roles.flow.readers[fc.outputs[0]]
                    at = cut.operator.inputs[1].place[0]
                    np.frombuffer(data, "<i4", 3, at)[2] = 1
                else:
                    a[:] = b
                bad = self.folder / (fault + ".litertlm")
                bad.write_bytes(data)
                if fault != "another layer":
                    with self.assertRaisesRegex(Refused, "dense gate"):
                        read(bad)
                    with self.assertRaisesRegex(Refused, "dense gate"):
                        plan_for(str(bad))
                for line in compare_with_original(File(bad), self.folder, 1), compare_weights(file, File(bad), 1):
                    print(fault, "weights", line.sentence, flush=True)
                    self.assertFalse(line.passed)

    def test_commands(self):
        arguments = run_path(str(Path(__file__).parents[1] / "fast.py"))["arguments"]

        def command(*args):
            with patch.object(sys, "argv", ["fast.py", *map(str, args)]):
                a = arguments().parse_args()
            with redirect_stdout(StringIO()) as text:
                self.assertEqual(a.run(a), 0, text.getvalue())
            return text.getvalue()

        one, four = (self.folder / f"{n}.litertlm" for n in ("one", "four"))
        choice_model.write(self.folder, choice_model.config(), {one.name: [ONE]})
        command("file", one, four, "--no-test", "--no-gpu")
        self.assertIn(FOUR, command("look", four))
        command("file", four, self.folder / "again.litertlm", "--form", ONE, "--no-gpu", "--no-test")
        command("test", one, four, "--no-gpu", "--threads", 1)
        pieces = self.folder / "pieces.json"
        pieces.write_text(json.dumps([dict(id=str(i), kind="en", given=f"Number {i}", rest=" is next") for i in range(20)]))
        for path in one, four:
            command("read", path, pieces, path.with_suffix(".json"), "--cpu", "--threads", 1)
        command("compare", one.with_suffix(".json"), four.with_suffix(".json"))

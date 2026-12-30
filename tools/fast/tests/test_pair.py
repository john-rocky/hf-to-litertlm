"""The command `test` for files that were edited in place: it finds out by itself which edit it was, passes the right file and refuses a wrong
one. Small random models, no download; about a minute and a half.

    python -m unittest tests.test_pair        or        python tests/test_pair.py"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import scale, write_sections  # noqa: E402
from test_linear import HIDDEN, SpelledOut  # noqa: E402

from fast import check, inplace, linear, precision  # noqa: E402
from fast.check_file import Line  # noqa: E402
from fast.check_pair import edited_pair  # noqa: E402
from fast.check_stopped import NotFinished  # noqa: E402
from fast.container import Container  # noqa: E402

BLOCK = "linear_attention.block"
HAS_LIBRARIES = all(importlib.util.find_spec(name) for name in ("ai_edge_litert", "litert_lm"))


@unittest.skipUnless(HAS_LIBRARIES, "needs litert-lm and ai-edge-litert")
class Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.at = Path(folder.name)
        cls.old, cls.plain = cls.at / "old.litertlm", cls.at / "plain.litertlm"
        with mock.patch.object(tiny_file, "_Decoder", SpelledOut):
            tiny_file.write_tiny_file(cls.old, hidden=HIDDEN, cache=2048, prompts=(256, 16))
        tiny_file.write_tiny_file(cls.plain, cache=2048, prompts=(256, 16))

    def edited(self, name, forms=(), wrong=None, old=None):
        """The new file with the edits that `forms` names, written without its proof where something is wrong with it."""
        edits = [e._replace(change=wrong) if wrong and e is inplace.EDITS[0] else e for e in inplace.EDITS]
        new = self.at / f"{name}.litertlm"
        prove = mock.patch.object(inplace.Plan, "_prove", lambda *_: None) if wrong else mock.patch.dict({}, {})
        with prove, mock.patch.object(inplace, "EDITS", edits):
            plan = inplace.Plan(Container(old or self.old), forms, without={BLOCK})
            write_sections(new, plan.sections, plan.container.system)
        return new

    def test_right_ones(self):
        for name, forms in (("end", ()), ("both", (BLOCK,))):
            with self.subTest(name):
                report = check.test_report(self.old, self.edited(name, forms), threads=2, tell=lambda line: None, no_gpu=True)
                self.assertEqual((report["exit"], report["passed"]), (check.PASSED, True), report["verdict"])
                numbers, opens, states, answers = report["checks"]
                self.assertEqual([line["name"] for line in report["checks"]], ["numbers", "opens", "states", "answers"])
                self.assertIsNone(opens["passed"])
                self.assertEqual([edit["name"] for edit in numbers["edits"]], ["prompt_end", "linear_block"][: 1 + len(forms)])
                self.assertIsNone(states["passed"])  # ai-edge-litert does not have gated_delta_update
                self.assertEqual("a CPU ran the plain operators inside odml.gated_delta_block" in answers["sentence"], bool(forms))
                self.assertIn("No GPU has run this file", report["verdict"])

    def test_nothing_was_edited(self):
        """The first layer keeps no keys and values, and neither file is an edited copy of the other: a sentence, and no fault of the tool."""
        both = self.edited("both", (BLOCK,))
        report = check.test_report(both, both, threads=2, tell=lambda line: None, no_gpu=True)
        self.assertEqual((report["exit"], report["checks"]), (check.UNSUPPORTED, []), report["verdict"])
        self.assertRegex(report["verdict"], "^Not tested: .*not all of its layers work with a cache of keys and values.*beside the one that it was edited from")

    def test_wrong_ones(self):
        """One scale in one graph, which no question would show; and a file that is another model."""
        for name, forms in (("end", ()), ("both", (BLOCK,))):
            with self.subTest(name):
                new = self.edited(f"{name}.wrong", forms, scale("prefill_16", b"0.v"))
                report = check.test_report(self.old, new, threads=2, tell=lambda line: None, no_gpu=True)
                self.assertEqual((report["exit"], [line["name"] for line in report["checks"]]), (check.FAILED, ["numbers"]))
                self.assertRegex(report["checks"][0]["sentence"], "not the old one.*Now: keep the old file")
        other = self.at / "other.litertlm"
        with mock.patch.object(tiny_file, "_Decoder", SpelledOut):
            tiny_file.write_tiny_file(other, seed=1, hidden=HIDDEN, cache=2048, prompts=(256, 16))
        self.assertEqual(check.test_report(other, self.edited("end"), threads=2, tell=lambda line: None, no_gpu=True)["exit"], check.FAILED)

    def test_a_kernel_that_computes_something_else(self):
        """Another number in the operator that a GPU gets: a CPU never reads it, so all answers are the same."""
        change = inplace.EDITS[1].change

        def wrong(model, claims):
            result = change(model, claims)
            for g in model.subgraphs:
                for op in g.operators:
                    if getattr(op.builtinOptions2, "name", b"") == linear.NAME.encode():
                        op.inputs[2], op.inputs[3] = op.inputs[3], op.inputs[2]
            return result

        edits = [inplace.EDITS[0], inplace.EDITS[1]._replace(change=wrong)]
        with mock.patch.object(inplace, "EDITS", edits), mock.patch.object(inplace.Plan, "_prove", lambda *_: None):
            plan = inplace.plan_edits(Container(self.old), (BLOCK,))
            write_sections(new := self.at / "kernel.litertlm", plan.sections, plan.container.system)
        report = check.test_report(self.old, new, threads=2, tell=lambda line: None, no_gpu=True)
        self.assertEqual((report["exit"], [line["name"] for line in report["checks"]]), (check.FAILED, ["numbers"]), report["verdict"])

    def test_a_run_that_was_stopped(self):
        """Neither on a CPU nor on a GPU does it make the new file a wrong one."""
        new, right = self.edited("end"), {"states": {"what": "same", "passed": True}, "answers": {"what": "same", "passed": True}}
        cases = (NotFinished("why"), None, "answers", "start the test again"), (right, NotFinished("why"), "gpu", "start the test again"), (right, NotFinished("why", False), "gpu", "a CPU found no fault")
        for on_cpu, on_gpu, name, words in cases:
            with self.subTest(name=name, words=words), mock.patch.object(inplace.Plan, "run", side_effect=[on_cpu]), mock.patch.object(inplace.Plan, "run_on_gpu", side_effect=[on_gpu]):
                report = check.test_report(self.old, new, gpu=True, threads=2, tell=lambda line: None)
                self.assertEqual((report["exit"], report["finished"], report["checks"][-1]["name"]), (check.FAILED, False, name), report["verdict"])
                self.assertRegex(report["verdict"], f"^Not finished.*{words}")

    def test_what_only_a_gpu_shows(self):
        """16 bits instead of 32: a CPU passes both, so the test is not finished without a GPU."""
        with mock.patch.object(precision, "why_not", lambda *_, **__: None):
            old = self.at / "wide.litertlm"
            sections = [(s.number, {k: v for k, v in s.items.items() if k != "sha256"} | ({precision.NOTE: "fp32"} if s.kind == "TFLiteModel" else {}), Container(self.old).data(s)) for s in Container(self.old).sections]
            write_sections(old, sections, Container(self.old).system)
            new = self.edited("half", (precision.FORM,), old=old)
            report = check.test_report(old, new, threads=2, tell=lambda line: None, no_gpu=True)
            self.assertEqual((report["exit"], [line["name"] for line in report["checks"]]), (check.FAILED, ["numbers", "opens", "states", "answers"]))
            self.assertTrue(report["verdict"].startswith("Not finished: CPU checks cannot verify this edit on a GPU"))
            gpu = {"gpu": True, "adapter": {"name": "a GPU", "software": False}}
            for passed, real, code, words in ((True, True, check.PASSED, "on the GPU of this machine (a GPU)"), (False, True, check.FAILED, 'by the line "gpu"'), (True, False, check.FAILED, "Not finished")):
                with self.subTest(passed=passed, real=real), mock.patch("fast.check_answers.compare_answers", lambda *_: Line(passed, "said so", gpu | {"gpu": real})):
                    report = check.test_report(old, new, gpu=True, threads=2, tell=lambda line: None)
                    self.assertEqual((report["exit"], report["checks"][-1]["name"]), (code, "gpu"), report["verdict"])
                    self.assertIn(words, report["verdict"])

    def test_others_go_their_own_way(self):
        """A plain model that was written anew, or is the same file: matrix by matrix, as before."""
        for new in (self.plain, self.old):
            self.assertIsNone(edited_pair(self.plain, new))
        self.assertIsNone(edited_pair(self.edited("end"), self.edited("end")))  # nothing left to edit


if __name__ == "__main__":
    unittest.main()

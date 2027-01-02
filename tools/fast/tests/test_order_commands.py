"""Ordering is optional and follows other changes to the decoder."""
import json
from unittest.mock import patch

from fast import model
from fast.container import Container
from fast.order_file import tables
from fast.order_check import compare
from tests.test_file import fast
from tests.test_original import Folder, run_model, write_original
from tests.tiny_file import write_tiny_file


def graph(path):
    c = Container(path)
    section = next(s for s in c.sections if s.kind == "TFLiteModel" and "decode" in s.model_type)
    return tables(c.source, section.begin, section.end - section.begin)


class Commands(Folder):
    def setUp(self):
        super().setUp()
        self.a, self.b, self.c = (self.folder / (name + ".litertlm") for name in "abc")

    def command(self, *args):
        code, text = fast(*args)
        self.assertEqual(code, 0, text)
        return text

    def rewrite(self, *options):
        old = self.a
        report = self.folder / "result.json"
        self.command("file", old, self.b, *options, "--no-test", "--threads", 2)
        text = self.command("file", old, self.c, "--form", "order", *options, "--json", report, "--no-test", "--threads", 2)
        data = json.loads(report.read_text())
        self.assertTrue(data["same_weights"]["same"])
        before, after = data["steps"]["decode"]
        self.assertIn(f"decode {before} -> {after}", text)
        self.assertTrue(compare(graph(self.b), graph(self.c)))

    def test_experts(self):
        write_original(self.folder, "qwen3_moe", num_experts_per_tok=8)
        with patch.object(model, "check_template", return_value=("", True, None)):
            run_model(self.folder, self.a, "--context", 84, "--bits", 4, "--threads", 2)
        self.rewrite("--form", "experts.by_rank")
        plan = json.loads(self.command("look", self.a, "--form", "order", "--form", "experts.by_rank", "--json"))
        self.assertIn("warnings", plan)
        self.assertIn("experts.by_rank", plan["asked_for"])
        self.assertIn("decode", plan["steps"])

    def test_checked_file(self):
        write_tiny_file(self.a)
        report = self.folder / "result.json"
        self.command("file", self.a, self.b, "--form", "attention.two_products", "--form", "order", "--json", report, "--threads", 2)
        data = json.loads(report.read_text())
        self.assertTrue(data["test"]["passed"])
        self.assertTrue(data["same_weights"]["same"])
        before, after = data["steps"]["decode"]
        self.assertLess(after, before)

    def test_look(self):
        write_tiny_file(self.a)
        self.assertNotIn("steps     decode", self.command("look", self.a))
        text = self.command("look", self.a, "--form", "order")
        counts = json.loads(self.command("look", self.a, "--form", "order", "--json"))
        before, after = counts["decode"]
        self.assertIn(f"decode {before} -> {after}", text)
        self.command("file", self.a, self.b, "--form", "order", "--no-test")
        self.assertTrue(compare(graph(self.a), graph(self.b)))

    def test_look_at_order_with_attention_already_in_place(self):
        from fast.plans import plan_for
        from tests.test_stop_list import END, with_stops

        write_tiny_file(self.a)
        plan_for(self.a, ["attention.two_products"]).write(self.b)
        with_stops(self.b, self.c, [END, "?" + END])
        options = "--form", "order", "--form", "attention.two_products", "--json"
        plan = json.loads(self.command("look", self.c, *options))
        report = self.folder / "result.json"
        self.command("file", self.c, self.folder / "new.litertlm", *options, report, "--no-test")
        written = json.loads(report.read_text())
        self.assertEqual(written["rewrite"], "whole")
        self.assertEqual(plan["steps"]["decode"], written["steps"]["decode"])
        for key in ("rewrite", "changed", "why_not", "asked_for", "stop_list"):
            self.assertEqual(plan[key], written[key])

    def test_in_place(self):
        from tests.test_norms import Spelled, WIDTH, tiny_file
        with patch.object(tiny_file._Graph, "norm", lambda g, *args: Spelled(g, *args)):
            tiny_file.write_tiny_file(self.a, hidden=WIDTH, cache=2048, prompts=(16, 4))
        code, text = fast("file", self.a, self.b, "--in-place", "--form", "order")
        self.assertEqual(code, 2, text)
        self.assertIn("First edit the file, then order the result.", text)
        self.assertFalse(self.b.exists())
        self.command("file", self.a, self.b, "--in-place", "--form", "norm.one_operator", "--threads", 2, "--no-test")
        self.command("test", self.a, self.b, "--threads", 2)
        self.command("file", self.b, self.c, "--form", "order", "--threads", 2, "--no-test")
        text = self.command("test", self.b, self.c, "--threads", 2, "--json")  # both outputs of the command: the lines about progress come first
        result = json.loads(text[text.index("{"):])
        self.assertEqual(result["checks"][0]["name"], "order")

    def test_same_fault_in_both_files(self):
        """The order alone is right, and a GPU still gets another number than the body of the operator computes."""
        from tests import wrong_files
        from tests.test_norms import Spelled, WIDTH, tiny_file
        with patch.object(tiny_file._Graph, "norm", lambda g, *args: Spelled(g, *args)):
            tiny_file.write_tiny_file(self.a, hidden=WIDTH, cache=2048, prompts=(16, 4))
        self.command("file", self.a, self.b, "--in-place", "--form", "norm.one_operator", "--threads", 2, "--no-test")
        wrong = self.folder / "wrong.litertlm"
        wrong_files.make(self.b, "norm_body", wrong)
        self.command("file", wrong, self.c, "--form", "order", "--threads", 2, "--no-test")
        code, text = fast("test", wrong, self.c, "--threads", 2, "--no-gpu", "--json")
        self.assertEqual(code, 1, text)
        checks = {x["name"]: x["passed"] for x in json.JSONDecoder().raw_decode(text[text.index("{"):])[0]["checks"]}
        self.assertTrue(checks["order"])
        self.assertFalse(checks["kernels"])

    def test_lifted_scales(self):
        from fast import precision
        from fast.order_file import Order
        from fast.plans import plan_for
        from tests.test_precision import changed, small
        small(self.a, 4, vectors=True)
        changed(self.a, self.b, lambda *_: False, True)
        plan = plan_for(self.b, [precision.FORM])
        report = {}
        plan.schedule = Order(report)
        plan.write(self.c)
        self.assertIn("decode", report["steps"])
        self.assertTrue(plan.compare(self.c)["lifted"])

    def test_model(self):
        write_original(self.folder, "llama")
        with patch.object(model, "check_template", return_value=("", True, None)):
            run_model(self.folder, self.a, "--context", 84, "--bits", 4, "--threads", 2)
            code, text = run_model(self.folder, self.b, "--layers-from", self.a, "--form", "order", "--context", 84, "--bits", 4, "--threads", 2)
        self.assertEqual(code, 0, text)
        self.assertIn("steps     decode", text)
        self.assertTrue(compare(graph(self.a), graph(self.b)))

    def test_checked_model(self):
        from tests.latent_model import checkpoint
        checkpoint(self.folder, "glm4_moe_lite")
        self.command("model", self.folder, self.a, "--context", 256, "--bits", 4, "--threads", 2, "--no-test")
        report = self.folder / "result.json"
        self.command("model", self.folder, self.b, "--layers-from", self.a, "--context", 256, "--bits", 4, "--threads", 2,
                     "--form", "order", "--json", report, "--no-gpu")
        data = json.loads(report.read_text())
        self.assertTrue(data["test"]["passed"])
        self.assertTrue(data["same_weights"]["same"])
        self.assertIn("decode", data["steps"])

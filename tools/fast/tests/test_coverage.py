"""Compare the summary with the evidence on small files and simulated devices."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import check, check_answers, coverage, model, report, tune
from fast.check_file import File, Line
from fast.container import Container
from fast.plans import plan_for
from test_file import Folder
from tiny_file import write_tiny_file


class Evidence(unittest.TestCase):
    def summary(self, *rows):
        result = coverage.summarize({"checks": rows}, status="passed")
        self.assertLessEqual(len(result["lines"]), 6)
        self.assertNotIn("\n", "".join(result["lines"]))
        json.dumps(result, allow_nan=False)
        return result

    def answers(self, backend, *runs, **options):
        with patch.object(check_answers, "_ask", side_effect=runs):
            line = check_answers.compare_answers("old", "new", 512, backend, 1, **options)
        self.assertTrue(line.passed, line)
        return self.summary(dict(name="answers", passed=True, **line.details))

    def test_answers(self):
        cpu = self.answers("cpu", ({"a": (True, "yes")}, None, None))
        self.assertEqual(cpu["answers"][0]["compared"], 0)
        self.assertIn("OLD not asked", cpu["lines"][0])
        mine = {"a": (True, "yes"), "b": (False, "bad"), "c": (True, "ok")}
        old = {"a": (True, "yes"), "b": (False, "bad"), "c": (True, "yes")}
        cpu = self.answers("cpu", (mine, None, None), (old, None, None), both=True)
        counts = cpu["answers"][0]
        self.assertEqual((counts["compared"], counts["same"], counts["both_right"]), (3, 2, 2))

    def test_mixed_devices_and_scores(self):
        gpu = {"name": "adapter", "software": False}
        mine = {"x": (False, "no"), "chances": (True, [-2])}
        other = {"x": (False, "no"), "chances": (True, [-1, -2])}
        result = self.answers("gpu", (mine, None, gpu), (None, check_answers.KERNEL_FAILURE, gpu), (other, None, None))
        run = result["answers"][0]
        self.assertEqual((run["old"], run["new"], run["both_right"]), ("CPU", "GPU", 0))
        self.assertIn("different lengths", result["lines"][-1])
        mine = {"x": (False, "yes"), "chances": (True, [-1])}
        other = {"x": (False, "no"), "chances": (True, [-2])}
        result = self.answers("gpu", (mine, None, gpu), (other, None, dict(gpu, software=True)), ({"chances": (True, [-1])}, None, None))
        self.assertEqual(result["answers"][0]["old"], "software on CPU")
        self.assertIn("judged", result["notes"][0])

    def test_combined(self):
        result = self.summary(
            dict(name="states", passed=None, sentence="missing operator"),
            dict(name="answers", passed=True, backend="cpu", old_backend="cpu", answers=["x"], int2_copies=True,
                 graphs_not_called=["prefill_16"], left_out=["a"], too_slow=["b"]),
            dict(name="logits", passed=True, position_range=[0, 511], short_old_table=True, slots=1024, prompt_fallback=True, half_copies=["new"]),
            dict(name="opens", passed=True, opened=True, adapter={"software": True}),
            dict(name="limits", passed=True, faults_of_both_files=[dict(path="Metal", part="prompt", layer=1)]))
        self.assertIsNone(result["answers"][0]["both_right"])
        self.assertEqual(len(result["substitutions"]), 3)
        self.assertIn("states (missing operator)", result["lines"][-1])
        self.assertIn("Metal prompt", result["lines"][-2])
        self.assertIn("short OLD table", result["lines"][2])

    def test_tune_stops_after_weights(self):
        a = SimpleNamespace(no_test=True, threads=1, device="cpu", text=None, old=Path("old"), new=Path("new"))
        old = SimpleNamespace(container=SimpleNamespace(system={}))

        def checks(*args, **kw):
            yield "weights", Line(True, "same")
            self.fail("continued after weights")

        def write(path, *args):
            path.write_bytes(b"x")
            return {"bytes": 1, "sha256": "digest"}

        with (tempfile.TemporaryDirectory() as folder, patch.object(tune, "File"), patch.object(tune, "checkpoint_lines", checks),
              patch.object(tune.tune_file, "write", write),
              patch.object(tune.tune_file, "verify"), patch.object(tune.tune_file, "fingerprint", return_value="digest"),
              redirect_stdout(io.StringIO()) as text):
            a.new, a.json = Path(folder) / "new", Path(folder) / "test.json"
            self.assertEqual(tune.publish(a, SimpleNamespace(folder=folder), old, "digest", ({}, 1, .1)), 0)
            self.assertEqual(a.new.read_bytes(), b"x")
            summary = json.loads(a.json.read_text())["coverage"]
            self.assertEqual(summary["ran"], ["held-back quality", "weights"])
            self.assertIn("\n".join(summary["lines"]), text.getvalue())
            self.assertIn("checks after weights", text.getvalue().splitlines()[-1])

    def test_model_retry(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            target = Path(folder) / "first"
            target.write_bytes(b"first")
            line = dict(name="limits", passed=False, faults=[{"part": "prompt"}])
            saved = dict(output={"path": str(target)}, test={"checks": [line]}, form={"prompt": "original"})
            clock = SimpleNamespace(total=lambda: 1, parts={"limits": 1}, memory={})
            args = SimpleNamespace()
            checked = SimpleNamespace(sections=[], notes=[], chat=object(), passage=[1, 2])
            with patch.object(model, "Plan") as build, patch.object(model, "write_and_test", return_value=True) as write:
                self.assertTrue(model.second_round(args, line, folder, None, saved, clock, checked))
            build.assert_called_once_with(args, folder, ["prompt:attention.two_products"])
            retry = build.return_value
            write.assert_called_once_with(args, retry, folder, None, saved, clock)
            for key in ("sections", "notes", "chat", "passage"):
                self.assertIs(getattr(retry, key), getattr(checked, key))
            line["faults"].clear()
            clock.parts.clear()
            first = saved["first_round"]
            self.assertTrue(first["removed"])
            self.assertFalse(target.exists())
            self.assertEqual(first["test"]["checks"][0]["faults"], [{"part": "prompt"}])
            self.assertEqual(first["seconds_by_part"], {"limits": 1})
            self.assertNotIn("test", saved)

    def test_activation_simulation(self):
        for passed in (True, False, None):
            line = Line(passed, "Simulated the planned decoder.")._asdict()
            saved = {"sixteen": line, "rewrite": "whole"}
            coverage.finish(saved, SimpleNamespace(), passed, tell=None)
            result = saved["coverage"]
            self.assertIn("sixteen", result["ran"])
            self.assertEqual(result.get("inconclusive", []), ["sixteen"] if passed is None else [])
        saved["sixteen"] = Line(False, "KL too large.")._asdict()
        saved["test"] = {"checks": [dict(name="sixteen", passed=False)]}
        coverage.finish(saved, SimpleNamespace(), False, tell=None)
        self.assertEqual(saved["coverage"]["ran"].count("sixteen"), 1)

    def test_bypass(self):
        saved = {"same_weights": {"same": True}, "rewrite": "whole"}
        coverage.finish(saved, SimpleNamespace(no_test=True), True, tell=None)
        result = saved["coverage"]
        self.assertEqual(result["ran"], ["weights"])
        self.assertIn("--no-test", result["lines"][-1])

    def test_first_can_include_every_question(self):
        from test_right import sample

        for count in (39, 40, 41):
            result = coverage.asked(*sample("long", count))
            self.assertEqual(any(item["check"] == "remaining questions" for item in result["skipped"]), count < 40)

    def test_long_replies_are_not_graded(self):
        from test_right import sample

        header, rows = sample("long", 3)
        rows[1]["error"] = "crash"
        result = coverage.asked(header, rows)
        long, = result["answers"]
        self.assertEqual((long["ungraded"], long["failed"]), (2, 1))
        self.assertNotIn("right", long)
        self.assertIn("2 ungraded", result["lines"][0])
        self.assertIn("1 runtime error", result["lines"][0])

    def test_saved_questions(self):
        from fast import asking, right
        from test_asking import Asking

        trial = Asking()
        self.addCleanup(trial.doCleanups)
        trial.setUp()
        output = trial.out.with_suffix(".json")
        args = SimpleNamespace(file=trial.file, replies=str(trial.out), sets="sums", first=4, cpu=True,
                               threads=1, think=None, tokens=None, template=None, drafts=False, json=output)
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual(asking._run(args), 0)
        self.assertEqual(len(right.load(trial.out)[1]), 4)
        summary = json.loads(output.read_text())["coverage"]
        self.assertEqual(summary["answers"][0]["right"], 4)
        self.assertIn("\n".join(summary["lines"]), text.getvalue())

    def test_draft_devices(self):
        replies = {"off": [dict(text="no", right=False)], "on": [dict(text="yes", right=True)]}
        row = dict(name="replies", passed=True, backend="gpu", replies=replies,
                   adapters={"off": {"software": True}, "on": {"software": False}})
        run = self.summary(row)["answers"][0]
        self.assertEqual((run["off"], run["on"], run["same"], run["both_right"]), ("software on CPU", "GPU", 0, 0))

    def test_temporary_space(self):
        c = SimpleNamespace(source=SimpleNamespace(size=100), sections=[SimpleNamespace(kind="TFLiteModel")])
        self.assertEqual(report.test_space(c, 120, True, True)["estimated_peak_disk_bytes"], 340)
        with patch("fast.int2.in_graph", return_value=True) as inspect:
            self.assertGreater(report.test_space(c, 120, False, False)["estimated_peak_disk_bytes"], 340)
            inspect.assert_called_once()


class SmallFiles(Folder):
    def test_write_and_compare(self):
        write_tiny_file(self.old, far=-12000)
        code, text, saved = self.write("--no-command")
        self.assertEqual(code, 0, text)
        self.assertNotIn("command", saved)
        first = saved["first_round"]
        self.assertNotIn("command", first)
        self.assertTrue(first["removed"])
        self.assertEqual(first["test"]["checks"][-1], first["limits"])
        self.assertTrue(first["same_weights"]["same"])
        self.assertFalse(first["test"]["passed"])
        self.assertTrue(saved["test"]["passed"])
        self.assertIn("\n".join(saved["coverage"]["lines"]), text)
        self.assertEqual(text.count("result    "), 1)
        result = check.test_report(self.old, self.new, no_gpu=True, threads=1, tell=lambda _: None)
        self.assertTrue(result["passed"], result)
        self.assertEqual(saved["coverage"], result["coverage"])

    def test_short_table(self):
        from wrong_files import make

        write_tiny_file(self.new)
        make(self.new, "short_table", self.old)
        with patch("fast.check_answers.cpu_answers", return_value=Line(True, "ok")):
            result = check.test_report(self.old, self.new, no_gpu=True, threads=1, tell=lambda _: None)
        self.assertTrue(result["passed"], result)
        position = result["coverage"]["positions"][0]
        self.assertTrue(position["short_old_table"])
        self.assertLess(position["last"], File(self.new).decoder.slots() - 1)

    def test_mask_and_plan(self):
        from test_line_ends import packed, tokenizer, with_tokenizer
        from test_text_original import about, copy
        from wrong_files import make
        from fast.check_conditions import compare_conditions

        write_tiny_file(self.old)
        meta = about(Container(self.old))
        meta.min_runtime_version = "0.22.0"
        named = copy(self.old, self.folder / "named.litertlm", meta=meta)
        plan = plan_for(named, ["prompt:attention.two_products"], runtime="0.21.0")
        self.assertFalse(plan.report()["meant_for"]["meets_minimum"])
        plan.write(self.new)
        wrong = self.folder / "wrong.litertlm"
        make(self.new, "hidden_too_low", wrong)
        line = compare_conditions(File(wrong), File(wrong))
        self.assertTrue(line.passed)
        self.assertIn("shared_mask", line.details)
        ready = self.folder / "ready.litertlm"
        plan_for(self.old).write(ready)
        fixed = self.folder / "fixed.litertlm"
        with_tokenizer(ready, fixed, packed(tokenizer()))
        info = plan_for(fixed).report()
        self.assertEqual((info["rewrite"], info["graph_plan"]), ("tokenizer", "whole"))
        self.assertTrue(plan_for(ready).report()["sdpa_before"]["decode"])

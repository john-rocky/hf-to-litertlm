"""`model` without a form: which file comes out, under which names, with which report. Small child processes stand in for the long steps.
Run with python -m unittest tests.test_best_form."""
import argparse
import errno
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from fast import best_form, choose_steps, choosing, model
from fast.draft_command import opened_on_gpu
from fast.errors import Unusable

CHILD = Path(__file__).with_name("choose_child.py").absolute()


class Best(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        model.add_model_command(self.parser.add_subparsers())
        self.enterContext(patch.object(choosing, "free_gpu", return_value=None))
        self.enterContext(patch("fast.parallel.available", return_value=80 << 30))
        self.enterContext(patch.object(choose_steps, "program", return_value=[sys.executable, "-B", "-S", CHILD]))
        self.enterContext(patch.object(model, "need_runtime"))
        self.probe = self.enterContext(patch("fast.check_opens.check_opens", return_value=Namespace(details=dict(opened=True, adapter={"name": "Server GPU", "software": False}))))
        self.enterContext(patch.object(best_form, "try_it", return_value=["talk to it"]))

    def start(self, case="first"):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, CHOOSE_TEST=str(self.folder)))
        self.model = self.folder / "model"
        self.model.mkdir()
        (self.model / "model.safetensors").write_bytes(b"weights")
        (self.folder / "case").write_text(case)
        self.new, self.report = self.folder / "new.litertlm", self.folder / "report.json"

    def run_model(self, *options):
        self.a = a = self.parser.parse_args(["model", str(self.model), str(self.new), "--bits", "4", "--json", str(self.report), *map(str, options)])
        self.said = StringIO()
        with open(os.devnull, "w") as nowhere, redirect_stdout(self.said), redirect_stderr(nowhere):
            return a.run(a)

    def told(self):
        return json.loads(self.report.read_text())

    def calls(self):
        return (self.folder / "log").read_text().splitlines()

    def left(self):
        return sorted(p.name for p in self.folder.iterdir() if p.name not in ("model", "case", "log", "report.json", "chat.jinja"))

    def learning(self, succeeds=False):
        def learned(file, original, out, a):
            self.assertTrue(file.read_bytes().startswith(b"careful"))
            self.assertEqual((original, a), (str(self.model), self.a))
            self.assertTrue(out.is_relative_to(Path(str(self.new) + ".work")))
            if succeeds:
                out.write_bytes(b"learned")
                return Namespace(path=out, reason=None, steps=[{"seconds": 2}])
            return Namespace(path=None, reason="No NVIDIA GPU.", steps=[])

        call = Mock(side_effect=learned)
        self.enterContext(patch.dict(sys.modules, {"fast.learn_again": Namespace(learned=call)}))
        return call

    def recorded(self, case):
        from fast import right

        def score(name, count, new, reference, won=0):
            lost = reference - new + won
            both = new - won
            rows = []
            for i in range(count):
                row = dict(set=name, id=f"{name}-{i + 1}", cut=False, broken=False, text="1")
                rows.append((row | dict(right=i < reference), row | dict(right=i < both or reference <= i < reference + won)))
            self.assertEqual(sum(a["right"] and not b["right"] for a, b in rows), lost)
            return right._score(name, rows, None, [])

        if case == "a":
            sets = dict(sums=score("sums", 1000, 995, 998), problems=score("problems", 164, 132, 143, 4), copies=score("copies", 57, 42, 54))
        elif case == "b":
            def reply(repeated):
                return dict(set="long", text="word", said=repeated, tokens=50, cut=False)

            sets = {"long": right.long_score([(reply(i < 6), reply(i < 4 or 6 <= i < 15)) for i in range(40)])}
        else:
            sets = dict(sums=score("sums", 1000, 989, 991), copies=score("copies", 57, 57, 57), problems=score("problems", 300, 270, 274, 9))
        word = min((s["word"] for s in sets.values()), key=("BELOW", "OPEN", "CLEAR").index)
        self.assertEqual(word, "CLEAR" if case == "c" else "BELOW")
        key = "questions-careful-long" if case == "b" else "questions-careful-1"
        (self.folder / "scores").write_text(json.dumps({key: dict(sets=sets, word=word)}))

    def test_careful_questions_first(self):
        self.start("early careful")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls()[:5], ["careful", "eight", "ask-eight-1", "ask-careful-1", "row"])
        self.assertNotIn("ask-careful-long", self.calls())
        self.assertIn("problems", self.told()["choice"]["forms"][0]["stopped"]["why"])
        self.assertEqual(best_form.loss_in(self.told()["choice"]["forms"][0]),
                         "The careful file lost 15 answers of the 8-bit file in the set problems, and won 4")
        self.assertEqual(self.told()["choice"]["selected"], "row")

    def test_faster_forms_share_eight(self):
        self.start("long lost")
        learn = self.learning()
        template = self.folder / "chat.jinja"
        template.write_text("test")
        self.assertEqual(self.run_model("--context", 4096, "--type", "qwen3", "--past", "author", "--passes", 2, "--template", template), 0)
        calls = self.calls()
        for key in ("ask-eight-1", "ask-eight-long", "ask-careful-1", "ask-careful-long"):
            self.assertEqual(calls.count(key), 1)
        self.assertLess(calls.index("questions-careful-long"), calls.index("row"))
        self.assertFalse(any("eight" in key and key.startswith(("time-", "read-")) for key in calls))
        steps = self.a.selection.latest
        for form in ("careful", "row", "down"):
            for number in ("1", "long"):
                self.assertEqual(steps[f"ask-{form}-{number}"]["reference"], steps[f"ask-eight-{number}"]["report"])
        self.assertIn(steps["careful"]["model"], steps["time-row-1-careful"]["inputs"])
        self.assertIn(steps["careful"]["model"], steps["read-careful-1"]["inputs"])
        words = steps["eight"]["words"]
        for option, value in (("--bits", "8"), ("--context", "4096"), ("--type", "qwen3"), ("--past", "author"), ("--passes", "2"), ("--template", str(template))):
            self.assertEqual(words[words.index(option) + 1], value)
        self.assertIn("--quick", words)
        self.assertTrue(self.new.read_bytes().startswith(b"down"))
        self.assertNotIn("ask both", self.said.getvalue())
        learn.assert_not_called()

    def test_careful_passes(self):
        self.start("none")
        self.recorded("c")
        learn = self.learning()
        self.assertEqual(self.run_model(), 0)
        self.assertTrue(self.new.read_bytes().startswith(b"careful"))
        row = self.told()["choice"]["forms"][0]
        self.assertEqual(row.get("questions"), "CLEAR")
        self.assertEqual(row["sets"]["problems"]["right"], 270)
        self.assertIn("questions-careful-long", self.calls())
        self.assertNotIn("ask both", self.said.getvalue())
        learn.assert_not_called()

    def test_learn_after_loss(self):
        self.start("none")
        self.recorded("a")
        learn = self.learning(True)
        self.assertEqual(self.run_model(), 0)
        learn.assert_called_once()
        self.assertEqual(self.new.read_bytes(), b"learned")
        self.assertEqual(self.told()["choice"]["selected"], "learned")
        self.assertEqual(self.told()["learned_from"], self.told()["choice"]["forms"][0]["sha256"])
        self.assertEqual(self.told()["choice"]["forms"][-1]["steps"], [{"seconds": 2}])
        self.assertEqual(self.told()["output"]["sha256"], self.a.selection.digest(self.new))
        self.assertEqual(self.calls().count("ask-eight-1"), 1)
        self.assertIn("questions-learned-long", self.calls())
        self.assertNotIn("ask both", self.said.getvalue())

    def test_no_visible_replies_lose(self):
        from fast import right
        from test_long import replies

        old, new = replies(), replies()
        for row in new[1]:
            row.update(text="   ")
        long = right.verdict(old, new)
        problem = dict(set="problems", cut=False, broken=False, text="1", right=True)
        short = right._score("problems", [(problem, problem | dict(text="", broken=True, right=False))] * 300, None, [])
        for batch, score in (("long", long), ("1", dict(word=short["word"], sets={"problems": short}))):
            with self.subTest(batch=batch):
                self.start("none")
                learn = self.learning(True)
                self.assertEqual(score["word"], "VOID")
                scores = {f"questions-{form}-{batch}": score for form in ("careful", "learned")}
                (self.folder / "scores").write_text(json.dumps(scores))
                self.assertEqual(self.run_model(), 0)
                learn.assert_called_once()
                choice = self.told()["choice"]
                self.assertEqual(choice["selected"], "eight")
                for row in (choice["forms"][0], choice["forms"][-1]):
                    self.assertEqual(row["questions"], "BELOW")
                self.assertTrue((self.folder / "new.failed.litertlm").exists())

    def test_incomplete_eight_cannot_replace_four(self):
        from fast import right
        from test_long import replies

        old, new = replies(), replies(range(5))
        old[1][-1].update(text="")
        score = right.verdict(old, new)
        self.assertEqual(score["word"], "BELOW")
        for batch in ("long", "1"):
            with self.subTest(batch=batch):
                self.start("early careful" if batch == "long" else "none")
                self.learning()
                if batch == "long":
                    scores = {f"questions-{form}-long": score for form in ("row", "down", "careful")}
                else:
                    self.recorded("a")
                    scores = json.loads((self.folder / "scores").read_text())
                    sums = scores["questions-careful-1"]["sets"]["sums"]
                    sums["errors"]["REFERENCE"] = sums["questions"] // 100 + 1
                (self.folder / "scores").write_text(json.dumps(scores))
                self.assertEqual(self.run_model(), 0)
                self.assertNotEqual(self.told()["choice"]["selected"], "eight")
                self.assertFalse((self.folder / "new.failed.litertlm").exists())

    def test_saved_verdict_needs_a_working_gpu(self):
        self.start("none")
        self.recorded("b")
        with patch.object(best_form.Best, "attempt", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        before = self.calls()
        self.probe.return_value.details.update(opened=False, adapter=None)
        with self.assertRaisesRegex(Unusable, "Server GPU.*unavailable.*repeat.*another output name"):
            self.run_model()
        self.assertEqual(self.calls(), before)
        self.assertFalse(self.new.exists())

    def test_unnamed_gpu_needs_a_working_probe(self):
        self.start()
        with patch.object(best_form.Best, "attempt", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        before = self.calls()
        self.probe.return_value.details.update(opened=False, adapter=None)
        with self.assertRaisesRegex(Unusable, "unavailable.*another output name"):
            self.run_model()
        self.assertEqual(self.calls(), before)

    def test_conflicting_saved_benchmark(self):
        self.start("none")
        with patch.object(best_form.Best, "reading", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        work = self.a.selection
        work.latest["time-row-1-row"]["gpu"] = {"name": "Laptop", "software": False}
        work.save()
        before = self.calls()
        with self.assertRaisesRegex(Unusable, "Server GPU.*Laptop"):
            self.run_model()
        self.assertEqual(self.calls(), before)

    def test_check_gpu_before_removal(self):
        self.start("none")

        def stop(work, step, path):
            step["removing"] = str(path)
            work.save()
            raise KeyboardInterrupt

        with patch.object(choose_steps.Work, "remove", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        path = Path(self.a.selection.latest["row"]["removing"])
        self.probe.return_value.details["adapter"]["name"] = "Laptop"
        with self.assertRaisesRegex(Unusable, "Server GPU.*Laptop"):
            self.run_model()
        self.assertTrue(path.is_file())

    def test_gpu_in_an_interrupted_step(self):
        self.start("none")
        record = choose_steps.Work.record_exit

        def stop(work, step, paths):
            if step["key"] == "ask-eight-1":
                raise KeyboardInterrupt
            record(work, step, paths)

        with patch.object(choose_steps.Work, "record_exit", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        before = self.calls()
        self.probe.return_value.details["adapter"]["name"] = "Laptop"
        with self.assertRaisesRegex(Unusable, "Server GPU.*Laptop"):
            self.run_model()
        self.assertEqual(self.calls(), before)

    def test_short_kinds_still_need_long_for_eight(self):
        self.start("none")
        self.recorded("a")
        self.learning()
        self.assertEqual(self.run_model("--kinds", "sums,only"), 0)
        self.assertEqual(self.told()["choice"]["selected"], "eight")
        self.assertIn("ask-eight-long", self.calls())
        self.assertIn("always asks for long replies", self.said.getvalue())
        self.assertIn("--kinds", self.said.getvalue())

    def test_saved_timings_need_the_same_gpu(self):
        self.start("none")
        self.recorded("a")
        with patch.object(best_form.Best, "tuning", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        before = self.calls()
        journal = self.a.selection.path
        saved = json.loads(journal.read_text())
        self.assertIn("row", saved["dropped"])
        self.probe.return_value.details["adapter"]["name"] = "Laptop"
        for _ in range(2):
            with self.assertRaisesRegex(Unusable, "Server GPU.*Laptop.*repeat.*another output name"):
                self.run_model()
            self.assertEqual(self.calls(), before)
            self.assertEqual(json.loads(journal.read_text()), saved)
        self.assertEqual(saved["adapter"], {"name": "Server GPU", "software": False})
        self.probe.return_value.details["adapter"]["name"] = "Server GPU"
        self.learning()
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls(), before)
        self.assertEqual(self.told()["choice"]["selected"], "eight")

    def test_gpu_change_during_tuning(self):
        self.start("none")
        self.recorded("a")
        learn = self.learning(True)
        finish = learn.side_effect

        def switch(*args):
            (self.folder / "case").write_text("switch")
            return finish(*args)

        learn.side_effect = switch
        with self.assertRaisesRegex(Unusable, "Server GPU.*B.*another output name"):
            self.run_model()
        self.assertFalse(self.new.exists())
        self.assertEqual(self.calls()[-1], "ask-learned-1")
        learn.assert_called_once()

    def test_which_eight_is_the_measure(self):
        from fast import right

        good = dict(set="problems", cut=False, broken=False, text="1", right=True)
        cut = good | dict(cut=True, text="<think>so", tokens=160, limit=160, right=False)
        early = cut | dict(tokens=3)
        none = good | dict(text=" ", right=False)
        failed = good | dict(text="", tokens=None, broken=True, right=False)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, bad, count, refused in (("cut", cut, 18, False), ("early", early, 4, True), ("empty", none, 3, False), ("empty", none, 4, True),
                                          ("failed", failed, 4, True), ("all cut", cut, 300, True)):
            with self.subTest(name, count=count):
                old = [bad] * count + [good] * (300 - count)
                score = right._score("problems", [(row, good) for row in old], None, [])
                result = dict(word=score["word"], sets={"problems": score})
                replies = folder / f"{name}-{count}"
                replies.write_text("\n".join(map(json.dumps, [{}, *old, {"asked": 300}])))
                if refused:
                    self.assertRaises(choosing.NoAnswers, choosing.check_eight, result, "1")
                else:
                    choosing.check_eight(result, "1")
                if refused:
                    self.assertRaises(choosing.NoAnswers, choosing.check_stopped, replies, "1")
                else:
                    choosing.check_stopped(replies, "1")

    def test_early_stop_still_needs_all_eight_replies(self):
        self.start("early careful")
        self.learning()
        record = choose_steps.Work.record_exit

        def missing(work, entry, paths):
            if entry["key"] == "ask-eight-1":
                with paths["OUTPUT"].open("a") as replies:
                    replies.write('\n{"set":"problems","cut":false,"text":" "}\n{"asked":1}\n')
            record(work, entry, paths)

        with (patch.object(choose_steps.Work, "record_exit", missing),
              patch.object(best_form.Best, "time_pair", lambda self, name, path, row: row.update(reason="slower"))):
            self.assertEqual(self.run_model(), 0)
        self.assertNotEqual(self.told()["choice"]["selected"], "eight")

    def test_long_before_learning(self):
        for word in ("CLEAR", "VOID", "OPEN", "missing"):
            with self.subTest(word=word):
                self.start("early careful")
                learn = self.learning()
                if word != "CLEAR":
                    score = dict(word="CLEAR" if word == "missing" else word, sets={})
                    (self.folder / "scores").write_text(json.dumps({"questions-careful-long": score}))
                with patch.object(best_form.Best, "time_pair", lambda self, name, path, row: row.update(reason="slower")):
                    self.assertEqual(self.run_model(), 0)
                self.assertEqual(self.calls().count("ask-eight-long"), 1)
                choice = self.told()["choice"]
                if word != "CLEAR":
                    learn.assert_not_called()
                    self.assertNotIn("eight", choice)
                else:
                    learn.assert_called_once()
                    self.assertEqual(choice["selected"], "eight")
                    self.assertEqual(choice["eight"]["sets"]["long"]["questions"], 40)
                    self.assertIn("problems", choice["reason"])

    def test_void_after_timing_stops(self):
        self.start("early careful")
        learn = self.learning()
        (self.folder / "scores").write_text(json.dumps({"questions-careful-long": dict(word="VOID", sets={})}))
        with patch.object(best_form.Best, "time_pair", side_effect=best_form.NoGpu("no timing")):
            self.assertEqual(self.run_model(), 0)
        self.assertNotIn("eight", self.told()["choice"])
        self.assertEqual(self.told()["choice"]["selected"], "careful")
        learn.assert_not_called()

    def test_eight_instead(self):
        for case, evidence in (("a", "problems"), ("b", "long")):
            with self.subTest(case=case):
                self.start("none")
                self.recorded(case)
                learn = self.learning()
                self.assertEqual(self.run_model(), 0)
                self.assertTrue(self.new.read_bytes().startswith(b"eight"))
                self.assertTrue((self.folder / "new.failed.litertlm").read_bytes().startswith(b"careful"))
                told = self.told()
                self.assertEqual((told["bits"], told["choice"]["selected"]), (8, "eight"))
                reason = told["choice"]["reason"]
                self.assertIn(evidence, reason)
                self.assertIn("11" if case == "a" else "9", reason)
                self.assertIn(reason, self.said.getvalue())
                self.assertNotIn("ask both", self.said.getvalue())
                self.assertIn("No NVIDIA GPU.", self.said.getvalue())
                self.assertFalse(Path(str(self.new) + ".work").exists())
                learn.assert_called_once()

    def test_learned_still_open(self):
        self.start("none")
        self.recorded("a")
        scores = self.folder / "scores"
        data = json.loads(scores.read_text())
        first = dict(word="OPEN", sets={}, next_sets=["sums2", "only2"])
        data.update({"questions-learned-1": first, "questions-learned-2": dict(word="OPEN", sets={})})
        scores.write_text(json.dumps(data))
        self.learning(True)
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "eight")
        self.assertEqual(self.told()["choice"]["forms"][-1]["questions_history"], ["OPEN", "OPEN"])
        self.assertTrue((self.folder / "new.failed.litertlm").exists())

    def test_learned_timeout_keeps_eight(self):
        self.start("none")
        self.recorded("a")
        self.learning(True)
        run = choose_steps.Work.run

        def timeout(work, job):
            if job.spec["key"] == "ask-learned-1":
                raise choose_steps.NoComparison("The GPU ran out of time.")
            return run(work, job)

        with patch.object(choose_steps.Work, "run", timeout):
            self.assertEqual(self.run_model(), 0)
        choice = self.told()["choice"]
        self.assertEqual(choice["selected"], "eight")
        self.assertEqual(choice["forms"][0]["questions"], "BELOW")
        self.assertIn("out of time", choice["forms"][-1]["reason"])
        self.assertTrue((self.folder / "new.failed.litertlm").read_bytes().startswith(b"careful"))

    def test_learned_comparison_void(self):
        self.start("none")
        self.recorded("a")
        scores = self.folder / "scores"
        data = json.loads(scores.read_text())
        data["questions-learned-1"] = dict(word="VOID", sets={}, why="The runs differ in prompts.")
        scores.write_text(json.dumps(data))
        self.learning(True)
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "eight")

    def test_second_batch_decode_failures(self):
        self.start("none")
        (self.folder / "scores").write_text(json.dumps({"questions-careful-1": dict(word="OPEN", sets={}, next_sets=["sums2", "only2"])}))
        self.learning()
        self.assertEqual(self.run_model(), 0)
        choice = self.told()["choice"]
        self.assertEqual(choice["selected"], "eight")
        self.assertEqual(choice["forms"][0]["questions_history"], ["OPEN", "BELOW"])
        self.assertEqual(self.calls().count("ask-careful-2"), 1)

    def test_void_clears_the_short_scores(self):
        self.start()
        learn = self.learning()
        (self.folder / "scores").write_text(json.dumps({"questions-careful-long": dict(word="VOID", sets={})}))
        compare = choosing.Choice.compare

        def watch(best, name, path, row, text):
            try:
                return compare(best, name, path, row, text)
            except choosing.NoAnswers:
                self.assertEqual(row["questions"], "VOID")
                self.assertFalse(row.get("sets"))
                self.assertFalse(row.get("reference_sets"))
                raise

        with patch.object(best_form.Best, "compare", watch):
            self.assertEqual(self.run_model(), 0)
        learn.assert_not_called()

    def test_inconclusive_against_eight(self):
        for key, word in (("careful-1", "VOID"), ("careful-long", "VOID"), ("careful-1", "OPEN"), ("row-long", "VOID")):
            with self.subTest(key=key, word=word):
                self.start("first" if key == "row-long" else "none")
                learn = self.learning()
                sets = {}
                if key == "careful-1":
                    sets["problems"] = dict(questions=300, new_right=0, reference_right=0, new_broken=300, reference_broken=300,
                                            new_cut=0, reference_cut=0, errors={"NEW": 300, "REFERENCE": 0} if word == "VOID" else {})
                (self.folder / "scores").write_text(json.dumps({"questions-" + key: dict(word=word, sets=sets)}))
                self.assertEqual(self.run_model(), 0)
                self.assertNotIn("eight", self.told()["choice"])
                self.assertNotIn("questions", self.told()["choice"]["forms"][0])
                learn.assert_not_called()

    def test_eight_unavailable(self):
        for case in ("eight write", "eight gpu", "eight ask", "eight late"):
            with self.subTest(case=case):
                self.start(case)
                learn = self.learning()
                self.assertEqual(self.run_model(), 0)
                self.assertTrue(self.new.read_bytes().startswith(b"row"))
                self.assertIn("answers were not compared with 8 bits", self.said.getvalue())
                self.assertIn("ask both", self.said.getvalue())
                steps = self.a.selection.latest
                self.assertIn(steps["ask-careful-1"]["report"], steps["questions-row-1"]["inputs"])
                self.assertEqual(self.calls().count("ask-row-1"), 1)
                learn.assert_not_called()

    def test_late_reference_resources(self):
        for method, error in (("prepare", OSError(28, "disk full")), ("plan", MemoryError())):
            with self.subTest(method=method):
                self.start("early careful")
                learn = self.learning()
                run = getattr(choose_steps.Work, method)

                def full(work, job, *args):
                    if (job if method == "plan" else job.spec["key"]) == "ask-eight-long":
                        raise error
                    return run(work, job, *args)

                with patch.object(choose_steps.Work, method, full):
                    self.assertEqual(self.run_model(), 0)
                self.assertEqual(self.told()["choice"]["selected"], "row")
                self.assertNotIn("eight", self.told()["choice"])
                learn.assert_not_called()

    def test_space_for_four_alone(self):
        self.start()
        with patch("shutil.disk_usage", return_value=Namespace(free=1000)):
            self.assertEqual(self.run_model(), 0)
        self.assertNotIn("eight", self.calls())
        self.assertTrue(self.new.read_bytes().startswith(b"row"))
        self.assertIn("ask both", self.said.getvalue())

    def tune_child(self, mode):
        from fast import learn_again
        from tests.test_learn_again import CHILD as tune

        self.start("early careful")
        child = self.folder / "tune.py"
        child.write_text(tune)
        self.mode = self.folder / "mode"
        self.mode.write_text(mode)

        def program(kind):
            return [sys.executable, "-B", "-S", child if kind == "tune" else CHILD]

        self.enterContext(patch.object(choose_steps, "program", program))
        self.enterContext(patch.object(learn_again, "possible", return_value=None))
        self.enterContext(patch.object(best_form.Best, "time_pair", lambda self, name, path, row: row.update(reason="slower")))
        return learn_again

    def stop_before_drop(self):
        learn = self.tune_child("good")
        with patch.object(learn, "drop", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        return next(self.folder.rglob("*.learn"))

    def test_gpu_in_tune_report(self):
        from fast.tune_round import made

        learn = self.tune_child("good")
        (self.folder / "case").write_text("none")
        self.recorded("a")
        train = learn.train

        def switch(words, folder, marker):
            step = train(words, folder, marker)
            path = folder / learn.REPORT
            report = json.loads(path.read_text())
            report["test"] = {"checks": [{"name": "opens", "adapter": {"name": "Laptop", "software": False}}]}
            path.write_text(json.dumps(report))
            with patch.dict(os.environ, FAST_TUNE_ROUND=str(folder)):
                made(path, finished=True)
            return step

        with patch.object(learn, "train", switch):
            for _ in range(2):
                with self.assertRaisesRegex(Unusable, "Server GPU.*Laptop.*another output name"):
                    self.run_model()
                self.assertFalse(self.new.exists())
                self.assertTrue(list(self.folder.rglob(learn.REPORT)))
                self.assertNotIn("ask-learned-1", self.calls())
        self.assertEqual((self.folder / "calls").read_text().splitlines(), ["tune start"])

    def test_unknown_staging_stays(self):
        folder = self.stop_before_drop()
        notes = folder / ".tune-notes"
        notes.mkdir()
        (notes / "mine").write_text("mine")
        other = folder / "tuned.litertlm.tune1234abcd"
        other.write_text("other")
        report = folder / "tune.json"
        report.rename(folder / "original")
        report.write_text("mine")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual((notes / "mine").read_text(), "mine")
        self.assertEqual(other.read_text(), "other")
        self.assertEqual(report.read_text(), "mine")
        for path in (notes, other, report):
            self.assertIn(str(path), self.said.getvalue())

    def test_abandoned_tune(self):
        folder = self.stop_before_drop()
        with patch.object(best_form.Best, "check_careful"):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "careful")
        self.assertFalse(folder.exists())
        self.assertFalse(self.a.selection.folder.exists())

    def test_abandoned_tune_before_verdict(self):
        learn = self.tune_child("good")
        move = learn.give_name

        def stop(old, new):
            move(old, new)
            raise KeyboardInterrupt

        with patch.object(learn, "give_name", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        with patch.object(best_form.Best, "check_careful"):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "careful")
        self.assertFalse(self.a.selection.folder.exists())

    def test_locked_round_before_delivery(self):
        from fast import learn_again

        folder = self.stop_before_drop()
        with (folder / learn_again.MARKER).open("r+") as marker:
            learn_again._lock(marker, folder)
            with self.assertRaises(KeyboardInterrupt):
                self.run_model()
        self.assertFalse(self.new.exists())
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.new.read_bytes(), b"tuned")

    def test_saved_tune_stops_delivery(self):
        self.tune_child("memory kept")
        with self.assertRaisesRegex(Unusable, "Too little memory.*same command"):
            self.run_model()
        self.assertEqual(self.told()["exit"], 2)
        self.assertFalse(self.new.exists())
        self.assertFalse(json.loads(self.a.selection.path.read_text())["steps"][-1]["done"])
        self.mode.write_text("good")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.new.read_bytes(), b"tuned")
        self.assertEqual((self.folder / "calls").read_text().splitlines(), ["tune start", "tune resume"])

    def test_full_disk_keeps_tuning_round(self):
        learn = self.tune_child("killed")
        with self.assertRaises(KeyboardInterrupt):
            self.run_model()
        folder = next(self.folder.rglob("*.learn"))
        with patch.object(learn, "train", side_effect=OSError(errno.ENOSPC, "disk full")), self.assertRaisesRegex(Unusable, "disk"):
            self.run_model()
        self.assertEqual(self.told()["exit"], 2)
        self.assertFalse(self.new.exists())
        self.assertEqual([(folder / name).read_text() for name in learn.STATE], ["saved", "texts"])
        self.mode.write_text("good")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.new.read_bytes(), b"tuned")
        self.assertEqual((self.folder / "calls").read_text().splitlines(), ["tune start", "tune resume"])

    def test_killed_tune_resumes(self):
        learn = self.tune_child("killed")
        with self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.assertFalse(self.new.exists())
        self.assertFalse(self.a.selection.latest["learned"]["done"])
        folder = next(self.folder.rglob("*.learn"))
        self.mode.write_text("good")
        with (folder / learn.MARKER).open("r+") as marker:
            learn._lock(marker, folder)
            with self.assertRaises(KeyboardInterrupt):
                self.run_model()
        self.assertFalse(self.new.exists())
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.new.read_bytes(), b"tuned")
        self.assertEqual((self.folder / "calls").read_text().splitlines(), ["tune start", "tune resume"])

    def test_killed_twice_at_one_step(self):
        self.tune_child("killed")
        for step in (12, 14):
            (self.folder / "step").write_text(str(step))
            with self.assertRaises(KeyboardInterrupt):
                self.run_model()
            self.assertFalse(self.new.exists())
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "eight")
        self.assertIn("tuning was ended twice from outside", self.said.getvalue().lower())

    def test_failed_tune_saved_before_drop(self):
        learn = self.tune_child("check")
        save = choose_steps.Work.save

        def stop(work):
            if getattr(work, "latest", {}).get("learned", {}).get("done"):
                raise KeyboardInterrupt
            save(work)

        with patch.object(choose_steps.Work, "save", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.assertTrue(list(self.folder.rglob(learn.REPORT)))
        with patch.object(learn, "drop", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        step = json.loads(self.a.selection.path.read_text())["steps"][-1]
        self.assertTrue(step["done"])
        self.assertEqual(step["reason"], "Scores differ.")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual((self.folder / "calls").read_text().splitlines(), ["tune start"])
        self.assertEqual(self.told()["choice"]["selected"], "eight")

    def test_learning_restarts(self):
        learn = self.tune_child("stop")
        with self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.mode.write_text("good")
        with patch.object(learn, "drop", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.assertTrue(list(self.folder.rglob("*.learn")))
        self.assertEqual(self.run_model(), 0)
        self.assertFalse(list(self.folder.rglob("*.learn")))
        self.assertEqual(self.new.read_bytes(), b"tuned")
        self.assertEqual((self.folder / "calls").read_text().splitlines(), ["tune start", "tune resume"])

    def test_unknown_learning_output_stays(self):
        self.start("early careful")
        learn = self.learning(True)
        finish = learn.side_effect

        def stop(file, original, out, a):
            out.write_text("mine")
            raise KeyboardInterrupt

        learn.side_effect = stop
        with patch.object(best_form.Best, "time_pair", lambda self, name, path, row: row.update(reason="slower")):
            with self.assertRaises(KeyboardInterrupt):
                self.run_model()
            taken = learn.call_args.args[2]
            learn.side_effect = finish
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(taken.read_text(), "mine")
        self.assertEqual(self.new.read_bytes(), b"learned")

    def test_resume_through_learning_and_both_moves(self):
        self.start("none")
        self.recorded("b")
        learn = self.learning(True)
        scores = self.folder / "scores"
        data = json.loads(scores.read_text())
        data["questions-learned-long"] = data["questions-careful-long"]
        scores.write_text(json.dumps(data))
        neighbour = self.folder / "new.failed.litertlm"
        neighbour.write_bytes(b"theirs")
        kept = self.folder / "new.failed-2.litertlm"
        record, publish = choose_steps.Work.record_exit, choose_steps.Work.publish

        def stop_after_answer(work, entry, paths):
            record(work, entry, paths)
            if entry["key"] == key:
                raise KeyboardInterrupt

        def stop_after_move(work, target, **kw):
            publish(work, target, **kw)
            if target == file:
                raise KeyboardInterrupt

        for key in ("eight", "ask-eight-1", "ask-careful-long", "ask-learned-1", "questions-learned-long"):
            with patch.object(choose_steps.Work, "record_exit", stop_after_answer), self.assertRaises(KeyboardInterrupt):
                self.run_model()
        for file in (self.new, kept):
            with patch("shutil.disk_usage", return_value=Namespace(free=1)), patch.object(choose_steps.Work, "publish", stop_after_move), self.assertRaises(KeyboardInterrupt):
                self.run_model()
        with patch.object(best_form, "find_model", side_effect=AssertionError):
            self.assertEqual(self.run_model(), 0)
        learn.assert_called_once()
        calls = self.calls()
        self.assertEqual(len(calls), len(set(calls)), calls)
        self.assertEqual(neighbour.read_bytes(), b"theirs")
        self.assertTrue(kept.read_bytes().startswith(b"careful"))
        self.assertTrue(self.new.read_bytes().startswith(b"eight"))
        self.assertEqual(self.told()["choice"]["failed"], str(kept))
        self.assertIn(f"Kept the careful file at {kept}.", self.said.getvalue())
        self.assertFalse(Path(str(self.new) + ".work").exists())

    def test_gpu_change_after_row_lost(self):
        self.start("switch")
        self.recorded("a")
        scores = self.folder / "scores"
        data = json.loads(scores.read_text())
        scores.write_text(json.dumps({"questions-row-1": data["questions-careful-1"]}))
        with self.assertRaisesRegex(Unusable, "A.*B.*repeat.*another output name"):
            self.run_model()
        self.assertEqual(self.calls()[-1], "ask-down-1")
        self.assertIn("row", self.a.selection.data["dropped"])
        self.assertFalse(self.new.exists())

    def test_benchmark_and_reading_must_match(self):
        for key in ("time-row-1-row", "read-row-1"):
            with self.subTest(key=key):
                self.start("none")
                (self.folder / "switch").write_text(key)
                with self.assertRaisesRegex(Unusable, "Server GPU.*Laptop"):
                    self.run_model()
                self.assertEqual(self.calls()[-1], key)
                self.assertFalse(self.new.exists())

    def test_estimate_counts_eight_once(self):
        self.start()
        a = Namespace(old=None, first=None, kinds=None, forms=["row", "down"], keep_all=False, cpu=False, think=False,
                      hours=None, new=self.new)
        source = Namespace(folder=self.model, read=["model.safetensors"])
        work = Namespace(folder=self.folder, automatic=True, steps=[], latest={}, data={"dropped": {}})
        cost = choosing.Cost(a, work, source)
        with patch.object(choosing.progress, "say") as say:
            cost.file = 1_000_000_000
            cost.show()
            self.assertIn("disk 5.", say.call_args.args[0])
        before = cost.estimate()[0]
        for key in ("eight", "ask-eight-1", "ask-eight-2", "ask-eight-long"):
            work.latest[key] = dict(done=True, exit=0, seconds=None)
            after = cost.estimate()[0]
            self.assertLess(after, before)
            before = after
        cost.eight = False
        self.assertAlmostEqual(cost.estimate()[0], before)

    def test_fastest_that_holds(self):
        for case, form, tried in (("first", "row", ["careful", "row"]), ("lost", "down", ["careful", "row", "down"]), ("checks", "down", ["careful", "row", "down"]),
                                  ("none", "careful", ["careful", "row", "down"])):
            with self.subTest(case=case):
                self.start(case)
                template = self.folder / "chat.jinja"
                template.write_text("test")
                self.assertEqual(self.run_model("--context", 8192, "--template", template), 0)
                told = self.told()
                self.assertEqual((told["choice"]["selected"], [f["form"] for f in told["choice"]["forms"]]), (form, tried))
                self.assertEqual((told["exit"], told["output"]["path"]), (0, str(self.new)))
                self.assertTrue(self.new.read_bytes().startswith(form.encode()))
                self.assertEqual(self.left(), ["new.litertlm"])
                self.assertNotIn("fit", self.calls())
                self.assertIn("written   " + str(self.new), self.said.getvalue())
                self.assertTrue(opened_on_gpu(self.a.report["test"]["checks"]))  # what the second file, with drafts, goes by

    def test_open_context(self):
        from tests.test_original import write_original

        for word, case in (("open:256", "first"), ("open", "plain"), ("open:4096", "none")):
            self.start(case)
            write_original(self.model, "olmo3", head_dim=256)
            with patch.object(choosing, "settings", wraps=choosing.settings) as settings:
                self.assertEqual(self.run_model("--context", word), 0)
            if word == "open:256":
                self.assertEqual(self.calls(), ["careful"])
            self.assertTrue(settings.called)
            for call in settings.call_args_list:
                self.assertEqual(str(call.args[0].context), word)
                words = call.args[0].more
                self.assertEqual(words[words.index("--context") + 1], word)

    def test_trials_get_no_second_file(self):
        for name in ("careful", "row", choosing.AGAIN):
            words = choosing.settings(Namespace(threads=4, kv_cache=None, cpu=False, think=False, more=()), name)
            self.assertTrue({"--quick", "--no-draft-file"} <= set(words), name)

    def test_restart_after_failed_careful_removed(self):
        self.start("plain")
        discard = best_form.Best.discard

        def stop(best, step):
            best.work.data["adapter"] = self.probe.return_value.details["adapter"]
            discard(best, step)
            raise KeyboardInterrupt

        with patch.object(best_form.Best, "discard", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.assertEqual(self.run_model(), 0)
        self.probe.assert_called_once_with(None, Path(self.a.selection.latest["careful-text"]["model"]), asked=True)
        self.assertEqual(self.calls()[:2], ["careful", "careful-text"])

    def test_answers_lost_by_plain_rounding(self):
        self.start("plain")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls()[:3], ["careful", "careful-text", "eight"])
        self.assertEqual(self.told()["choice"]["selected"], "row")

    def test_no_form_holds(self):
        """The careful file itself lost answers: the exit code and the name say so, as they do for one form."""
        self.start("plain again")
        self.assertEqual(self.run_model(), 1)
        told = self.told()
        self.assertEqual((told["exit"], told["output"]["path"], told["choice"]["selected"]), (1, str(self.folder / "new.failed.litertlm"), None))
        self.assertEqual(self.left(), ["new.failed.litertlm"])

    def test_a_file_too_large_for_the_runtime(self):
        """Another run would not find more memory. The file comes under the name that `model` gives it without a comparison."""
        for neighbour, name in ((None, "new.unchecked.litertlm"), ("new.unchecked.litertlm", "new.unchecked-2.litertlm")):
            self.start("no memory")
            choose = best_form.Best.choose

            def finish(best):
                code = choose(best)
                if neighbour:
                    (self.folder / neighbour).write_bytes(b"theirs")
                return code

            with self.subTest(name=name), patch.object(best_form.Best, "choose", finish):
                self.assertEqual(self.run_model(), 1)
                file, told = self.folder / name, self.told()
                self.assertTrue(file.read_bytes().startswith(b"careful"))
                self.assertEqual((self.calls(), told["output"]["path"], told["choice"]["selected"]), (["careful"], str(file), None))
                for text in (told["why_not"], told["test"]["verdict"], told["test"]["checks"][0]["retry"], self.said.getvalue()):
                    self.assertIn(f"fast.py test {self.model} {file}", text)
                self.assertNotIn(".work/careful", json.dumps(told))
                self.assertNotIn("did not pass", self.said.getvalue())

    def test_why_a_form_was_dropped(self):
        """A form that the tool cannot write for this model has failed no check."""
        rows = [dict(form="careful"), dict(form="row", model_exit=3, reason="This model has norms behind its layers."), dict(form="down", model_exit=1, reason="sums"),
                dict(form="fit", model_exit=1, unchecked=True, reason="memory")]
        report = dict(exit=0, output=dict(path="x", bytes=1, sha256="0"), choice=dict(selected="careful", reason="", forms=rows))
        with redirect_stdout(StringIO()) as out:
            best_form.ending(Namespace(new=Path("x"), no_command=True), report)
        for words in ("row form was dropped because it could not be written (This model has norms behind its layers)", "down form was dropped because it failed the model checks",
                      "fit form was dropped because its checks need more memory"):
            self.assertIn(words, out.getvalue())

    def test_no_gpu(self):
        """A computer without a GPU gets the careful file at the price of one file."""
        for case in ("no gpu", "software"):
            with self.subTest(case=case):
                self.start(case)
                self.assertEqual(self.run_model(), 0)
                self.assertEqual(self.calls(), ["careful"])
                self.assertEqual((self.told()["choice"]["selected"], self.left()), ("careful", ["new.litertlm"]))

    def test_a_stop_goes_on(self):
        self.start("stop timing")
        with self.assertRaisesRegex(Unusable, "Repeat the command"):
            self.run_model()
        self.assertEqual(self.told()["exit"], 2)
        self.assertEqual(self.left(), ["new.litertlm.work"])
        before = self.calls()
        (self.folder / "case").write_text("first")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls()[len(before)], "time-row-1-row")
        self.assertEqual(self.left(), ["new.litertlm"])

    def test_smaller_but_slower(self):
        """Somebody who asks `model` for the fastest file gets no form that only saves space. `choose` leaves that to its reader."""
        for case, words in (("slow reply", "replies at 0.90"), ("slow prompt", "prompts at 0.90")):
            with self.subTest(case=case):
                self.start(case)
                self.assertEqual(self.run_model(), 0)
                told = self.told()["choice"]
                self.assertEqual(told["selected"], "down")
                self.assertIn(words, next(r["reason"] for r in told["forms"] if r["form"] == "row"))
        self.assertIsNone(choosing.Choice.slowest)

    def test_a_little_smaller(self):
        """One percent is enough here while the speeds are equal: on another GPU the same form can be faster."""
        self.start("a little smaller")
        self.assertEqual(self.run_model(), 0)
        told = self.told()["choice"]
        self.assertEqual(told["selected"], "row")
        self.assertIn("smaller and about as fast", next(r["reason"] for r in told["forms"] if r["form"] == "row"))

    def test_who_decides(self):
        """Every option that names a form, or leaves out a check, keeps the command as it was."""
        def parsed(*words):
            return self.parser.parse_args(["model", "M", "N.litertlm", *words])

        for words in ((), ("--threads", "2"), ("--context", "8192"), ("--type", "qwen3"), ("--type", "generic_model"), ("--template", "T"), ("--json", "J"), ("--past", "author"), ("--no-command",)):
            self.assertTrue(best_form.wanted(parsed("--bits", "4", *words)), words)
        for words in (("--quick",), ("--rounding", "text"), ("--scales", "row"), ("--spread",), ("--form", "attention.rows"), ("--no-gpu",), ("--no-test",), ("--no-sums",),
                      ("--output-bits", "4"), ("--table", "4"), ("--path", "cpu"), ("--device", "cpu"), ("--kv-cache", "int8"), ("--pictures",), ("--prompt-lengths", "64")):
            self.assertFalse(best_form.wanted(parsed("--bits", "4", *words)), words)
        self.assertFalse(best_form.wanted(parsed("--bits", "8")))

    def test_kinds_of_checkpoints(self):
        self.start()
        a = argparse.Namespace(context=None)
        self.assertEqual(best_form.forms(self.model, a), ["row", "down"])
        for kind in ("granite_docling", "deepseek_vl_v2", "unlimited_ocr"):
            (self.model / "config.json").write_text(json.dumps({"model_type": kind, "vision_config": {}}))
            self.assertIsNone(best_form.forms(self.model, a), kind)
        (self.model / "config.json").write_text('{"model_type": "llama"}')
        for mixture, why, tried in ((None, None, ["row", "down"]), (None, "a norm stands behind", ["row", "down", "fit"]), (object(), None, ["fit"])):
            with patch("fast.read_hf.read_settings", return_value=(None, None, argparse.Namespace(mixture=mixture))), patch("fast.spread.fits", return_value=why):
                self.assertEqual(best_form.forms(self.model, a), tried)
                # A text model that came with an encoder for pictures: the file holds its text part alone, and so do the files that are compared.
                for kind in ("qwen3_5", "qwen3_vl", "mistral3", "lfm2_vl"):
                    (self.model / "config.json").write_text(json.dumps({"model_type": kind, "vision_config": {}}))
                    self.assertEqual(best_form.forms(self.model, a), tried, kind)

    def test_models_that_do_not_take_the_spread(self):
        """A light form of such a model is written without it; before, `model` refused every one."""
        from tests.test_original import write_original

        for kind, turns in (("olmo3", False), ("lfm3", False), ("qwen3", True)):
            with self.subTest(kind=kind):
                self.start()
                write_original(self.model, kind)
                a = argparse.Namespace(context=None, threads="2", kv_cache=None, cpu=False)
                a.turns = choosing.turns(self.model, a)
                self.assertEqual(a.turns, turns)
                self.assertEqual("--spread" in choosing.settings(a, "row"), turns)
                self.assertEqual(best_form.forms(self.model, a), ["row", "down"] if turns else ["row", "down", "fit"])

    def test_one_query_per_key(self):
        from tests.test_original import write_original

        self.start()
        for heads in (4, 1, 2):
            write_original(self.model, "olmo3", num_key_value_heads=heads)
            a = argparse.Namespace(context=None, threads=2, kv_cache=None, cpu=False)
            a.turns = choosing.turns(self.model, a)
            for form in ("row", "down"):
                words = choosing.settings(a, form)
                self.assertNotIn("--spread", words)
                self.assertEqual("attention.rows" in words, heads == 2)

    def test_name_of_the_type(self):
        """The name goes into every file when the runtime then reads the calls of the template, and never against the user's word."""
        from tests.test_original import write_original

        calls = '{%- if tools %}<tools>{{ tools | tojson }}</tools>\n{%- endif %}'
        for kind, template, options, name in (("qwen3", None, (), "qwen3"), ("qwen2", None, (), "qwen2p5"), ("llama", None, (), None),
                                              ("qwen3", None, ("--type", "generic_model"), None), ("qwen3", calls, (), None)):
            with self.subTest(kind=kind, template=template, options=options):
                self.start()
                write_original(self.model, kind)
                if template:
                    path = self.model / "chat_template.jinja"
                    path.write_text(template + path.read_text())
                seen = []
                arguments = best_form.choosing.arguments

                def keep(b):
                    seen.append(b.more)
                    return arguments(b)

                with patch.object(best_form.choosing, "arguments", keep), patch.object(best_form, "forms", return_value=["row", "down"]):
                    self.assertEqual(self.run_model(*options), 0)
                self.assertEqual([w for w in seen[0] if w not in ("--past", "prompt")], ["--type", name] if name else [])

    def test_failed_neighbour(self):
        self.start("plain again")
        neighbour = self.folder / "new.failed.litertlm"
        choose = best_form.Best.choose

        def finish(best):
            code = choose(best)
            neighbour.write_bytes(b"theirs")
            return code

        with patch.object(best_form.Best, "choose", finish):
            self.assertEqual(self.run_model(), 1)
        self.assertEqual(neighbour.read_bytes(), b"theirs")
        self.assertTrue(Path(self.told()["output"]["path"]).read_bytes().startswith(b"careful-text"))

    def test_failed_name_beside_report(self):
        self.start("plain again")
        (self.folder / "new.failed.litertlm").touch()
        link = self.folder / "link"
        link.symlink_to(self.folder, target_is_directory=True)
        self.report = link / "new.failed-2.litertlm"
        self.assertEqual(self.run_model(), 1)
        self.assertEqual(self.told()["output"]["path"], str(self.folder / "new.failed-3.litertlm"))

    def test_numbered_report_alias(self):
        self.start("plain again")
        neighbour = self.folder / "new.failed.litertlm"
        neighbour.write_text("mine")
        self.report = self.folder / "new.FAILED-2.litertlm"
        exists = os.path.lexists

        def insensitive(path):
            path = Path(path)
            return exists(path) or path.name == self.report.name.lower() and exists(path.with_name(self.report.name))

        with patch("os.path.lexists", insensitive):
            self.assertEqual(self.run_model(), 1)
        self.assertEqual(self.told()["output"]["path"], str(self.folder / "new.failed-3.litertlm"))
        self.assertEqual(neighbour.read_text(), "mine")

    def test_failed_name_taken_during_move(self):
        install = choose_steps.give_name
        for stop in (False, True):
            with self.subTest(stop=stop):
                self.start("plain again")
                neighbour = self.folder / "new.failed.litertlm"

                def compete(source, target, remember):
                    if target == neighbour:
                        target.write_bytes(b"theirs")
                        if stop:
                            raise KeyboardInterrupt
                    install(source, target, remember)

                with patch.object(choose_steps, "give_name", compete):
                    if stop:
                        with self.assertRaises(KeyboardInterrupt):
                            self.run_model()
                    self.assertEqual(self.run_model(), 1)
                self.assertEqual(neighbour.read_bytes(), b"theirs")
                failed = self.folder / "new.failed-2.litertlm"
                self.assertEqual(self.told()["output"]["path"], str(failed))
                self.assertTrue(failed.read_bytes().startswith(b"careful-text"))
                self.assertEqual(self.calls(), ["careful", "careful-text"])

    def test_untracked_files(self):
        self.start("no gpu")
        choose = best_form.Best.choose
        work = Path(str(self.new) + ".work")

        def finish(best):
            code = choose(best)
            (work / "notes").write_text("mine")
            Path(best.work.latest["careful"]["folder"], "other").touch()
            return code

        with patch.object(best_form.Best, "choose", finish):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual((work / "notes").read_text(), "mine")
        folder = self.a.selection.latest["careful"]  # the record stays, and the mark of the folder that it names with it
        self.assertEqual({p.name for p in work.rglob("*") if p.is_file()}, {"notes", "other", "steps.json", ".choose.lock", folder["folder_id"]})
        self.assertEqual(self.run_model(), 0)
        self.assertIn(str(work), self.said.getvalue())

    def test_new_gone_after_partial_cleanup(self):
        self.start("no gpu")
        work = Path(str(self.new) + ".work")
        note = work / ".DS_Store"
        cleanup = choose_steps.Work.cleanup

        def leave_note(run):
            note.write_bytes(b"mine")
            cleanup(run)

        with patch.object(choose_steps.Work, "cleanup", leave_note):
            self.assertEqual(self.run_model(), 0)
        self.new.unlink()
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls(), ["careful", "careful"])
        self.assertEqual(note.read_bytes(), b"mine")
        self.assertTrue(self.new.is_file())

    def test_original_follows_weights(self):
        self.start("stop timing")
        with self.assertRaises(Unusable):
            self.run_model()
        (self.model / "model.safetensors").write_bytes(b"other")
        self.report.unlink()
        with self.assertRaises(Unusable):
            self.run_model()
        steps = json.loads(Path(str(self.new) + ".work/steps.json").read_text())["steps"]
        sides = [s["command"].split("--original-side ")[1].split()[0] for s in steps if s["words"][0] == "model"]
        self.assertEqual(len(set(sides)), 2)
        self.assertEqual(sides[::3], sides[1::3])
        self.assertEqual(sides[::3], sides[2::3])

    def test_edit_chat_template_json(self):
        self.start("stop timing")
        for text in ("first", "other"):
            (self.model / "chat_template.json").write_text(json.dumps({"chat_template": text}))
            with self.assertRaises(Unusable):
                self.run_model()
            self.report.unlink()
        self.assertEqual(self.calls().count("careful"), 2)

    def test_edit_template(self):
        self.start("stop timing")
        template = self.folder / "outside.jinja"
        for text in ("first", "second"):
            template.write_text(text)
            with self.assertRaises(Unusable):
                self.run_model("--template", template)
            self.report.unlink()
        self.assertEqual(self.calls().count("careful"), 2)

    def test_automatic_plain_template(self):
        from tests.test_classic import checkpoint
        from fast.template_render import plain_template

        self.start()
        checkpoint(self.model, "gpt2")
        step = choose_steps.Work.step

        def check(work, key, words, *args):
            if key == "original-long":
                self.assertEqual(Path(words[-1]), work.folder / "plain.jinja")  # a repeated command finds the step by these words
                self.assertEqual(Path(words[-1]).read_text(), plain_template(self.model))
            return step(work, key, words, *args)

        with patch("fast.device_choice.usable", return_value="cuda"), patch.object(choose_steps.Work, "step", check):
            self.assertEqual(self.run_model(), 0)
        self.assertIn("original-long", self.calls())
        self.assertFalse(Path(str(self.new) + ".work").exists())

    def test_example_and_one_question(self):
        import shlex

        self.start("no gpu")
        example = self.folder / "a user's question"
        example.write_text("Hello")
        with patch.object(model, "convert", side_effect=AssertionError("selection skipped")):
            self.assertEqual(self.run_model("--example", example, "--one-question"), 0)
        careful = self.a.selection.latest["careful"]
        self.assertIn(str(example), careful["inputs"])
        command = next(line for line in self.said.getvalue().splitlines() if "fast.py model " in line and not line.endswith("model ..."))
        for words in (careful["words"], shlex.split(command)):
            self.assertIn("--one-question", words)
            self.assertEqual(words[words.index("--example") + 1], str(example))
            self.assertNotIn(None, words)

    def test_plain_template(self):
        from fast.template_render import plain_template
        from tests.test_original import write_original

        self.start()
        write_original(self.model, "llama")
        step = choose_steps.Work.step

        def check(work, key, words, *args):
            if key == "original-long":
                self.assertEqual(Path(words[-1]).read_text(), plain_template(self.model))
            return step(work, key, words, *args)

        with patch("fast.device_choice.usable", return_value="cuda"), patch.object(choose_steps.Work, "step", check):
            self.assertEqual(self.run_model("--template", "plain"), 0)
        self.assertIn("original-long", self.calls())
        careful = self.a.selection.latest["careful"]
        self.assertNotIn(str(Path("plain").absolute()), careful["inputs"])
        self.assertEqual(careful["words"][careful["words"].index("--template") + 1], "plain")

    def test_explicit_plain(self):
        self.start()
        with patch.object(model, "convert", return_value=0) as direct:
            self.assertEqual(self.run_model("--rounding", "plain"), 0)
            direct.assert_called_once()
            self.assertEqual(self.a.rounding, "plain")

    def test_manner(self):
        for option in ("--why", "--no-draft-file"):
            self.assertTrue(best_form.wanted(self.parser.parse_args(["model", "M", "N.litertlm", "--bits", "4", option])))

    def test_no_command(self):
        self.start("stop timing")
        with patch("fast.progress.say") as say, self.assertRaises(Unusable):
            self.run_model("--no-command")
        data = json.loads(Path(str(self.new) + ".work/steps.json").read_text())
        self.assertFalse(any("command" in s or "--bits" in s["words"] for s in data["steps"]))
        self.assertFalse(any(call.args[0].startswith("run ") for call in say.call_args_list))
        self.assertNotIn("command", self.told())
        self.start("no gpu")
        self.assertEqual(self.run_model("--no-command"), 0)
        self.assertNotIn("talk to it", self.said.getvalue())
        self.assertEqual(self.said.getvalue().splitlines()[-1], self.told()["choice"]["reason"])

    def test_missing_questions(self):
        for kind in ("pieces", "ask", "read"):
            self.start("missing " + kind)
            self.assertEqual(self.run_model(), 0)
            self.assertEqual(self.told()["choice"]["selected"], "careful")
            self.assertIn("could not", self.told()["choice"]["reason"])

    def test_no_open_verdict(self):
        self.start("not asked")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls(), ["careful"])

    def test_a_file_too_large_for_the_short_open_check(self):
        """It was left out because of its size, so the benchmark decides, and that one has a deadline."""
        self.start("too large")
        self.assertEqual(self.run_model(), 0)
        self.assertIn("time-row-1-careful", self.calls())
        self.assertFalse(opened_on_gpu(self.a.report["test"]["checks"]))
        self.assertEqual(self.told()["choice"]["selected"], "row")

    def test_benchmark_can_refuse_after_a_skip(self):
        self.start("too large")
        with patch.object(best_form.Best, "timing", side_effect=best_form.NoGpu("refused")) as timing:
            self.assertEqual(self.run_model(), 0)
        timing.assert_called_once()
        self.assertEqual(self.told()["choice"]["selected"], "careful")

    @unittest.skipUnless(os.name == "posix", "process groups")
    def test_what_a_child_started_ends_with_it(self):
        """A child with a deadline has a session of its own, and the Ctrl-C of a terminal does not reach it."""
        import time
        self.start("grandchild")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "careful")
        worker = int((self.folder / "grandchild").read_text())
        for _ in range(50):
            try:
                state = Path(f"/proc/{worker}/stat")
                if state.exists() and state.read_text().rpartition(")")[2].split()[0] == "Z":
                    break  # ended, and nobody has asked for its exit code yet
                os.kill(worker, 0)
            except (ProcessLookupError, FileNotFoundError):
                break
            time.sleep(.1)
        else:
            self.fail("it still runs")

    def test_benchmark_deadline(self):
        self.start()
        import subprocess
        wait = subprocess.Popen.wait

        def slow(process, timeout=None):
            if "benchmark" in process.args and process.poll() is None and not timeout:
                self.fail("unbounded GPU wait")
            return wait(process, timeout)

        with patch.object(subprocess.Popen, "wait", slow):
            self.assertEqual(self.run_model(), 0)

    def test_pinned_day(self):
        from datetime import date

        self.start("pinned day")
        with patch.object(choose_steps, "date") as clock:
            clock.today.return_value = date(2000, 1, 1)
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "row")
        self.assertEqual(self.told()["choice"]["day"], "2000-01-01")

    def test_report_full_before_eight(self):
        self.start("early careful")
        self.learning()
        staged = choose_steps.Work.staged

        def full(work, target, *args, **kwargs):
            if target == self.report:
                raise OSError(28, "disk full")
            return staged(work, target, *args, **kwargs)

        with (patch.object(best_form.Best, "time_pair", lambda self, name, path, row: row.update(reason="slower")),
              patch.object(choose_steps.Work, "staged", full), patch("fast.progress.say") as say, self.assertRaises(Unusable)):
            self.run_model()
        self.assertFalse(any(call.args[0].startswith("finished") for call in say.call_args_list))
        self.assertFalse(self.new.exists())
        self.assertFalse((self.folder / "new.failed.litertlm").exists())
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "eight")

    def test_journal_full_after_install(self):
        self.start("no gpu")
        save = choose_steps.Work.save

        def full(work):
            if self.new.exists():
                raise OSError(28, "disk full")
            save(work)

        with patch.object(choose_steps.Work, "save", full):
            self.assertEqual(self.run_model(), 0)
        self.assertTrue(self.told()["changed"])

    def test_after_install(self):
        self.start("no gpu")
        publish = choose_steps.Work.publish

        def stop(work, target, **kw):
            publish(work, target, **kw)
            if target == self.new:
                raise KeyboardInterrupt

        with patch.object(choose_steps.Work, "publish", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls(), ["careful"])
        self.assertEqual(self.told()["exit"], 0)

    def test_weak_sums(self):
        self.start("weak")
        self.assertEqual(self.run_model(), 0)
        self.assertIn("Right answers could not be checked", self.said.getvalue())
        self.assertIn("Right answers could not be checked", self.told()["warning"])

    def test_one_sign_per_calculation(self):
        from fast import right
        from test_compare_replies import both_wordings

        old, new = both_wordings(8)
        for reply in new[1][:4] + new[1][8:11]:
            reply["right"] = False
        old[1][11]["right"] = False  # the fourth calculation went both ways
        result = right.verdict(old, new)
        row = {"form": "row"}
        self.assertIsNone(best_form.Best.question_loss(None, result, row))
        totals = row["totals"]
        self.assertEqual((totals["lost"], totals["won"], totals["p"]), (3, 0, .25))

    def test_pooled_losses(self):
        self.start("pooled")
        self.assertEqual(self.run_model(), 0)
        choice = self.told()["choice"]
        self.assertEqual(choice["selected"], "down")
        self.assertIn("10", choice["forms"][1]["reason"])

    def test_blank_short_replies(self):
        from fast import right
        from test_compare_replies import both_wordings

        old, new = both_wordings(1000)
        for count in (10, 200):
            for start in (0, 1000):
                for i in range(start, start + count):
                    old[1][i].update(right=False)
                    new[1][i].update(right=False, text="   ")
            result = right.verdict(old, new)
            reason = best_form.Best.question_loss(None, result, {"form": "row"})
            if count == 10:
                self.assertIsNone(reason)
            else:
                self.assertIsNotNone(reason)
                self.assertIn("200 of 1000", reason)
                self.assertNotIn("runtime failed", reason)

    def test_errors_in_one_set(self):
        for errors in (10, 20):
            result = {"sets": {"sums": {"questions": 1000, "errors": {"NEW": errors}}, "only": {"questions": 1000}}}
            row = {"form": "row"}
            with redirect_stdout(StringIO()):
                reason = best_form.Best.question_loss(None, result, row)
            if errors == 10:
                self.assertIsNone(reason)
            else:
                self.assertIn("20 of 1000", reason)
                self.assertIn("sums", reason)

    def test_error_limit(self):
        for errors, winner in [(11, "down"), (10, "row")]:
            self.start(f"errors {errors}")
            self.assertEqual(self.run_model(), 0)
            choice = self.told()["choice"]
            self.assertEqual(choice["selected"], winner)
            self.assertIn(f"{errors} of 1000", self.said.getvalue())

    def test_check_data(self):
        from fast.report import tool

        actual = Path.read_bytes
        before = tool()
        with patch.object(Path, "read_bytes", lambda p: b"[]" if p.name == "texts.json" else actual(p)):
            self.assertNotEqual(tool()["sha256"], before["sha256"])

    def test_short_context(self):
        self.start()
        self.assertEqual(self.run_model("--context", 384), 0)
        self.assertEqual(self.calls(), ["careful"])
        self.assertIn("context", self.told()["choice"]["reason"])

    def test_only_careful_fits(self):
        self.start()
        (self.model / "model.safetensors").write_bytes(b"x" * 1000)
        with patch("shutil.disk_usage", return_value=Namespace(free=1000)):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls(), ["careful"])
        self.assertIn("disk", self.told()["choice"]["reason"])

    def test_checked_type(self):
        from fast.errors import Refused
        from tests.test_original import write_original

        self.start()
        write_original(self.model, "qwen3")
        a = self.parser.parse_args(["model", str(self.model), str(self.new), "--bits", "4"])
        with patch("fast.check_template.check_template", side_effect=Refused("different tool prompt")):
            self.assertIsNone(best_form.type_of(self.model, a))

    def test_template_names(self):
        from contextlib import chdir

        for name in ("plain", "ORIGINAL", "MODEL", "OUTPUT", "./-chat.jinja", "./--chat.jinja"):
            self.start("template")
            (self.folder / "here").mkdir()  # a disk that ignores case takes MODEL for the folder of the model
            with chdir(self.folder / "here"):
                Path(name).write_text("test")
                self.assertEqual(self.run_model("--template", name), 0)

    def test_whole_turn(self):
        self.start("slow turn")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "down")

    def test_pair_timeout(self):
        self.start("pair timeout")
        normal = choose_steps.limit_for

        def limit(words, automatic, cpu_retry):
            if words[0] == "ask" and "row-" in words[1]:
                return 8  # a crowded machine needs seconds to start a child
            return normal(words, automatic, cpu_retry)

        with patch.object(choosing, "free_gpu", return_value=80 << 30), patch.object(choose_steps, "limit_for", limit):
            self.assertEqual(self.run_model("--no-command"), 0)
        choice = self.told()["choice"]
        self.assertEqual(choice["selected"], "careful")
        self.assertIn("in time", choice["reason"])
        self.assertGreater(choice["seconds_by_part"]["read-careful-1 and read-row-1"], 0)
        self.assertGreater(choice["seconds_by_part"]["ask-eight-1"], 0)
        self.assertGreater(choice["seconds_by_part"]["ask-row-1"], 0)
        self.assertEqual(self.calls().count("ask-eight-1"), 1)
        self.assertEqual(self.calls().count("ask-row-1"), 1)
        self.assertNotIn("questions-row-1", self.calls())
        self.assertFalse(Path(str(self.new) + ".work").exists())

    def test_build_measurements(self):
        self.start("measure")
        self.assertEqual(self.run_model(), 0)
        told = self.told()
        self.assertEqual((told["seconds"], told["seconds_by_part"], told["peak_memory_bytes"], told["peak_memory_by_part"], told["process_peaks_bytes"]),
                         (10, {"graph": 3}, 200, {"graph": 100}, [200]))

    def test_late_gpu_failure(self):
        self.start("late")
        self.assertEqual(self.run_model(), 0)
        rows = self.told()["choice"]["forms"]
        self.assertEqual([r["form"] for r in rows], ["careful", "row", "down"])
        self.assertIn("BELOW", rows[1]["reason"])
        self.assertIn("GPU", rows[2]["reason"])
        ending = "\n".join(self.said.getvalue().splitlines()[-4:])
        self.assertIn("row", ending)
        self.assertIn("GPU", ending)
        self.assertNotIn("gPU", ending)
        self.assertNotIn("questions BELOW", ending)

    def test_first_download(self):
        self.start()
        with patch.dict(os.environ, HF_HUB_OFFLINE="0"):
            self.assertEqual(self.run_model(), 0)
        lines = [line for line in self.said.getvalue().splitlines() if "GSM8K" in line]
        self.assertEqual(len(lines), 1)
        for word in ("GitHub", "Hugging Face", "MB"):
            self.assertIn(word, lines[0])

    def test_one_revision(self):
        from fast.find_model import Source

        self.start("no gpu")
        self.model = "owner/model"
        source = Source(self.folder / "model", self.model, "one", read=["model.safetensors"])
        with (patch.object(best_form, "find_model", return_value=source) as find,
              patch.object(choosing, "find_model", return_value=source) as again):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(find.call_count + again.call_count, 1)

    def test_foreign_report(self):
        self.start("stop timing")
        with self.assertRaises(Unusable):
            self.run_model()
        self.report.rename(self.folder / "before")
        self.report.write_text("unrelated")
        with self.assertRaises(Unusable):
            self.run_model()
        self.assertEqual(self.report.read_text(), "unrelated")

    def test_missing_manifest(self):
        self.start()
        with patch.object(choosing.pieces, "SOURCES", self.folder / "absent"):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "careful")

    def test_timeout_falls_back(self):
        self.start()
        with patch("fast.check_opens._timeout", return_value=0):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "careful")
        self.assertIn("time", self.told()["choice"]["reason"])

    def test_stopped_with_neighbour(self):
        from fast import interrupted

        self.start("stop timing")
        neighbour = self.folder / "new.failed.litertlm"
        neighbour.write_bytes(b"theirs")
        with patch.object(best_form.Best, "choose", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.a.command = "model"
        self.assertNotIn("Remove", interrupted.sentence(self.a))
        self.assertFalse(self.told()["changed"])
        self.assertEqual(neighbour.read_bytes(), b"theirs")

    def test_after_failed_install(self):
        self.start("plain again")
        publish = choose_steps.Work.publish

        def stop(work, target, **kw):
            publish(work, target, **kw)
            if target.suffix == ".litertlm":
                raise KeyboardInterrupt

        with patch.object(choose_steps.Work, "publish", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        calls = self.calls()
        self.assertEqual(self.run_model(), 1)
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.told()["exit"], 1)

    def test_preexisting_failed_file(self):
        self.start("plain again")
        neighbour = self.folder / "new.failed.litertlm"
        neighbour.touch()
        self.assertEqual(self.run_model(), 1)
        self.assertEqual(neighbour.read_bytes(), b"")
        self.assertNotEqual(self.told()["output"]["path"], str(neighbour))

    def test_report_after_install_offline(self):
        self.start("no gpu")
        publish = choose_steps.Work.publish

        def stop(work, target, **kw):
            publish(work, target, **kw)
            if target == self.new:
                raise KeyboardInterrupt

        with patch.object(choose_steps.Work, "publish", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        with patch.object(best_form, "find_model", side_effect=Unusable("offline")):
            self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "careful")

    def test_paired_repeats(self):
        from fast import right
        from test_long import replies

        old, new = replies(range(6)), replies(range(6, 11))
        for row in new[1][:6]:
            row["text"] = " "
        result = right.verdict(old, new)
        self.assertEqual(result["word"], "BELOW")
        self.start("none")
        self.learning()
        (self.folder / "scores").write_text(json.dumps({"questions-careful-long": result}))
        self.assertEqual(self.run_model(), 0)
        reason = self.told()["choice"]["reason"]
        self.assertRegex(reason, "visible.*5.*0")
        self.assertNotIn("6", reason)

    def test_blank_long_reply(self):
        from fast import right
        from test_long import replies

        old, new = replies(), replies()
        new[1][0]["text"] = "   "
        with redirect_stdout(StringIO()) as out:
            reason = best_form.Best.question_loss(None, right.verdict(old, new), {"form": "row"})
        for text in (reason, out.getvalue()):
            self.assertIn("visible", text)
            self.assertIn("1 of 40", text)
            self.assertNotIn("runtime failed", text)

    def test_long_error_and_empty_reply(self):
        self.start("none")
        self.learning()
        self.recorded("b")
        scores = self.folder / "scores"
        data = json.loads(scores.read_text())
        score = data["questions-careful-long"]["sets"]["long"]
        score.update(word="OPEN", errors={"NEW": 2, "REFERENCE": 0})
        data["questions-careful-long"]["word"] = "OPEN"
        scores.write_text(json.dumps(data))
        record = choose_steps.Work.record_exit

        def error(work, step, paths):
            if step["key"] == "ask-careful-long":
                with paths["OUTPUT"].open("a") as out:
                    out.write('\n{"set":"long","error":"decode"}\n{"set":"long","text":" "}\n')
            record(work, step, paths)

        with patch.object(choose_steps.Work, "record_exit", error):
            self.assertEqual(self.run_model(), 0)
        self.assertIn("runtime failed on 1", self.said.getvalue())
        self.assertIn("visible reply to 1", self.said.getvalue())

    def test_repeated_replies(self):
        self.start("long lost")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.told()["choice"]["selected"], "down")
        self.assertIn("repeated", self.said.getvalue())
        self.assertEqual(self.calls().count("ask-careful-long"), 1)

    def test_long_alone(self):
        self.start()
        self.assertEqual(self.run_model("--kinds", "long"), 0)
        self.assertNotIn("ask-row-1", self.calls())
        self.assertIn("ask-row-long", self.calls())

    def test_quick_help(self):
        with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit):
            self.parser.parse_args(["model", "--help"])
        help = " ".join(out.getvalue().split())
        self.assertIn("main file", help)
        self.assertIn("if the 8-bit file", help)

    def test_original_timeout_keeps_winner(self):
        self.start()
        limit = choose_steps.limit_for
        self.assertGreater(limit(["original"], True, False) or 0, 0)

        def short(words, automatic, cpu_retry):
            return 0 if words[0] == "original" else limit(words, automatic, cpu_retry)

        with (patch("fast.device_choice.usable", return_value="cuda"), patch("fast.progress.say") as say,
              patch.object(choose_steps, "limit_for", short)):
            self.assertEqual(self.run_model("--no-command"), 0)
        self.assertEqual(self.told()["choice"]["selected"], "row")
        self.assertTrue(any("original" in c.args[0] and "40" in c.args[0] for c in say.call_args_list))
        self.assertTrue(self.a.selection.latest["original-long"]["timeout"])

    def test_loss_explains_the_rule(self):
        row = dict(form="careful", sets={"sums": {"right": 998}}, reference_sets={"sums": {"right": 999}})
        result = dict(sets={"sums": {"questions": 1000}, "long": {"questions": 40, "errors": {"NEW": 1}}})
        with redirect_stdout(StringIO()):
            row["reason"] = best_form.Best.question_loss(None, result, row)
        self.assertIn("1 of 40", best_form.loss_in(row))

    def test_original_template(self):
        self.start()
        template = self.folder / "chat.jinja"
        template.write_text("test")
        with patch("fast.device_choice.usable", return_value="cuda"):
            self.assertEqual(self.run_model("--template", template), 0)
        choice = self.told()["choice"]
        self.assertEqual(choice["selected"], "row")
        self.assertEqual(choice["forms"][0]["original_long"]["template"], str(template))

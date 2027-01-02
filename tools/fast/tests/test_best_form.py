"""`model` without a form: which file comes out, under which names, with which report. Small child processes stand in for the long steps.
Run with python -m unittest tests.test_best_form."""
import argparse
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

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
        self.enterContext(patch.object(best_form, "try_it", return_value=["talk to it"]))

    def start(self, case="first"):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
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

    def test_answers_lost_by_plain_rounding(self):
        self.start("plain")
        self.assertEqual(self.run_model(), 0)
        self.assertEqual(self.calls()[:3], ["careful", "careful-text", "row"])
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
        self.assertEqual({p.name for p in work.rglob("*") if p.is_file()}, {"notes", "other", "steps.json", ".choose.lock"})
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
        self.assertEqual(sides[::2], sides[1::2])

    def test_edit_template(self):
        self.start("stop timing")
        template = self.folder / "outside.jinja"
        for text in ("first", "second"):
            template.write_text(text)
            with self.assertRaises(Unusable):
                self.run_model("--template", template)
            self.report.unlink()
        self.assertEqual(self.calls().count("careful"), 2)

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

        for name in ("ORIGINAL", "MODEL", "OUTPUT", "./-chat.jinja", "./--chat.jinja"):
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
        self.assertGreater(choice["seconds_by_part"]["ask-careful-1 and ask-row-1"], 0)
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

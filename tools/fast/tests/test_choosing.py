"""Exercise the real journal and decision with small child processes."""
import argparse
import errno
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import choose_steps, choosing, publish
from fast.arguments import add_choose_command, choose_forms
from fast.errors import Unusable
from tiny_file import write_tiny_file

CHILD = Path(__file__).with_name("choose_child.py").absolute()


class ChoiceTest(unittest.TestCase):
    def setUp(self):
        parser = argparse.ArgumentParser()
        add_choose_command(parser.add_subparsers())
        self.parser = parser
        self.enterContext(patch.object(choosing, "free_gpu", return_value=None))
        self.enterContext(patch("fast.parallel.available", return_value=80 << 30))
        self.enterContext(patch.object(choose_steps, "program", return_value=[sys.executable, "-B", "-S", CHILD]))
        self.enterContext(redirect_stdout(StringIO()))
        self.start()

    def start(self, case="first"):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, CHOOSE_TEST=str(self.folder)))
        self.model = self.folder / "model"
        self.model.mkdir()
        self.weights = self.model / "model.safetensors"
        self.weights.write_bytes(b"weights")
        (self.folder / "case").write_text(case)
        self.best = self.folder / "best.litertlm"
        self.report = self.folder / "result.json"
        self.work = self.folder / "work"
        self.options = ["choose", str(self.model), str(self.best), "--work", str(self.work), "--json", str(self.report)]

    def run_choice(self, *options):
        a = self.parser.parse_args([*self.options, *map(str, options)])
        self.assertEqual(choosing.run(a), 0)
        return json.loads(self.report.read_text())

    def calls(self):
        return (self.folder / "log").read_text().splitlines()

    def journal(self):
        return json.loads((self.work / "steps.json").read_text())["steps"]

    def save_forms(self, forms="row,down", *options):
        self.saved = self.folder / "forms"
        a = self.parser.parse_args(["choose", str(self.model), str(self.saved), "--for-another-gpu", "--forms", forms,
                                    "--work", str(self.work), *options])
        self.assertEqual(a.run(a), 0)
        self.assertFalse(any(key.startswith("time-") for key in self.calls()))
        return json.loads((self.saved / "forms.json").read_text())

    def time_forms(self, case="first", refused=None, *options, repeats=None):
        from fast.check_opens import Probe

        def probe(path, size, threads, on_cpu=False):
            if path.stem == refused:
                return Probe(None, "No answer.")
            return Probe(True, "Opened.", {"name": "Card", "software": False}, chat="!!!!!!" if path.stem == repeats and not on_cpu else "Rome")

        (self.folder / "case").write_text(case)
        a = self.parser.parse_args(["choose", "--from-folder", str(self.saved), str(self.best), *options])
        before = len(self.calls())
        with patch("fast.check_opens._probe", probe), patch.object(choosing, "find_model", side_effect=AssertionError), redirect_stdout(StringIO()) as out:
            self.assertEqual(a.run(a), 0)
        self.assertTrue(all(k.startswith("time-") for k in self.calls()[before:]))
        return out.getvalue()


class Tests(ChoiceTest):
    def test_loss_with_little_space(self):
        with choose_steps.working(self.work, {}) as work:
            path = self.folder / "result"
            path.write_text('{"word":"BELOW","exit":1}')
            entry = dict(words=["compare"], report=str(path), inputs={}, outputs={}, exit=1, done=False)
            with patch("shutil.disk_usage", return_value=SimpleNamespace(free=63 << 20)):
                work.record_exit(entry, {"OUTPUT": path, "MODEL": self.best})
            self.assertTrue(entry["done"])
            self.assertFalse(entry.get("interrupted"))

    def test_from_folder_has_no_original(self):
        a = self.parser.parse_args(["choose", "--from-folder", str(self.model), str(self.best), "--original-side"])
        with self.assertRaisesRegex(Unusable, "--from-folder"):
            a.run(a)

    def test_arithmetic_needs_both_wordings(self):
        for kinds in ("sums", "only", "en,sums,long"):
            a = self.parser.parse_args([*self.options, "--kinds", kinds])
            with self.assertRaisesRegex(Unusable, "sums,only"):
                choosing.arguments(a)

    def test_folder(self):
        import hashlib

        self.start("folder")
        report = self.save_forms("down,row,fit")
        self.assertEqual(report["model"], str(self.model))
        self.assertIsNone(report["revision"])
        self.assertEqual(report["runtime"], choose_steps.version("litert-lm-api"))
        self.assertEqual([r["form"] for r in report["files"]], ["careful", "down", "row", "fit"])
        for row in report["files"]:
            data = (self.saved / row["file"]).read_bytes()
            self.assertEqual((row["bytes"], row["sha256"]), (len(data), hashlib.sha256(data).hexdigest()))
            if row["form"] != "careful":
                self.assertEqual((row["text"], row["questions"], row["pieces"]), ("CLEAR", "CLEAR", 42))
                self.assertEqual(row["gpu"]["name"], "Server GPU")
                self.assertEqual(row["sets"]["sums"]["right"], 998)
                self.assertEqual(row["reference_sets"]["sums"]["right"], 997)
        self.model.rename(self.folder / "elsewhere")
        out = self.time_forms("faster")
        self.assertIn("counted on Server GPU", out)
        self.assertIn("reply/s", out)
        self.assertIn("time-fit-3-fit", self.calls())
        self.assertEqual(self.best.read_bytes(), (self.saved / "row.litertlm").read_bytes())  # down is first in order, row replies faster
        with self.assertRaisesRegex(Unusable, "already"):
            self.time_forms()

    def test_folder_speed(self):
        for case, winner in (("slow reply", "careful"), ("slow prompt", "careful"), ("slow turn", "careful"),
                             ("a little smaller", "row"), ("faster", "row"), ("noise", "careful")):
            with self.subTest(case=case):
                self.start(case)
                self.save_forms("row")
                self.time_forms(case)
                self.assertEqual(self.best.read_bytes(), (self.saved / (winner + ".litertlm")).read_bytes())

    def test_folder_cut(self):
        self.start("undated")
        day = self.folder / "day"
        day.write_text("2000-01-01")
        with self.assertRaisesRegex(Unusable, "stopped from outside"):
            self.save_forms("down,row")
        self.assertFalse((self.saved / "forms.json").exists())
        before = self.calls()
        day.write_text("today")
        self.save_forms("down,row")
        self.assertEqual(self.calls()[len(before):], ["ask-row-1", "questions-row-1", "ask-row-long", "questions-row-long"])
        self.assertIn("resumed_from", self.journal()[-4])
        calls = self.calls()
        self.save_forms("down,row")
        self.assertEqual(self.calls(), calls)

    def test_folder_cut_before_manifest(self):
        publish = choose_steps.Work.publish

        def cut(work, target, **kwargs):
            if target.name == "forms.json":
                raise KeyboardInterrupt
            publish(work, target, **kwargs)

        with patch.object(choose_steps.Work, "publish", cut), self.assertRaises(KeyboardInterrupt):
            self.save_forms("row", "--json", str(self.report))
        calls = self.calls()
        saved = self.saved / "row.litertlm"
        identity = saved.stat().st_ino
        report = self.save_forms("row", "--json", str(self.report))
        self.assertEqual(self.calls(), calls)
        self.assertEqual(saved.stat().st_ino, identity)
        self.assertEqual(report, json.loads(self.report.read_text()))

    def test_folder_cpu(self):
        for flag in ("--for-another-gpu", "--from-folder"):
            a = self.parser.parse_args(["choose", "M", "N", flag, "--cpu"])
            with self.assertRaisesRegex(Unusable, "--cpu"):
                a.run(a)

    def test_folder_changed(self):
        self.save_forms()
        file = self.saved / "down.litertlm"
        file.write_bytes(b"x" * file.stat().st_size)
        with patch("fast.check_opens.check_opens", side_effect=AssertionError):
            with self.assertRaisesRegex(Unusable, "down.litertlm.*changed"):
                self.time_forms()
            file.unlink()
            with self.assertRaisesRegex(Unusable, "down.litertlm.*missing"):
                self.time_forms()
            with patch.object(choose_steps, "version", return_value="other"), self.assertRaisesRegex(Unusable, "LiteRT-LM.*other"):
                self.time_forms()
        self.assertFalse(self.best.exists())

    def test_folder_gpu(self):
        self.save_forms()
        with self.assertRaisesRegex(Unusable, "GPU.*careful.litertlm"):
            self.time_forms(refused="careful")
        self.assertFalse(self.best.exists())
        self.assertIn("GPU could not open row.litertlm", self.time_forms(refused="row"))
        self.assertNotIn("time-row-1-careful", self.calls())
        self.assertEqual(self.best.read_bytes(), (self.saved / "down.litertlm").read_bytes())

    def test_folder_overflow(self):
        self.save_forms()
        said = self.time_forms(repeats="row")
        self.assertIn("row.litertlm failed on the GPU: asked in a chat, the file answers '!!!!!!'", said)
        self.assertNotIn("could not open", said)
        self.assertNotIn("time-row-1-careful", self.calls())

    def test_folder_unnamed_adapter(self):
        from fast.check_opens import Probe

        self.save_forms("down,row")
        (self.folder / "case").write_text("faster")
        a = self.parser.parse_args(["choose", "--from-folder", str(self.saved), str(self.best)])
        with patch("fast.check_opens._probe", side_effect=lambda path, *_: Probe(
                True, "Opened.", {"name": None if path.stem == "row" else "Card", "software": False})):
            self.assertEqual(a.run(a), 0)
        self.assertNotIn("time-row-1-careful", self.calls())
        self.assertEqual(self.best.read_bytes(), (self.saved / "down.litertlm").read_bytes())

    def test_folder_fileless_software_row(self):
        from fast.form_folder import manifest

        self.start("early")
        report = self.save_forms()
        row = next(r for r in report["files"] if "file" not in r)
        row["gpu"] = {"name": "Software", "software": True}
        (self.saved / "forms.json").write_text(json.dumps(report))
        self.assertEqual(manifest(self.saved), report)
        next(r for r in report["files"][1:] if "file" in r)["gpu"] = row["gpu"]
        (self.saved / "forms.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(Unusable, "complete record"):
            manifest(self.saved)

    def test_folder_no_clear(self):
        self.start("none")
        with redirect_stdout(StringIO()) as out:
            rows = self.save_forms()["files"]
        self.assertIn("only careful.litertlm", out.getvalue())
        self.assertEqual(sorted(p.name for p in self.saved.iterdir()), ["careful.litertlm", "forms.json"])
        for row in rows[1:]:
            self.assertIn("BELOW", row["reason"])
            self.assertNotIn("file", row)
        self.time_forms()
        self.assertEqual(self.best.read_bytes(), (self.saved / "careful.litertlm").read_bytes())

    def test_folder_early_stop(self):
        self.start("early")
        rows = self.save_forms()["files"]
        self.assertEqual(rows[1]["stopped"]["stopped"], 40)
        self.assertNotIn("questions-row-1", self.calls())
        self.assertFalse((self.saved / "row.litertlm").exists())
        self.assertTrue((self.saved / "down.litertlm").is_file())
        self.assertTrue(self.journal()[1]["removed"])

    def test_different_benchmark_gpus(self):
        self.start("faster")
        cards = [dict(name=name, software=False) for name in "AAAAAB"]
        with patch("fast.check_answers._adapter", side_effect=cards), self.assertRaisesRegex(Unusable, "GPU"):
            self.run_choice("--forms", "row")
        self.assertFalse(self.best.exists())

    def test_pair_and_benchmarks(self):
        self.start("pair lost")
        with patch.object(choosing, "free_gpu", return_value=80 << 30), patch("fast.progress.say") as say:
            result = self.run_choice()
        self.assertIn("together  ask-careful-1 and ask-row-1", [c.args[0] for c in say.call_args_list])
        active, pairs = set(), []
        for line in (self.folder / "events").read_text().splitlines():
            what, key = line.split()
            if what == "end":
                active.remove(key)
            else:
                if active:
                    pairs.append(active | {key})
                active.add(key)
        self.assertFalse(active)
        parts = result["seconds_by_part"]
        self.assertGreater(parts["ask-careful-1 and ask-row-1"], 0)
        self.assertAlmostEqual(sum(parts.values()), sum(step["seconds"] - step.get("overlap_seconds", 0) for step in self.journal()))
        self.assertEqual(pairs, [{"read-careful-1", "read-row-1"}, {"ask-careful-1", "ask-row-1"},
                                 {"ask-careful-long", "ask-down-long"}])
        self.assertEqual(result["selected"], "down")
        self.assertEqual(self.calls().count("ask-careful-1"), 1)
        before = self.calls()
        self.assertEqual(self.run_choice(), result)
        self.assertEqual(self.calls(), before)
        self.start("lost")
        serial = self.run_choice()
        self.assertEqual(result["files"], serial["files"])
        self.assertEqual(result["sha256"], serial["sha256"])

    def test_pair_cut(self):
        for stopped in (None, "ask-row-1", "ask-careful-1"):
            with self.subTest(stopped=stopped):
                self.cut_pair(stopped)

    def cut_pair(self, stopped):
        self.start("pair cut " + stopped if stopped else "pair cut")
        actual = choose_steps.time.sleep
        cut = False

        def stop(seconds):
            nonlocal cut
            saved = len(list(self.folder.glob("*.saved")))
            if not cut and saved and saved + sum(s["done"] for s in self.journal()[-2:]) == 2:
                cut = True
                with self.assertRaisesRegex(Unusable, "Another run"):
                    self.run_choice()
                raise KeyboardInterrupt
            actual(seconds)

        with patch.object(choosing, "free_gpu", return_value=80 << 30):
            with patch.object(choose_steps.time, "sleep", stop), self.assertRaises(KeyboardInterrupt):
                self.run_choice()
            old = self.journal()[-2:]
            old = [s for s in old if not s["done"]]
            self.assertEqual(len(old), 1 if stopped else 2)
            self.assertTrue(all(s["interrupted"] for s in old))
            (self.folder / "case").write_text("pair resume")
            self.assertEqual(self.run_choice()["selected"], "row")
        new = [s for s in self.journal() if "resumed_from" in s]
        if stopped:
            self.assertEqual(self.calls().count("ask-row-1") + self.calls().count("ask-careful-1"), 3)
        for a, b in zip(old, new):
            part = a["report"] + ".part"
            self.assertEqual(b["resumed_from"], {part: a["outputs"][part]["sha256"]})
            self.assertEqual((b["attempt"], b["done"]), (1, True))
        calls = self.calls()
        self.run_choice()
        self.assertEqual(self.calls(), calls)

    def test_cut_after_one_time_was_saved(self):
        self.start("pair")
        record = choose_steps.Work.record_exit

        def cut(work, step, paths):
            record(work, step, paths)
            if "together" in step:
                raise RuntimeError("cut")

        with (patch.object(choosing, "free_gpu", return_value=80 << 30),
              patch.object(choose_steps.Work, "record_exit", cut), self.assertRaises(RuntimeError)):
            self.run_choice()
        pair = self.journal()[-2:]
        self.assertTrue(any(s.get("overlap_seconds") for s in pair))
        missing, = [s for s in pair if not s["done"]]
        parts = self.run_choice()["seconds_by_part"]
        solo, = [s for s in self.journal() if s["key"] == missing["key"] and s["done"]]
        self.assertEqual(parts.get(solo["key"]), solo["seconds"])

    def test_pair_failure(self):
        self.start("pair retry")
        with patch.object(choosing, "free_gpu", return_value=80 << 30):
            self.assertEqual(self.run_choice()["selected"], "row")
        self.assertEqual(self.calls().count("ask-careful-1"), 1)
        self.assertEqual(self.calls().count("ask-row-1"), 2)
        self.assertIn("--against", next(s["command"] for s in self.journal() if s["key"] == "ask-row-1" and s["done"]))
        self.start("pair fail")
        with patch.object(choosing, "free_gpu", return_value=80 << 30):
            for _ in range(2):
                with self.assertRaisesRegex(Unusable, "ask-careful-1 stopped twice"):
                    self.run_choice()
        self.assertEqual(self.calls().count("ask-careful-1"), 2)
        self.assertNotIn("questions-row-1", self.calls())
        self.assertTrue(next(s for s in self.journal() if s["key"] == "ask-row-1")["cancelled"])

    def test_joint_stop_and_next_form(self):
        self.start("joint")
        with patch.object(choosing, "free_gpu", return_value=80 << 30):
            result = self.run_choice()
        self.assertEqual((result["selected"], result["files"][1]["stopped"]["stopped"]), ("down", 40))
        reference, resumed = [s for s in self.journal() if s["key"] == "ask-careful-1"]
        self.assertIn(reference["report"], resumed["resumed_from"])
        self.assertNotIn("questions-row-1", self.calls())
        before = self.calls()
        self.assertEqual(self.run_choice(), result)
        self.assertEqual(self.calls(), before)

    def test_little_or_unknown_memory(self):
        for free in (None, 1 << 30):
            self.start("pair")
            with patch.object(choosing, "free_gpu", return_value=free):
                self.assertEqual(self.run_choice()["selected"], "row")
            self.assertFalse(any("together" in step for step in self.journal()))
            self.assertIn("--against", self.journal()[-2]["command"])

    def test_int8_cache_in_model_commands(self):
        self.start("none")
        self.run_choice("--kv-cache", "int8")
        builds = [s for s in self.journal() if s["words"][0] == "model"]
        self.assertEqual([s["key"] for s in builds], ["careful", "row", "down", "fit"])
        for step in builds:
            self.assertIn("--kv-cache int8", step["command"])
            self.assertIn(str(choosing.SAMPLE.absolute()), step["inputs"])
        with self.assertRaises(Unusable):
            self.run_choice()

    def test_first(self):
        found = self.run_choice("--think", "--kinds", "ko,ar")
        self.assertEqual(found["selected"], "row")
        self.assertEqual(found["files"][1]["sets"]["sums"]["right"], 998)
        steps = self.journal()
        self.assertEqual([s["key"].split("-")[-1] for s in steps[2:8]], ["careful", "row"] * 3)
        for s in steps:
            self.assertTrue(s["done"] and s["inputs"] and s["outputs"] and s["tool"] and s["runtime"])
            if s["key"].startswith("ask"):
                self.assertIn("--think --tokens 3000", s["command"])
            if s["key"].startswith("pieces"):
                self.assertIn("--kinds ko,ar", s["command"])
        self.assertEqual(self.run_choice("--think", "--kinds", "ko,ar"), found)
        self.assertEqual(len(self.calls()), len(steps))

    def test_falls_and_next_holds(self):
        for case, last in [("checks", "row"), ("refused", "row"), ("unsupported", "row"), ("speed", "time-row-3-row"), ("text", "text-row-1"),
                           ("void", "text-row-1"), ("lost", "questions-row-1"), ("twice", "questions-row-2")]:
            with self.subTest(case=case):
                self.start(case)
                result = self.run_choice()
                self.assertEqual(result["selected"], "down")
                calls = self.calls()
                self.assertEqual(calls[calls.index("down") - 1], last)
                self.assertEqual(calls.count("ask-careful-1"), 1)
                self.assertEqual(len(list(self.work.rglob("*.litertlm"))), 2)
                self.assertEqual(result, self.run_choice())
                self.assertEqual(calls, self.calls())

    def test_questions_end_early(self):
        """A form that has lost for certain is dropped without the rest of its questions and without a comparison."""
        self.start("early")
        result = self.run_choice()
        row = result["files"][1]
        self.assertEqual((result["selected"], row["questions"], row["stopped"]["stopped"]), ("down", "BELOW", 40))
        self.assertIn("questions BELOW after 40 of 2000. NEW lost 6 answers", row["reason"])
        calls = self.calls()
        self.assertEqual(calls[calls.index("down") - 1], "ask-row-1")
        self.assertNotIn("questions-row-1", calls)
        self.assertEqual(result, self.run_choice())
        self.assertEqual(calls, self.calls())

    def test_name_through_a_parent_folder(self):
        self.start("checks")
        (self.folder / "here").mkdir()
        new = self.folder / "here" / ".." / "best.litertlm"
        a = self.parser.parse_args(["choose", str(self.model), str(new), "--json", str(self.report)])
        self.assertEqual(choosing.run(a), 0)
        self.assertEqual(json.loads(self.report.read_text())["selected"], "down")
        self.assertTrue(self.best.is_file())
        self.assertEqual(len(list((self.folder / "best.litertlm.work").rglob("*.litertlm"))), 2)

    def test_plain_rounding_loses_answers(self):
        for more, left in ((), 2), (("--keep-all",), 3):
            self.start("plain")
            result = self.run_choice(*more)
            calls, steps = self.calls(), self.journal()
            self.assertEqual(calls[:4], ["careful", "careful-text", "row", "time-row-1-careful"])
            self.assertEqual(result["selected"], "row")
            self.assertEqual({k: result["files"][0][k] for k in ("form", "bytes", "rounding", "plain")},
                             {"form": "careful", "bytes": 100, "rounding": "text", "plain": "careful lost 28 sums"})
            self.assertNotIn("--rounding", steps[0]["command"])
            self.assertIn("--rounding text --scales 32 ", steps[1]["command"])
            sample = str(choosing.SAMPLE.absolute())
            self.assertEqual([sample in s["inputs"] for s in steps[:2]], [False, True])
            self.assertEqual(["--sums-first" in s["words"] for s in steps[:3]], [True, False, True])  # the last yardstick gets every check
            caches = [s["command"].split("--original-side ")[1].split()[0] for s in steps[:3]]
            self.assertEqual(len(set(caches)), 1)
            self.assertEqual(steps[3]["inputs"], {steps[1]["model"]: result["files"][0]["sha256"]})
            self.assertEqual(len(list(self.work.rglob("*.litertlm"))), left)
            self.assertEqual(self.run_choice(*more), result)
            self.assertEqual(self.calls(), calls)

    def test_no_second_yardstick(self):
        for case, calls, said in [("plain again", ["careful", "careful-text"], "careful-text lost 28 sums"), ("plain weights", ["careful"], "weights")]:
            self.start(case)
            for _ in range(2):
                with patch("fast.choosing.progress.say") as say:
                    self.assertEqual(choosing.run(self.parser.parse_args(self.options)), 1)
                self.assertEqual(say.call_args.args[0], f"The careful file did not pass: {said}")
                self.assertEqual(self.calls(), calls)
                self.assertEqual(len(list(self.work.rglob("*.litertlm"))), 1)
            self.assertFalse(self.best.exists() or self.report.exists())

    def test_stop_around_the_removal(self):
        for where, name in (choosing.Choice, "discard"), (Path, "unlink"), (choose_steps, "sync_folder"):
            self.start("plain")
            if name == "sync_folder":  # the file is gone, the record does not say so yet
                sync = choose_steps.sync_folder
                patched = patch.object(where, name, side_effect=lambda f: sync(f) if f == self.work.resolve() or any(f.glob("*.litertlm")) else self.fail_with_stop())
            else:
                patched = patch.object(where, name, side_effect=KeyboardInterrupt)
            with patched, self.assertRaises(KeyboardInterrupt):
                self.run_choice()
            self.assertEqual(self.calls(), ["careful"])
            self.assertEqual(self.run_choice()["selected"], "row")
            self.assertEqual(self.calls()[:3], ["careful", "careful-text", "row"])
            self.assertTrue(self.journal()[0]["removed"])

    def fail_with_stop(self):
        raise KeyboardInterrupt

    def test_shortest_way_in_the_estimate(self):
        seen = []

        def show(cost):
            remaining, _ = cost.estimate()
            seen.append((cost.soon, remaining))

        with patch.object(choosing.Cost, "show", show):
            self.assertEqual(self.run_choice()["selected"], "row")
        self.assertTrue(all(soon <= remaining for soon, remaining in seen))
        self.assertLess(seen[0][0], seen[0][1] / 2)
        self.assertEqual(seen[-1][0], 0)
        self.assertGreater(seen[-1][1], 0)

    def test_second_yardstick_in_the_estimate(self):
        seen = []

        def show(cost):
            whole, name = cost.estimate()[0], cost.careful
            cost.careful = None
            seen.append((name, whole - cost.estimate()[0]))
            cost.careful = name

        self.start("plain")
        with patch.object(choosing.Cost, "show", show):
            self.run_choice()
        waiting = [more for name, more in seen if name == "careful-text"]
        self.assertGreater(waiting[0], 0)
        self.assertEqual(waiting[-1], 0)
        self.assertIsNone(seen[-1][0])

    def test_more(self):
        for case, label in (("open", "questions"), ("more", "text")):
            self.start(case)
            item = self.run_choice()["files"][1]
            self.assertEqual(item[label + "_history"], ["OPEN", "CLEAR"])
            self.assertIn(label + "-row-2", self.calls())
            if case == "open":
                self.assertIn("--sets sums2,only2", self.journal()[-5]["command"])
                self.assertEqual(self.journal()[-4]["command"].count(".replies"), 4)
                self.assertEqual(self.journal()[-1]["command"].count(".replies"), 6)

    def test_none(self):
        self.start("none")
        self.assertEqual(self.run_choice()["selected"], "careful")
        self.assertTrue(self.best.read_bytes().startswith(b"careful"))
        calls = self.calls()
        self.run_choice()
        self.assertEqual(self.calls(), calls)
        self.assertEqual(len(list(self.work.rglob("*.litertlm"))), 1)

    def test_options(self):
        self.assertEqual(self.run_choice("--first", 1, "--cpu", "--forms", "fit", "--keep-all")["selected"], "careful")
        self.assertEqual(len(list(self.work.rglob("*.litertlm"))), 2)
        self.assertIn("--path cpu --no-gpu", self.journal()[1]["command"])
        self.assertIn("--first 1", self.journal()[-2]["command"])
        self.start()
        self.assertEqual(self.run_choice("--hours", ".00001")["selected"], "careful")
        self.assertEqual(self.calls(), ["careful"])

    def test_trusted(self):
        old = self.folder / "trusted.litertlm"
        write_tiny_file(old)
        with redirect_stdout(StringIO()) as out:
            result = self.run_choice("--from", old, "--hours", 0, "--cpu")
        self.assertEqual(result["selected"], "careful")
        self.assertEqual(self.best.read_bytes(), old.read_bytes())
        self.assertFalse(self.journal())
        self.assertRegex(out.getvalue().splitlines()[-1], "Chose the file you gave.*no comparison ran")

    def test_bad_container(self):
        old = self.folder / "trusted.litertlm"
        old.write_bytes(b"old")
        with self.assertRaisesRegex(Unusable, "LiteRT-LM"):
            self.run_choice("--from", old, "--hours", 0)
        self.assertFalse(self.best.exists() or self.work.exists())

    def test_trusted_gpu(self):
        old = self.folder / "trusted.litertlm"
        write_tiny_file(old)
        self.assertEqual(self.run_choice("--from", old, "--hours", 0)["selected"], "careful")
        self.assertEqual(self.best.read_bytes(), old.read_bytes())
        self.assertEqual(self.calls(), ["time-careful"])
        self.start("bad time-careful")
        with self.assertRaisesRegex(Unusable, "GPU.*--cpu.*--from"):
            self.run_choice("--from", old, "--hours", 0)
        self.assertFalse(self.best.exists())

    def test_crash(self):
        self.start("once")
        self.run_choice()
        self.assertEqual(self.calls().count("careful"), 2)
        self.start("crash")
        for _ in range(2):
            with self.assertRaisesRegex(Unusable, "twice"):
                self.run_choice()
        self.assertEqual(self.calls(), ["careful", "careful"])

    def test_tries_after_stops(self):
        @contextmanager
        def child(command, **kwargs):
            event = next(events)
            if event == "stop":
                raise KeyboardInterrupt
            if event == "gone":
                raise RuntimeError
            if event == "full":
                raise OSError(errno.ENOSPC, "No space left on device")
            report = Path(command[-1])
            if event == "report":
                report.write_text(json.dumps({"exit": 2, "why_not": "No space left on device"}))
            if event == "partial":
                report.write_text('{"why_not": "The disk is full')
            if event in ("ok", "no verdict"):
                Path(command[-2]).write_bytes(b"model")
                report.write_text('{"exit": 0, "test": {"passed": true}}' if event == "ok" else '{"exit": 0}')
            free = 0 if event == "little" else 1 << 40
            yield SimpleNamespace(wait=lambda: disk.configure_mock(return_value=SimpleNamespace(free=free)) or {
                "ok": 0, "no verdict": 0, "signal": -15, "caught": 143, "crash": -11, "killed": -9, "report": 2}.get(event, 4))

        def run():
            with choose_steps.working(self.work, {}) as work:
                return work.step("run", ["model", "MODEL", "OUTPUT"])

        stops = {"stop": KeyboardInterrupt, "gone": RuntimeError, "full": Unusable, "report": Unusable, "partial": Unusable,
                 "little": Unusable, "signal": Unusable, "caught": Unusable}
        disk = self.enterContext(patch.object(choose_steps.shutil, "disk_usage"))
        self.enterContext(redirect_stderr(StringIO()))
        with patch.object(choose_steps, "_own_process", child), patch.object(choose_steps, "tool", return_value={"sha256": "same"}):
            for stop, error in stops.items():
                for failures in (0, 1):
                    for count in (1, 2, 3):
                        with self.subTest(stop=stop, failures=failures, count=count):
                            self.start()
                            end = ["fault"] * (2 - failures) if count == 2 else ["ok"]
                            events = iter(["fault"] * failures + [stop] * count + end)
                            for _ in range(count):
                                with self.assertRaises(error):
                                    run()
                            if end == ["ok"]:
                                self.assertTrue(run()["done"])
                            else:
                                for _ in range(2):
                                    with self.assertRaisesRegex(Unusable, "twice"):
                                        run()
                            attempts = [1] * failures + [1 + failures] * (count + 1) + ([2] if len(end) == 2 else [])
                            self.assertEqual([s["attempt"] for s in self.journal()], attempts)
            for end in "crash", "killed", "no verdict":
                with self.subTest(end=end):
                    self.start()
                    events = iter([end, end])
                    with self.assertRaisesRegex(Unusable, "twice"):
                        run()

    def test_stop_at_each_step(self):
        for case in "open", "plain":
            with self.subTest(case=case):
                self.stop_at_each_step(case)

    def stop_at_each_step(self, case):
        self.start(case)
        expected = self.run_choice()
        calls = self.calls()
        self.start(case)
        actual = choose_steps._own_process

        (self.folder / "resuming").touch()

        @contextmanager
        def stop(command, **kwargs):
            step = self.journal()[-1]
            if not any(s["key"] == step["key"] for s in self.journal()[:-1]):
                with actual(command, env=kwargs.pop("env", os.environ) | {"CHOOSE_STOP": "yes"}, **kwargs) as process:
                    deadline = time.monotonic() + 10
                    while not (Path(step["folder"]) / "running").exists():
                        self.assertIsNone(process.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.01)
                    raise KeyboardInterrupt
            with actual(command, **kwargs) as process:
                yield process

        with patch.object(choose_steps, "_own_process", stop):
            for _ in calls:
                with self.assertRaises(KeyboardInterrupt):
                    self.run_choice()
            self.assertEqual(self.run_choice()["selected"], expected["selected"])
        self.assertEqual(self.calls(), calls)
        self.assertEqual([s["key"] for s in self.journal() if s["done"]], calls)

    def test_changed_input(self):
        with patch.object(choosing.Choice, "time_pair", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_choice()
        self.weights.write_bytes(b"other")
        self.run_choice()
        self.assertEqual(self.calls()[:4], ["careful", "row"] * 2)

    def test_no_room_or_occupied(self):
        with patch("fast.choosing.shutil.disk_usage") as disk:
            disk.return_value.free = 0
            with self.assertRaisesRegex(Unusable, "free"):
                self.run_choice()
        self.best.write_bytes(b"mine")
        with self.assertRaisesRegex(Unusable, "already"):
            self.run_choice()
        self.assertEqual(self.best.read_bytes(), b"mine")
        self.start()
        with patch.object(choosing.Choice, "time_pair", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_choice()
        path = Path(self.journal()[-1]["model"])
        path.write_bytes(b"mine")
        with self.assertRaisesRegex(Unusable, "changed"):
            self.run_choice()
        self.assertEqual(path.read_bytes(), b"mine")

    def test_speed_beyond_noise(self):
        for case, chosen in [("faster", "row"), ("noise", "down")]:
            self.start(case)
            self.assertEqual(self.run_choice()["selected"], chosen)

    def test_failed_benchmark(self):
        for forms, chosen in (("row,down", "down"), ("row", "careful")):
            with self.subTest(forms=forms):
                self.start("bad time-row-2-row")
                result = self.run_choice("--forms", forms)
                self.assertEqual(result["selected"], chosen)
                self.assertIn("benchmark", result["files"][1]["reason"])
                self.assertEqual(self.calls().count("time-row-2-row"), 2)
                calls = self.calls()
                self.assertEqual(self.run_choice("--forms", forms), result)
                self.assertEqual(self.calls(), calls)
        self.start("bad time-row-1-careful")
        for _ in range(2):
            with self.assertRaisesRegex(Unusable, "careful.*GPU"):
                self.run_choice()
        self.assertEqual(self.calls().count("time-row-1-careful"), 2)
        self.assertFalse(self.best.exists())

    def test_stopped_benchmark(self):
        self.start("stop timing")
        for _ in range(3):
            with self.assertRaisesRegex(Unusable, "stopped from outside"):
                self.run_choice()
        (self.folder / "case").write_text("first")
        self.assertEqual(self.run_choice()["selected"], "row")
        self.assertEqual(self.calls().count("time-row-1-row"), 4)

    def test_gpu_refused(self):
        self.start("no gpu")
        with self.assertRaisesRegex(Unusable, "GPU.*unsupported operators.*--cpu.*--from") as caught:
            self.run_choice("--hours", 0)
        path = Path(self.journal()[0]["model"])
        self.assertTrue(path.is_file())
        self.assertIn(str(path), str(caught.exception))
        self.assertFalse(self.best.exists() or self.report.exists())
        self.assertEqual(self.run_choice("--hours", 0, "--cpu")["selected"], "careful")

    def test_gpu_not_asked(self):
        self.start("not asked")
        self.assertEqual(self.run_choice("--hours", 0)["selected"], "careful")
        self.assertEqual(self.calls(), ["careful", "time-careful"])

    def test_changed_during_copy(self):
        publish = choose_steps.Work.publish

        def change(work, target, **kwargs):
            if target == self.best:
                kwargs["source"].write_bytes(b"changed")
            publish(work, target, **kwargs)

        with patch.object(choose_steps.Work, "publish", change), self.assertRaisesRegex(Unusable, "changed"):
            self.run_choice("--hours", 0)
        self.assertFalse(self.best.exists() or self.report.exists())

    def test_without_links(self):
        with patch("os.link", side_effect=OSError(errno.EPERM, "No hard links")):
            result = self.run_choice("--hours", 0)
            self.assertEqual(self.best.read_bytes(), Path(self.journal()[0]["model"]).read_bytes())
            self.assertEqual(self.run_choice("--hours", 0), result)
        self.assertFalse(list(self.folder.glob(".choose-*")))

    def test_only_empty_reservations(self):
        link, reserve = os.link, os.open

        def limited(old, new):
            if self.work in Path(new).parents:
                return link(old, new)
            raise OSError(errno.ENOTSUP, "No hard links")

        def refuse(path, *args, **kwargs):
            if path == self.best:
                raise PermissionError(errno.EACCES, "Cannot reserve this name")
            return reserve(path, *args, **kwargs)

        with (patch("os.link", limited), patch.object(publish, "exclusive_move", publish.claimed_move),
              patch("os.symlink", side_effect=OSError(errno.ENOTSUP, "No symbolic links"))):
            with patch("os.open", refuse), self.assertRaises(Unusable) as why:
                self.run_choice("--hours", 0)
            self.assertIn(self.journal()[0]["model"], str(why.exception))
            self.assertEqual(self.run_choice("--hours", 0)["selected"], "careful")
            self.assertEqual(self.best.read_bytes(), Path(self.journal()[0]["model"]).read_bytes())
            self.assertEqual(self.calls(), ["careful"])

    def test_other_writer_during_choice(self):
        link = os.link

        def compete(old, new):
            if new == self.best:
                self.best.write_bytes(b"theirs")
            link(old, new)

        for attempt in range(2):
            with self.subTest(attempt=attempt), patch("os.link", compete), self.assertRaises(Unusable) as why:
                self.run_choice("--hours", 0)
            self.assertIn(f"{self.best} is there already. Move that file away and repeat the same command.", str(why.exception))
            self.assertIn(self.journal()[0]["model"], str(why.exception))
            self.assertEqual(self.best.read_bytes(), b"theirs")
        self.best.rename(self.folder / "other")
        self.assertEqual(self.run_choice("--hours", 0)["selected"], "careful")
        self.assertEqual(self.calls(), ["careful"])

    def test_cpu_attention_in_guide(self):
        guide = (CHILD.parents[1] / "CHOOSE.md").read_text(encoding="utf-8")
        sentence = guide.split("With `--cpu`", 1)[1].split(".")[0]
        self.assertIn("`fit` first", sentence)
        self.assertIn("where possible", sentence)
        self.assertLessEqual(len(sentence.split()), 11)

    def test_resource_is_not_a_refusal(self):
        self.start("resource")
        with self.assertRaisesRegex(Unusable, "stopped twice"):
            self.run_choice()
        self.assertEqual(self.calls(), ["careful", "row", "row"])
        self.assertFalse(self.best.exists())

    def test_earlier_decision_and_foreign_file(self):
        self.start("speed")
        self.run_choice()
        removed = Path(self.journal()[1]["removed"])
        removed.write_bytes(b"someone else's file")
        with self.assertRaisesRegex(Unusable, "changed"):
            self.run_choice()
        self.assertEqual(removed.read_bytes(), b"someone else's file")

    def test_work_folder(self):
        self.work.mkdir()
        (self.work / "report.json").write_bytes(b"mine")
        with self.assertRaisesRegex(Unusable, "empty"):
            self.run_choice()
        self.start()
        with patch.object(choosing.Choice, "time_pair", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_choice()
        with self.assertRaisesRegex(Unusable, "same command"):
            self.run_choice("--think")
        (self.work / "steps.json").write_text("{")
        with self.assertRaisesRegex(Unusable, "Check the record"):
            self.run_choice()

    def test_forms(self):
        for names in ("row,row", "a", "row,fit,down,row"):
            with self.assertRaises(argparse.ArgumentTypeError):
                choose_forms(names)
        a = self.parser.parse_args([*self.options, "--forms", "down,fit,row"])
        self.assertEqual(choosing.recipes(a), ["down", "fit", "row"])
        self.assertIn("row,down:32", choosing.settings(a, "down"))
        self.assertIn("attention.rows", choosing.settings(a, "row"))
        self.assertNotIn("--spread", choosing.settings(a, "fit"))
        a = self.parser.parse_args([*self.options, "--cpu"])
        self.assertEqual(choosing.recipes(a)[0], "fit")
        self.assertNotIn("attention.rows", choosing.settings(a, "row"))

    def test_changed_settings(self):
        for options in ([], ["--forms", "row"]):
            a = self.parser.parse_args([*self.options, *options])
            a.turns = a.rows = False
            with patch("fast.progress.say") as say:
                flags = choosing.settings(a, choosing.recipes(a)[0])
            self.assertNotIn("--spread", flags)
            self.assertNotIn("attention.rows", flags)
            say.assert_called_once()
            self.assertRegex(say.call_args.args[0], r"row.*--spread.*without attention\.rows")

    def test_changed_trusted_file(self):
        old = self.folder / "trusted.litertlm"
        write_tiny_file(old)
        with patch.object(choosing.Choice, "compare", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_choice("--from", old)
        write_tiny_file(old, seed=1)
        given = old.read_bytes()
        self.assertEqual(self.run_choice("--from", old)["selected"], "row")
        self.assertNotIn("careful", self.calls())
        self.assertEqual(self.calls().count("row"), 1)
        self.assertEqual(self.calls().count("time-row-1-careful"), 2)
        self.assertEqual(self.calls().count("time-row-1-row"), 1)
        self.assertEqual(old.read_bytes(), given)

    @unittest.skipUnless(os.name == "posix", "Only POSIX syncs folders.")
    def test_sync_before_journal(self):
        synced = []
        save = choose_steps.Work.save

        def sync(fd):
            stat = os.fstat(fd)
            synced.append([stat.st_dev, stat.st_ino])

        def check(work):
            if work.data["steps"] and (step := work.data["steps"][-1])["done"]:
                folder = choose_steps.identity(Path(step["folder"]))
                self.assertIn(folder, synced)
                for record in step["outputs"].values():
                    self.assertIn(record["id"], synced[:synced.index(folder)])
            save(work)

        with patch("os.fsync", sync), patch.object(choose_steps.Work, "save", check):
            self.run_choice("--hours", 0)

    def test_missing_output(self):
        for field in ("report", "model"):
            with self.subTest(field=field):
                self.start()
                result = self.run_choice("--hours", 0)
                Path(self.journal()[0][field]).unlink()
                self.assertEqual(self.run_choice("--hours", 0), result)
                self.assertEqual(self.calls(), ["careful", "careful"])
        Path(self.journal()[-1]["report"]).unlink()
        Path(self.journal()[-1]["model"]).write_bytes(b"wrong")
        with self.assertRaisesRegex(Unusable, "changed"):
            self.run_choice("--hours", 0)

    def test_dated_replies(self):
        for case in ("dated", "open", "undated"):
            with self.subTest(case=case):
                self.start(case)
                day = self.folder / "day"
                day.write_text("2000-01-01")
                with self.assertRaises(Unusable):
                    self.run_choice()
                day.write_text("today")
                self.assertEqual(self.run_choice()["selected"], "row")
                asks = [s for s in self.journal() if s["words"][0] == "ask" and not s["key"].endswith("-long")]
                self.assertEqual("resumed_from" in asks[-1], case == "undated")
                self.assertEqual(self.calls().count("ask-careful-1"), 1 if case == "undated" else 2)
                calls = self.calls()
                self.run_choice()
                self.assertEqual(self.calls(), calls)

    def test_download(self):
        from fast.find_model import Source

        self.start("download")
        self.weights.rename(self.folder / "fixture")
        self.options[1] = "owner/model"
        source = Source(self.model, "owner/model", "pinned", sizes={self.weights.name: 7}, read=[self.weights.name])
        with patch.object(choosing, "find_model", return_value=source):
            self.run_choice()
            self.run_choice()
        self.assertEqual(self.calls().count("careful"), 1)
        first = self.journal()[0]
        self.assertIn("owner/model@pinned", first["command"])
        self.assertEqual(len(first["inputs"][str(self.weights)]), 64)

    def test_version_change(self):
        self.run_choice()
        with patch.object(choose_steps, "tool", return_value={"sha256": "other"}), self.assertRaisesRegex(Unusable, "tool changed"):
            self.run_choice()

    def test_remaining_after_resume(self):
        options = ["--forms", "row", "--first", "2"]
        with patch.object(choosing.Choice, "asking", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_choice(*options)
        a = self.parser.parse_args([*self.options, *options])
        words = choosing.arguments(a)
        with choose_steps.working(self.work, words) as work:
            cost = choosing.Choice(a, work).cost
            remaining, form = cost.estimate()
            self.assertAlmostEqual(remaining, 16 + 4 * (100 / 500 + 1024 / 100))
            self.assertGreater(form, remaining)
        self.run_choice(*options)
        with choose_steps.working(self.work, words) as work:
            self.assertEqual(choosing.Choice(a, work).cost.estimate()[0], 0)


class Memory(unittest.TestCase):
    def test_memory_sources(self):
        with patch.object(choosing.sys, "platform", "darwin"), patch.object(choosing.platform, "machine", return_value="arm64"):
            with patch("subprocess.check_output", return_value="(page size of 16384 bytes)\nPages free: 12345."):
                self.assertEqual(choosing.free_gpu(), 12345 * 16384)
        with patch.object(choosing.sys, "platform", "linux"), patch("shutil.which", return_value="nvidia-smi"), patch("subprocess.check_output") as query:
            query.return_value = "77000\n11000\n"
            self.assertEqual(choosing.free_gpu(), 11000 << 20)
            query.return_value = "N/A\n"
            self.assertIsNone(choosing.free_gpu())
            query.side_effect = OSError
            self.assertIsNone(choosing.free_gpu())


class LongReplies(ChoiceTest):
    def test_long_last_even_after_more_sums(self):
        self.start("open")
        self.run_choice()
        self.assertEqual(self.calls()[-3:], ["ask-careful-long", "ask-row-long", "questions-row-long"])
        self.assertIn("--sets long", self.journal()[-2]["command"])
        self.assertIn("--against", self.journal()[-2]["command"])

    def test_just_long(self):
        self.start("long lost")
        result = self.run_choice("--kinds", "long")
        self.assertEqual(result["selected"], "down")
        self.assertNotIn("ask-row-1", self.calls())
        self.assertIn("repeat", result["files"][1]["reason"])
        self.assertEqual(result["files"][1]["sets"]["long"]["repeated"], 16)

    def test_no_long(self):
        self.run_choice("--kinds", "en,sums,only")
        self.assertIn("--sets sums,only", self.journal()[-2]["command"])
        self.assertFalse(any(key.endswith("-long") for key in self.calls()))

    def test_long_in_a_folder(self):
        self.start("folder")
        report = self.save_forms("row")
        self.assertEqual(report["files"][1]["sets"]["long"]["ended"], 30)
        self.assertIn("repeated", self.time_forms())

    def test_original_skips_suppressed_tokens(self):
        import numpy as np

        (self.model / "generation_config.json").write_text('{"suppress_tokens": [1]}')
        row = dict(set="long", id="long-1", prompt_sha256="hash", prompt_tokens=1, limit=3, tokens=1, said=None, cut=False, text="word")
        model = SimpleNamespace(head=np.zeros((3, 1)), scores=lambda h: np.array([[1., 3., 2.]]))

        def replies(model, prompts, limit, stops):
            self.assertEqual(model.scores(None).argmax(), 2)
            return [([0, 2], True)]

        def worker(source, engine, chat, start, stops, settings, suppressed=None):
            return SimpleNamespace(ready={"ready": [row]}, prompts=[[0]], original=None, stops=set(), suppressed=suppressed, reply=lambda *args: row)

        with (patch("fast.right.load", return_value=({"first": 1}, [row])), patch("fast.read_hf.read_model"),
              patch("fast.plain_replies.prompt_reader") as reader, patch("fast.plain_replies.Replies", worker),
              patch("fast.tune_model.prepare"), patch("fast.tune_model.Original", return_value=model), patch("fast.tensor_writing.replies", replies)):
            reader.return_value.__enter__.return_value = (None,) * 4
            choosing.original(self.model, "replies", self.report, "cpu", 1)

    def test_original_without_replies(self):
        score = dict(word="VOID", errors={"REFERENCE": 40, "NEW": 0}, new_repeated=0, reference_repeated=0, questions=40, p=1.)
        numbers = choosing.numbers

        def result(step):
            return score if step["key"] == "original-long" else numbers(step)

        with (patch("fast.device_choice.usable", return_value="cuda"), patch("fast.progress.say") as say,
              patch.object(choosing, "numbers", result)):
            self.run_choice("--original-side")
        self.assertTrue(any("VOID" in c.args[0] and "missing" in c.args[0] and "40" in c.args[0] for c in say.call_args_list))

    def test_turn_limit_in_guide(self):
        guide = (CHILD.parents[1] / "CHOOSE.md").read_text(encoding="utf-8")
        step = guide.split("3. It times", 1)[1].split("\n")[0]
        ordinary, automatic = step.split("With `model`")
        self.assertIn("no limit on how much slower", ordinary)
        self.assertIn("3% longer", automatic)

    def test_original_warns_once(self):
        self.start("lost")
        with patch("fast.device_choice.usable", return_value="cuda"), patch("fast.progress.say") as say:
            result = self.run_choice("--original-side")
        self.assertEqual(result["selected"], "down")
        self.assertEqual(self.calls().count("original-long"), 1)
        self.assertTrue(any("careful" in c.args[0] and "repeat" in c.args[0] and "original" in c.args[0] for c in say.call_args_list))

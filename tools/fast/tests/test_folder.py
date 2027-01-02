"""Count on one GPU and time on another, with small children on the CPU."""
import errno
import hashlib
import json
import re
import shlex
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_choosing
from fast import choose_steps, publish
from fast.errors import Unusable


class Folder(test_choosing.ChoiceTest):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("os.fsync"))
        self.saved = self.folder / "forms"

    def test_abbreviations(self):
        for short, full in (("--fo", "--forms"), ("--for", "--forms"), ("--fr", "--from"), ("--fro", "--from")):
            with self.subTest(short=short), redirect_stderr(StringIO()):
                parse = self.parser.parse_args
                self.assertEqual(parse([*self.options, short, "row"]), parse([*self.options, full, "row"]))

    def test_cut_during_copy(self):
        original, flush = publish.TemporaryDirectory, choose_steps.flush

        def leave_stage(dir, prefix):
            if Path(dir) == self.saved:
                return SimpleNamespace(name=tempfile.mkdtemp(dir=dir, prefix=prefix), cleanup=lambda: None)
            return original(dir=dir, prefix=prefix)

        def stop(stream):
            if Path(stream.name).parent.parent == self.saved and (stream.tell() > 100 if size is None else stream.tell() == size):
                raise KeyboardInterrupt
            flush(stream)

        for size in (100, 95, None):
            with self.subTest(size=size):
                self.start()
                with patch.object(publish, "TemporaryDirectory", leave_stage), patch.object(choose_steps, "flush", stop):
                    with self.assertRaises(KeyboardInterrupt):
                        self.save_forms("row")
                before = self.calls()
                self.save_forms("row")
                self.assertEqual(self.calls(), before)
                self.assertFalse(list(self.saved.glob(".choose-*")))
                foreign = self.saved / ".choose-other"
                foreign.mkdir()
                (foreign / "copy").write_bytes(b"mine")
                with self.assertRaises(Unusable):
                    self.save_forms("row")
                self.assertEqual((foreign / "copy").read_bytes(), b"mine")

    def test_overlap(self):
        for target, work in (("same", "same"), ("first", "first/work"), ("second/out", "second")):
            with self.subTest(work=work):
                a = self.parser.parse_args(["choose", str(self.model), str(self.folder / target), "--for-another-gpu", "--work", str(self.folder / work)])
                with self.assertRaisesRegex(Unusable, "--work"):
                    a.run(a)
                self.assertFalse((self.folder / work).exists() or (self.folder / target).exists())

    def test_refused_forms(self):
        for case, reason in (("text", "text LOST"), ("none", "questions BELOW"), ("slow reply", "slower")):
            with self.subTest(case=case):
                self.start(case)
                self.save_forms("row")
                out = self.time_forms(case)
                self.assertRegex(out, "row .*refused.*" + reason)
                self.assertIn("* careful", out)

    def test_software_driver(self):
        self.start("none")
        self.save_forms("row")
        probe = SimpleNamespace(passed=True, sentence="Opened and answered.", details={"software": True})
        with patch("fast.check_opens.check_opens", return_value=probe), self.assertRaisesRegex(Unusable, "software driver.*hardware"):
            self.time_forms()

    def test_software_with_trusted_file(self):
        for case in ("software", "software read", "software ask"):
            self.start(case)
            old = self.folder / "trusted.litertlm"
            test_choosing.write_tiny_file(old)
            with self.subTest(case=case):
                with self.assertRaisesRegex(Unusable, "software driver"):
                    self.save_forms("row", "--from", str(old))
                self.assertFalse((self.saved / "forms.json").exists())

    def test_resume_on_another_gpu(self):
        for before, after, launches in (("A", "B", 6), ("A", "A", 1), (None, None, 6)):
            with self.subTest(before=before, after=after):
                self.start()
                self.resume_timing(before, after, launches)

    def resume_timing(self, first, last, launches):
        self.save_forms("row")
        probe = SimpleNamespace(passed=True, details={"adapter": {"name": first}})
        step = choose_steps.Work.step

        def stop(work, key, *args, **kw):
            if key == "time-row-3-row":
                raise KeyboardInterrupt
            return step(work, key, *args, **kw)

        with patch("fast.check_opens.check_opens", return_value=probe):
            with patch.object(choose_steps.Work, "step", stop), self.assertRaises(KeyboardInterrupt):
                self.time_forms("faster")
            before = len(self.calls())
            probe.details["adapter"]["name"] = last
            out = self.time_forms("slow reply")
        self.assertEqual(len(self.calls()) - before, launches)
        if first != last:
            self.assertRegex(out, "A.*again.*B")
        self.assertIn("* careful" if launches == 6 else "* row", out)

    def test_resume_report(self):
        self.start("none")
        self.save_forms("row")
        args = "first", None, "--json", str(self.report)
        install = publish.give_name

        def stop(source, target, *args):
            if target == self.report:
                target.touch()
                raise KeyboardInterrupt
            install(source, target, *args)

        with patch.object(publish, "give_name", stop), self.assertRaises(KeyboardInterrupt):
            self.time_forms(*args)
        calls = self.calls()
        with self.assertRaisesRegex(Unusable, f"empty file at {self.report}"):
            self.time_forms(*args)
        self.assertEqual(self.report.read_bytes(), b"")
        self.report.rename(self.folder / "aside")
        saved = self.best.rename(self.folder / "saved")
        self.best.write_bytes(b"other")
        with self.assertRaises(Unusable):
            self.time_forms(*args)
        self.assertFalse(self.report.exists())
        self.best.write_bytes(saved.read_bytes())
        path = self.saved / "forms.json"
        original = path.read_bytes()
        manifest = json.loads(original)
        manifest["files"][0]["sha256"] = "0" * 64
        path.write_text(json.dumps(manifest))
        with self.assertRaises(Unusable):
            self.time_forms(*args)
        path.write_bytes(original)
        self.time_forms(*args)
        self.assertEqual(self.calls(), calls)
        self.assertEqual(json.loads(self.report.read_text())["sha256"], hashlib.sha256(saved.read_bytes()).hexdigest())

    def test_switched_gpu(self):
        self.start("switch")
        report = self.save_forms()
        day = json.loads((self.work / "steps.json").read_text())["day"]
        self.assertEqual(self.calls().count("ask-careful-1"), 2)
        before = self.calls()
        self.assertEqual(self.save_forms(), report)
        self.assertEqual(self.calls(), before)
        out = self.time_forms()
        for row, name, right in zip(report["files"][1:], ("A", "B"), (997, 999)):
            self.assertEqual((row["gpu"]["name"], row["day"], row["reference_sets"]["sums"]["right"]), (name, day, right))
            self.assertIn(f"{row['form']} answers counted on {name} on {day}", out)
        self.assertNotIn("gpu", report)
        self.assertNotIn("sets", report["files"][0])

    def test_path_first(self):
        a = self.parser.parse_args(["choose", "--from-folder", str(self.saved), str(self.best)])
        with patch.object(choose_steps, "version", side_effect=choose_steps.PackageNotFoundError):
            for message in ("folder.*does not exist", "forms.json.*missing"):
                with self.subTest(message=message), self.assertRaisesRegex(Unusable, message):
                    a.run(a)
                self.saved.mkdir(exist_ok=True)
        self.save_forms("row")
        with self.subTest("runtime"), patch.object(choose_steps, "version", return_value="other"):
            with self.assertRaisesRegex(Unusable, "LiteRT-LM.*other") as error:
                self.time_forms()
            self.assertNotIn(". ", str(error.exception))
        (self.saved / "row.litertlm").write_bytes(b"x")
        with self.assertRaisesRegex(Unusable, "row.litertlm.*truncated") as error:
            self.time_forms()
        self.assertNotIn(". ", str(error.exception))

    def test_format(self):
        report = self.save_forms("row")
        with self.subTest("producer"):
            self.assertEqual((report["format"], report["tool"]), (1, choose_steps.__version__))
        report.update(format=999, tool="0.0.0")
        (self.saved / "forms.json").write_text(json.dumps(report))
        with patch("fast.check_opens.check_opens", side_effect=AssertionError), self.assertRaisesRegex(Unusable, "format.*999") as error:
            self.time_forms()
        self.assertNotIn(". ", str(error.exception))

    def test_clear_needs_full_sets(self):
        from fast.form_folder import manifest

        report = self.save_forms("row")
        row = report["files"][1]
        path = self.saved / "forms.json"
        for side in row["sets"], row["reference_sets"]:
            for name in ("sums", "only"):
                side[name]["questions"] = 2000
        path.write_text(json.dumps(report))
        self.assertEqual(manifest(self.saved), report)
        for side in row["sets"], row["reference_sets"]:
            side["sums"]["questions"] = 1000
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(Unusable, "forms.json"):
            manifest(self.saved)
        for first, count in ((1, 1), (None, 1), (1, 40), (None, 41), (40, 40)):
            with self.subTest(first=first, count=count):
                report["first"] = first
                row["sets"] = row["reference_sets"] = dict(long=dict(questions=count, repeated=0, ended=count, limit=0))
                path.write_text(json.dumps(report))
                if count == first == 40:
                    self.assertEqual(manifest(self.saved), report)
                else:
                    with self.assertRaisesRegex(Unusable, "forms.json"):
                        manifest(self.saved)

    def test_manifest_before_probe(self):
        self.save_forms()
        path = self.saved / "forms.json"
        original = path.read_text()
        file = self.saved / "down.litertlm"
        changes = {
            "missing file": lambda r: r.pop("file"),
            "cut": lambda r: r["sets"]["sums"].update(cut="1"),
            "software": lambda r: r.update(gpu={"name": "llvmpipe", "software": True}),
            "reference": lambda r: r["reference_sets"]["sums"].update(right=True),
            "reason": lambda r: r.update(reason=[]),
            "history": lambda r: r.update(text_history="CLEAR"),
            "speed": lambda r: r.update(reply=777),
            "empty": lambda r: r.update(bytes=0, sha256=hashlib.sha256(b"").hexdigest()),
        }
        for name, change in changes.items():
            report = json.loads(original)
            change(report["files"][-1])
            if name == "empty":
                file.write_bytes(b"")
            path.write_text(json.dumps(report))
            with self.subTest(name=name), patch("fast.check_opens.check_opens", side_effect=AssertionError):
                with self.assertRaisesRegex(Unusable, "forms.json"):
                    self.time_forms()
        self.assertFalse(self.best.exists())

    def test_careful_rate_is_local(self):
        self.start("none")
        report = self.save_forms("row")
        path = self.saved / "forms.json"
        report["files"][0]["reply"] = 777
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(Unusable, "forms.json"):
            self.time_forms()
        del report["files"][0]["reply"]
        path.write_text(json.dumps(report))
        out = self.time_forms()
        self.assertIn("100.0", out)
        self.assertIn("500.0", out)
        self.assertEqual(self.calls().count("time-careful"), 1)

    def test_benchmark_error(self):
        self.save_forms("row")
        with self.assertRaisesRegex(Unusable, "careful.*exit 4") as error:
            self.time_forms("bad time-row-1-careful")
        self.assertNotIn("See ", str(error.exception))
        self.assertFalse(self.best.exists())

    def test_full_report(self):
        self.start("none")
        self.save_forms("row")
        flush = choose_steps.flush

        def full(stream):
            if Path(stream.name).parent.parent == self.folder and stream.tell() > 100:
                raise OSError(errno.ENOSPC, "disk full")
            flush(stream)

        with patch.object(choose_steps, "flush", full), self.assertRaisesRegex(Unusable, "disk is full"):
            self.time_forms("first", None, "--json", str(self.report))
        self.assertFalse(self.best.exists() or self.report.exists())
        self.time_forms("first", None, "--json", str(self.report))
        self.assertEqual(json.loads(self.report.read_text())["selected"], "careful")

    def test_cut_installing_result(self):
        publish = choose_steps.Work.publish
        for after in (False, True):
            with self.subTest(after=after):
                self.start()
                self.save_forms("row")

                def cut(work, target, **kw):
                    if after:
                        publish(work, target, **kw)
                    raise KeyboardInterrupt

                with patch.object(choose_steps.Work, "publish", cut), self.assertRaises(KeyboardInterrupt):
                    self.time_forms("first", None, "--json", str(self.report))
                calls = self.calls()
                self.time_forms("first", None, "--json", str(self.report))
                self.assertEqual(self.calls(), calls)
                self.assertEqual(json.loads(self.report.read_text())["sha256"], hashlib.sha256(self.best.read_bytes()).hexdigest())
                self.assertFalse(Path(str(self.best) + ".work").exists())

    def test_paired_table(self):
        self.save_forms("fit,row,down")
        out = self.time_forms("pairs")
        with self.subTest("winner"):
            self.assertRegex(out, r"careful +100 +100\.0 +500\.0.*\n *\* row +95 +101\.0 +510\.0")
            self.assertRegex(out, r"careful +100 +150\.0 +600\.0.*\n +down +95 +140\.0 +600\.0")
            self.assertEqual(self.best.read_bytes(), (self.saved / "row.litertlm").read_bytes())
        self.start("none")
        self.save_forms("row")
        out = self.time_forms()
        self.assertIn("* careful", out)
        self.assertIn("no other form", out)

    def test_help(self):
        with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit):
            self.parser.parse_args(["choose", "--help"])
        help = " ".join(out.getvalue().split())
        self.assertIn("--from-folder FOLDER NEW [--threads N] [--json REPORT] [--phone SERIAL --phone-program PATH [--adb PATH]]", help)
        self.assertIn("--phone SERIAL --phone-program PATH", help.split("choose --from-folder FOLDER NEW")[-1].split("choose --same-weights")[0])
        self.assertIn("OLD is a finished .litertlm", help)
        self.assertNotIn("times again", help)
        for phrase in ("MODEL NEW", "MODEL FOLDER", "FOLDER NEW", "NEW.work", "FOLDER.work", "nine", "one extra", "2,048"):
            self.assertIn(phrase, help)

    def test_guide(self):
        """Every command of the page is one that the tool takes."""
        guide = (test_choosing.CHILD.parents[1] / "CHOOSE.md").read_text(encoding="utf-8")
        commands = re.findall(r"^`?uv run (?:--with torch )?fast\.py (choose .+?)`?$", guide, re.M)
        ways = [self.parser.parse_args(shlex.split(c)) for c in commands]
        for way in ("for_another_gpu", "from_folder", "same_weights"):
            self.assertTrue(any(getattr(w, way, False) for w in ways), way)

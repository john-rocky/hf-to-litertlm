"""Small stand-ins for a cut between publication and the journal save."""
import json
import os
import subprocess
import sys
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import ask_prompt, asking, choose_steps, choosing, new_file, pieces, questions, right, stop_early
from fast.errors import Unusable
from tests import test_asking


class Restart(unittest.TestCase):
    reply = test_asking.Asking.reply

    def setUp(self):
        test_asking.Asking.setUp(self)
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(choose_steps, "tool", return_value={"sha256": "same"}))
        self.root = self.file.parent
        self.work = self.root / "work"
        self.gpu = {"name": "A"}
        self.wrong = self.base_wrong = set()

    @contextmanager
    def engine(self, path, settings):
        self.starts += 1

        def groups(start, order=None):
            for i in (order or range(len(self.plan)))[start:]:
                yield [self.reply(i) | ({"text": ""} if i in self.wrong else {})]

        yield SimpleNamespace(ready={"ready": self.plan, **questions.digests(self.rows), "dated": False}, gpu=self.gpu, groups=groups)

    def test_errors_can_clear(self):
        self.enterContext(patch("os.fsync"))
        self.rows = [questions.question(name, i, name, answer) for name in questions.DEFAULTS
                     for i, answer in enumerate(questions.answers(name, None), 1)]
        self.plan = [asking.for_replies(r) | ask_prompt.record(r["question"], 20) for r in self.rows]
        self.wrong = set(stop_early.order(self.plan)[:24])
        self.enterContext(patch.object(asking, "questions", return_value=[]))
        reference = self.root / "reference"
        asking.ask(self.file, reference)
        self.runtime_errors = self.wrong
        full = self.root / "full"
        with patch.object(asking, "BREAKS", 25):
            asking.ask(self.file, full)
        self.assertEqual(right.verdict(right.load(reference), right.load(full))["word"], "CLEAR")
        with patch.dict(os.environ, FAST_ASK_DAY="2027-01-01"):
            rows = asking.ask(self.file, self.out, against=reference)
        self.assertEqual(len(rows), 2397)
        self.assertEqual(right.verdict(right.load(reference), right.load(self.out))["word"], "CLEAR")

    def children(self):
        self.enterContext(patch("os.fsync"))
        self.enterContext(patch("os.killpg", create=True))
        self.enterContext(patch.object(choose_steps, "_own_process", self.child))
        self.enterContext(patch.object(choosing, "both_fit", return_value=False, create=True))
        self.base = self.root / "base.litertlm"
        self.base.write_bytes(b"base")
        self.launches = []
        self.cut_after = self.child_exit = None
        self.answers = []

    @contextmanager
    def child(self, command, **options):
        kind, *args = command[3:]
        self.launches.append(kind)
        code = 0
        if kind == "read":
            model, given, out = map(Path, args[:3])
            rows, number = pieces.load(given)
            data = dict(format=1, set=number, file=model.name, bytes=model.stat().st_size, sha256=asking.model_digest(model, asking.model_stamp(model)),
                        runtime="LiteRT-LM " + asking.version("litert-lm-api"), backend="gpu", gpu=self.gpu, floats=16, in_front="", pieces_sha256=pieces.digest(rows),
                        pieces=[dict(id="one", kind="en", front=[1, "a"], rest=[1, "b"], scores=[-1.0])])
            with patch.dict(os.environ, options.get("env", {})), new_file.whole_or_none(out) as stream:
                json.dump(data, stream)
        elif kind == "ask":
            model, out = map(Path, args[:2])
            against = args[args.index("--against") + 1] if "--against" in args else None
            self.calls.clear()
            a = SimpleNamespace(sets="sums", first=len(self.rows), file=model, replies=str(out), against=against,
                                cpu=False, threads=8, think=None, tokens=None, template=None, drafts=False)
            try:
                with patch.dict(os.environ, options["env"]), patch.object(self, "wrong", self.wrong if model == self.file else self.base_wrong):
                    code = asking._run(a)
            except Unusable:
                code = 2
            except KeyboardInterrupt:
                code = self.child_exit
            if model == self.file:
                self.answers.extend(self.calls)
        else:
            self.assertEqual(kind, "compare")
            Path(args[-1]).write_text('{"word":"CLEAR","exit":0,"sets":{}}')
        if self.cut_after == kind:
            raise RuntimeError("cut")
        yield SimpleNamespace(wait=lambda timeout=None: code, pid=None)

    def test_published(self):
        self.children()
        given = self.root / "pieces"
        given.write_text('[{"id":"one","kind":"en","given":"a","rest":"b"}]')
        for kind, args in (("read", [given]), ("ask", [])):
            with self.subTest(kind=kind):
                words = [kind, self.file, *args, "OUTPUT", "--threads", 8]
                if kind == "ask":
                    words += ["--sets", "sums", "--first", 4]
                self.cut_after = kind
                with self.assertRaisesRegex(RuntimeError, "cut"), choose_steps.working(self.work, {"automatic": True}) as work:
                    work.step(kind, words, [self.file, *args])
                if kind == "ask" and os.name == "posix":
                    report = self.journal()[0]["report"]
                    os.link(report, report + ".part")
                self.cut_after = None
                with choose_steps.working(self.work, {"automatic": True}) as work:
                    step = work.step(kind, words, [self.file, *args])
                    self.assertTrue(step["done"])
                    self.assertEqual(self.launches.count(kind), 1)
                    work.cleanup()
                self.assertFalse(self.work.exists())

    def test_partial_cleanup(self):
        self.children()
        self.cut_after = "ask"
        self.error = KeyboardInterrupt()
        with self.assertRaises(RuntimeError), choose_steps.working(self.work, {"automatic": True}) as work:
            work.step("ask", ["ask", self.file, "OUTPUT"], [self.file])
        part = Path(self.journal()[0]["report"] + ".part")
        self.assertTrue(part.is_file())
        with choose_steps.working(self.work, {"automatic": True}) as work:
            work.cleanup()
        self.assertFalse(self.work.exists())

    def test_invalid_reading(self):
        self.children()
        given = self.root / "pieces"
        given.write_text('[{"id":"one","kind":"en","given":"a","rest":"b"}]')
        words = ["read", self.file, given, "OUTPUT"]
        self.cut_after = "read"
        with self.assertRaises(RuntimeError), choose_steps.working(self.work, {}) as work:
            work.step("read", words, [self.file, given])
        report = Path(self.journal()[0]["report"])
        data = json.loads(report.read_bytes())
        data["pieces"][0]["scores"] = []
        report.write_text(json.dumps(data))
        self.cut_after = None
        with choose_steps.working(self.work, {}) as work:
            work.step("read", words, [self.file, given])
        self.assertEqual(self.launches, ["read", "read"])
        self.assertEqual(json.loads(report.read_bytes()), data)

    def compare(self, text=False, name="row", saving=False):
        with choose_steps.working(self.work, {"no_command": True}) as work:
            work.after = getattr(self, "after", lambda: None)
            choice = choosing.Choice.__new__(choosing.Choice)
            choice.a = SimpleNamespace(cpu=False, first=len(self.rows), think=False, sets=["sums"])
            choice.work, choice.base, choice.runtime, choice.reference = work, self.base, ["--threads", 8], {}
            choice.texts = lambda n: self.root / "pieces"
            choice.saving = saving
            choice.compare(name, self.file, {}, text)

    def journal(self):
        return json.loads((self.work / "steps.json").read_text())["steps"]

    def interrupt(self, code):
        self.child_exit = code
        original = self.reply

        def stop(i):
            if i == 1 and self.launches.count("ask") == 2:
                raise KeyboardInterrupt
            return original(i)

        with patch.object(self, "reply", stop):
            self.compare()

    def test_reference_replaced(self):
        self.children()
        with self.assertRaisesRegex(Unusable, "outside"):
            self.interrupt(130)
        Path(self.journal()[0]["report"]).rename(self.root / "saved")
        self.compare()
        self.assertEqual(self.answers, [0, 1, 2, 3])
        Path(self.journal()[-3]["report"]).rename(self.root / "again")
        self.compare()
        self.assertEqual(self.answers, [0, 1, 2, 3])

    def test_gpu_change(self):
        self.children()
        with self.assertRaisesRegex(Unusable, "outside"):
            self.interrupt(130)
        part = Path(self.journal()[-1]["report"] + ".part")
        saved = part.read_bytes()
        self.gpu = {"name": "B"}
        self.compare()
        self.assertEqual(part.read_bytes(), saved)
        old, new = self.journal()[-1]["inputs"]
        for path in (old, new):
            self.assertEqual(right.load(path)[0]["gpu"], self.gpu)

    def test_saved_text_pair(self):
        self.children()
        (self.root / "pieces").write_text('[{"id":"one","kind":"en","given":"a","rest":"b"}]')
        self.compare(text=True, saving=True)
        self.gpu = {"name": "B"}
        self.compare(text=True, name="down", saving=True)
        before = self.launches.copy()
        self.compare(text=True, saving=True)
        self.assertEqual(self.launches, before)

    def test_reading_on_another_gpu(self):
        self.children()
        (self.root / "pieces").write_text('[{"id":"one","kind":"en","given":"a","rest":"b"}]')
        self.cut_after = "read"
        with self.assertRaises(RuntimeError):
            self.compare(text=True)
        self.cut_after = None
        self.gpu = {"name": "B"}
        self.compare(text=True)
        readings = [json.loads(Path(p).read_bytes())["gpu"] for p in self.journal()[-1]["inputs"]]
        self.assertEqual(readings, [self.gpu, self.gpu])
        self.assertEqual(self.launches, ["read", "read", "read", "compare"])

    def test_unknown_time(self):
        self.children()
        self.cut_after = "ask"
        with self.assertRaises(RuntimeError):
            self.compare()
        a = SimpleNamespace(old=None, first=4, kinds=None, forms=["row"], keep_all=False, cpu=False, think=False, hours=None)
        with choose_steps.working(self.work, {"no_command": True}) as work:
            cost = choosing.Cost(a, work, SimpleNamespace(folder=self.root, read=[]))
            remaining, form = cost.estimate()
            words = ["ask", self.base, "OUTPUT", "--threads", 8, "--first", 4, "--sets", "sums"]
            step = work.step("ask-careful-1", words, [self.base], "answers.replies")
            self.assertEqual(self.launches, ["ask"])
            a.hours = (work.elapsed() + form - 1) / 3600
            self.assertFalse(cost.fits())
            self.assertEqual(cost.estimate()[1], form)
            self.assertLess(cost.estimate()[0], remaining)
            self.assertIsNone(step["seconds"])
            self.assertIsNone(work.seconds_by_part()["ask-careful-1"])

    def test_retry_count(self):
        self.children()

        def stop():
            if self.launches.count("ask") == 2:
                raise RuntimeError("cut")

        with self.assertRaises(RuntimeError):
            self.after = stop
            self.interrupt(4)
        Path(self.journal()[0]["report"]).rename(self.root / "saved")
        self.after = lambda: None
        self.compare()
        self.assertEqual(self.journal()[-2]["attempt"], 2)

    def test_stopped_reference_replaced(self):
        self.children()
        self.rows = questions.questions(["sums"], 10)
        self.plan = [asking.for_replies(r) | ask_prompt.record(r["question"], 20) for r in self.rows]
        self.wrong = set(range(6))
        self.compare()
        self.assertEqual(self.answers, list(range(7)))
        Path(self.journal()[0]["report"]).rename(self.root / "saved")
        self.base_wrong = self.wrong
        self.compare()
        self.assertEqual(self.answers, list(range(10)))

    def test_disjoint(self):
        def program(kind):
            return [sys.executable, "-B", "-S", "-c", "import pathlib,sys,json; pathlib.Path(sys.argv[-1]).write_text(json.dumps(dict(ok=1)))"]

        actual = choose_steps._own_process

        @contextmanager
        def disjoint(command, **options):
            with actual(command, **options) as process:
                if command[-2] == "careful":
                    process.wait(timeout=5)
                yield process

        with choose_steps.working(self.work, {}) as work, patch.object(choose_steps, "program", program), patch.object(choose_steps, "_own_process", disjoint):
            work.pair([work.plan(name, ["read", name, "OUTPUT"]) for name in ("careful", "new")])
            self.assertTrue(all(step["done"] for step in work.steps))
            self.assertEqual(set(work.seconds_by_part()), {"careful", "new"})

    def test_cleanup(self):
        self.children()
        self.cut_after = "ask"
        with self.assertRaises(RuntimeError), choose_steps.working(self.work, {"automatic": True}) as work:
            work.step("ask", ["ask", self.file, "OUTPUT"], [self.file])
        path = Path(self.journal()[0]["report"])
        path.rename(self.root / "saved")
        path.write_text("someone else's report")
        with choose_steps.working(self.work, {"automatic": True}) as work:
            work.data["delivery"] = {"exit": 0}
            work.save()
            work.cleanup()
        self.assertEqual(path.read_text(), "someone else's report")
        with choose_steps.working(self.work, {"automatic": True}) as work:
            self.assertEqual(work.data["delivery"], {"exit": 0})
            path.rename(self.root / "other")
            work.cleanup()
        self.assertFalse(self.work.exists())

    def test_cut_creating_cache(self):
        mkdir = Path.mkdir

        def stop(path, *args, **kwargs):
            mkdir(path, *args, **kwargs)
            if path.name.startswith("original-"):
                raise KeyboardInterrupt

        inputs = {str(self.file): "hash"}
        with choose_steps.working(self.work, {}) as work, patch.object(Path, "mkdir", stop), self.assertRaises(KeyboardInterrupt):
            work.originals(inputs, self.root)
        with choose_steps.working(self.work, {}) as work:
            folder = work.originals(inputs, self.root)
            self.assertTrue((folder / ".written").is_file())
            work.cleanup()
        self.assertFalse(folder.exists())

    def test_cut_after_cache_log(self):
        inputs = {str(self.file): "hash"}
        with choose_steps.working(self.work, {}) as work:
            save = work.save

            def stop():
                if list(self.work.glob("original-*/.written")):
                    raise KeyboardInterrupt
                save()

            with patch.object(work, "save", stop), self.assertRaises(KeyboardInterrupt):
                work.originals(inputs, self.root)
        with choose_steps.working(self.work, {}) as work:
            folder = work.originals(inputs, self.root)
            work.cleanup()
        self.assertFalse(folder.exists())

    def test_empty_cache_log(self):
        inputs = {str(self.file): "hash"}
        with choose_steps.working(self.work, {}) as work, patch.object(choose_steps.original_side, "start_log", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                work.originals(inputs, self.root)
            folder, = self.work.glob("original-*")
            log = folder / ".written"
            other = self.root / "empty"
            other.touch()
            log.hardlink_to(other)
        with choose_steps.working(self.work, {}) as work, self.assertRaisesRegex(Unusable, ".written"):
            work.originals(inputs, self.root)
        self.assertEqual(other.read_bytes(), b"")
        log.rename(self.root / "aside")
        log.touch()
        with choose_steps.working(self.work, {}) as work:
            self.assertEqual(work.originals(inputs, self.root), folder.resolve())
            self.assertEqual(json.loads(log.read_bytes()), work.data["original"][folder.name]["log"])
            work.cleanup()
        self.assertFalse(folder.exists())

    def test_partial_journal(self):
        with choose_steps.working(self.work, {}) as work:
            stage = self.work / (work.journal + "a1b2c3d4")
            other = self.work / (work.journal + "e5f6g7h8")
            for folder in (stage, other):
                folder.mkdir()
                (folder / "record").write_text("{")
            (other / "notes").touch()
            empty = [self.work / (work.journal + letters) for letters in ("a_______", "b_______")]  # stopped before the first byte
            for folder in empty:
                folder.mkdir()
            (empty[1] / "record").touch()
            foreign = self.work / (work.journal + "12345678")
            foreign.mkdir()
            record = foreign / "record"
            record.touch()
            record.write_text(json.dumps(dict(run={}, journal_id=foreign.name)))
        with redirect_stdout(StringIO()) as lines, choose_steps.working(self.work, {}):
            self.assertEqual((stage / "record").read_text(), "{")
            for folder in (stage, other, foreign):
                self.assertEqual(lines.getvalue().count(str(folder.resolve())), 1)
            self.assertTrue(record.is_file())
            self.assertEqual((other / "record").read_text(), "{")
            self.assertEqual([folder.exists() for folder in empty], [False, False])

    def test_regular_claim(self):
        from fast import publish

        real_open = os.open
        args = {"new": str(self.out)}

        def stop(path, *flags, **kwargs):
            fd = real_open(path, *flags, **kwargs)
            if path == self.out:
                os.close(fd)
                raise KeyboardInterrupt
            return fd

        with (choose_steps.working(self.work, args) as work, patch("os.link", side_effect=OSError),
              patch("os.symlink", side_effect=OSError), patch.object(publish, "exclusive_move", publish.claimed_move),
              patch("os.open", stop), self.assertRaises(KeyboardInterrupt)):
            work.publish(self.out, source=self.file, expected=work.digest(self.file))
        finished = self.file.read_bytes()
        with choose_steps.working(self.work, args) as work:
            with self.assertRaisesRegex(Unusable, f"empty file at {self.out}.*stop.*same command.*moved away"):
                work.check_target(self.out)
        self.assertEqual(self.file.read_bytes(), finished)
        self.assertEqual(self.out.read_bytes(), b"")
        self.out.rename(self.root / "aside")
        with choose_steps.working(self.work, args) as work:
            work.publish(self.out, source=self.file, expected=work.digest(self.file))
        self.assertEqual(self.out.read_bytes(), self.file.read_bytes())

    def test_filled_claim(self):
        args = {"new": str(self.out)}
        with choose_steps.working(self.work, args) as work:
            with work.staged(self.out, source=self.file, expected=work.digest(self.file)):
                record = work.data["published"][str(self.out)]
                record.update(pending=str(self.file), reserving=record["claim"])
                work.save()
        for contents in (b"mine", b""):
            self.out.write_bytes(contents)
            with choose_steps.working(self.work, args) as work, self.assertRaises(Unusable):
                work.check_target(self.out)
            self.assertEqual(self.out.read_bytes(), contents)

    def test_foreign_claim(self):
        with choose_steps.working(self.work, {}) as work:
            with work.staged(self.out, report={"done": True}):
                work.save()
                self.out.touch()
        with choose_steps.working(self.work, {}) as work, self.assertRaisesRegex(Unusable, f"empty file at {self.out}.*stop.*same command.*moved away"):
            work.publish(self.out, report={"done": True})
        self.assertEqual(self.out.read_bytes(), b"")

    def test_cut_saving_journal(self):
        script = """
import os, sys
from pathlib import Path
from fast import choose_steps
choose_steps.tool = lambda: {"sha256": "same"}
with choose_steps.working(Path(sys.argv[1]), {"automatic": True}) as work:
    def cut(stream):
        stream.flush()
        os._exit(33)
    choose_steps.flush = cut
    work.save()
"""
        result = subprocess.run([sys.executable, "-B", "-c", script, self.work])
        self.assertEqual(result.returncode, 33)
        left, = self.work.glob(".journal-*")
        other = self.work / ".journal-other"
        other.mkdir()
        (other / "record").write_text("mine")
        copy = left.with_name(left.name + "-copy")
        copy.mkdir()
        (copy / "record").write_bytes((left / "record").read_bytes())
        with choose_steps.working(self.work, {"automatic": True}) as work:
            work.cleanup()
        self.assertEqual((other / "record").read_text(), "mine")
        self.assertTrue((copy / "record").is_file())
        self.assertFalse(left.exists())

    @unittest.skipUnless(os.name == "posix", "Windows rename already refuses an occupied name")
    def test_claim_cut(self):
        from fast import publish

        script = """
import os, sys
from pathlib import Path
from fast import choose_steps, publish
choose_steps.tool = lambda: {"sha256": "same"}

target = Path(sys.argv[1])
real_open, real_link = os.open, os.symlink

def cut(call):
    def create(*args, **kwargs):
        result = call(*args, **kwargs)
        if os.path.lexists(target):
            os._exit(33)
        return result
    return create

def unsupported(*args):
    raise OSError()

os.open, os.symlink = cut(real_open), cut(real_link)
os.link = unsupported
publish.exclusive_move = publish.claimed_move
with choose_steps.working(Path(sys.argv[2]), {}) as work:
    work.publish(target, report={"done": True})
"""
        for target in self.work / "steps.json", self.out:
            if target == self.out:
                self.work = self.root / "other"
            with self.subTest(target=target):
                result = subprocess.run([sys.executable, "-B", "-c", script, target, self.work])
                self.assertEqual(result.returncode, 33)
                with patch("os.link", side_effect=OSError), patch.object(publish, "exclusive_move", publish.claimed_move):
                    with choose_steps.working(self.work, {}) as work:
                        if target == self.out:
                            work.publish(target, report={"done": True})
                self.assertFalse(target.is_symlink())
                self.assertTrue(json.loads(target.read_text()))

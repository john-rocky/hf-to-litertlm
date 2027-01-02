"""The files, options and help of the command ask."""
import errno
import io
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import ArgumentParser, Namespace
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import asking  # noqa: E402
from fast.errors import Unusable  # noqa: E402


class Files(unittest.TestCase):
    def test_resume_with_new_file_times(self):
        head = dict(day="2026-12-29", backend="cpu", sets=["sums"], first=1, sha256="a" * 64, source_files=[["config.json", 500, 123]])
        restored = head | dict(source_files=[["config.json", 500, 124]])
        asking._same(head, restored, "run.part")
        with self.assertRaisesRegex(Unusable, "sha256"):
            asking._same(head, head | dict(sha256="b" * 64), "run.part")
        with self.assertRaisesRegex(Unusable, "source_files"):
            asking._same(head | dict(sha256=None), restored | dict(sha256=None), "run.part")

    def test_competing_writers_without_links(self):
        from fast.new_file import whole_or_none

        with tempfile.TemporaryDirectory() as folder, mock.patch("os.link", side_effect=OSError(errno.ENOTSUP, "no links")):
            path = Path(folder, "scores.json")
            with self.assertRaisesRegex(Unusable, "already"):
                with whole_or_none(path) as late:
                    late.write("late")
                    with whole_or_none(path) as first:
                        first.write("first")
            self.assertEqual(path.read_text(), "first")

    def test_kernel_failure_before_or_after_a_successful_reply(self):
        for when in ("opening", "reply", "closing"):
            @contextmanager
            def worker(command, stderr, **kwargs):
                def diagnostic(stage):
                    if when == stage:
                        stderr.write(b"Error while parsing WGSL: invalid expression")
                        stderr.flush()

                def lines():
                    diagnostic("opening")
                    yield '{"ready": []}'
                    diagnostic("reply")
                    yield '{"text": "42"}'

                yield SimpleNamespace(stdin=io.StringIO(), stdout=lines())
                diagnostic("closing")

            with (self.subTest(when=when), mock.patch("fast.check_answers._own_process", worker),
                  self.assertRaisesRegex(Unusable, "went on after an error")):
                with asking.engine(Path("model.litertlm"), {"backend": "gpu"}) as engine:
                    self.assertNotEqual(when, "opening")
                    self.assertEqual(engine.reply(0)["text"], "42")
                    self.assertEqual(when, "closing")

    def test_retry_discards_the_failed_workers_replies(self):
        import json
        from fast import ask_prompt, questions, right
        from fast.check_answers import broken_kernel

        rows = questions.questions("sums", 2)
        plan = [ask_prompt.for_replies(r) | ask_prompt.record(r["question"], 20) for r in rows]
        for message in (b"Error while parsing WGSL", b"[Invalid ShaderModule", b"[Invalid ComputePipeline"):
            @contextmanager
            def worker(command, stderr, **kwargs):
                def lines():
                    yield json.dumps(dict(ready=plan, dated=False, **questions.digests(rows)))
                    for index, row in enumerate(plan):
                        if failing:
                            stderr.write(b"x" * 256 + (message[:9] if index else b""))
                            stderr.flush()
                        calls.append(row["id"])
                        yield json.dumps(dict(text="999" if failing else row["answer"], cut=False, thought="", tokens=1))

                yield SimpleNamespace(stdin=io.StringIO(), stdout=lines())
                if failing:
                    stderr.write(message[9:])

            with (self.subTest(message=message), tempfile.TemporaryDirectory() as folder,
                  mock.patch("fast.check_answers._own_process", worker), mock.patch.object(asking, "draft_setting", return_value=None)):
                model, out = Path(folder, "m.litertlm"), Path(folder, "r")
                model.write_bytes(b"model")
                calls, failing = [], True
                with (mock.patch("fast.check_answers.broken_kernel", wraps=broken_kernel) as check,
                      self.assertRaisesRegex(Unusable, "went on after an error.*--cpu.*new output")):
                    asking.ask(model, out, ["sums"], 2)
                self.assertLessEqual(max(len(call.args[0]) for call in check.call_args_list), 256 + 64)
                self.assertFalse(out.exists())
                self.assertEqual(len(out.with_suffix(".part").read_bytes().splitlines()), 1)
                failing = False
                asking.ask(model, out, ["sums"], 2)
                self.assertEqual(calls, ["sums-1", "sums-2"] * 2)
                self.assertTrue(all(row["right"] for row in right.load(out)[1]))

    def test_kernel_failure_survives_cleanup_error(self):
        import json
        from fast import ask_prompt, questions, right

        directory = tempfile.TemporaryDirectory
        rows = questions.questions("sums", 2)
        plan = [ask_prompt.for_replies(r) | ask_prompt.record(r["question"], 20) for r in rows]

        @contextmanager
        def cleanup(**kwargs):
            with directory(**kwargs) as folder:
                try:
                    yield folder
                finally:
                    if kwargs.get("prefix") == "fast-ask-":
                        raise PermissionError("cleanup failed")

        @contextmanager
        def worker(command, stderr, **kwargs):
            def lines():
                yield json.dumps(dict(ready=plan, dated=False, **questions.digests(rows)))
                for index, row in enumerate(plan):
                    if when == "reply" and index == 1:
                        stderr.write(b"Shape mismatch\n" + b"x" * 100)
                        stderr.flush()
                    calls.append(row["id"])
                    yield json.dumps(dict(text="999" if when else row["answer"], cut=False, thought="", tokens=1))

            yield SimpleNamespace(stdin=io.StringIO(), stdout=lines())
            if when == "closing":
                stderr.write(b"[Invalid ShaderModule")
                raise OSError("worker stopped")

        for when in ("reply", "closing"):
            with (self.subTest(when=when), directory() as folder, mock.patch("fast.check_answers._own_process", worker),
                  mock.patch.object(asking, "draft_setting", return_value=None)):
                model, out = Path(folder, "m.litertlm"), Path(folder, "r")
                model.write_bytes(b"model")
                calls = []
                with mock.patch.object(tempfile, "TemporaryDirectory", cleanup), self.assertRaises(asking.InvalidRun):
                    asking.ask(model, out, ["sums"], 2)
                self.assertFalse(out.exists())
                self.assertEqual(len(out.with_suffix(".part").read_bytes().splitlines()), 1)
                when = None
                asking.ask(model, out, ["sums"], 2)
                self.assertEqual(calls, ["sums-1", "sums-2"] * 2)
                self.assertTrue(all(row["right"] for row in right.load(out)[1]))

    def test_trailing_slash_before_opening(self):
        with mock.patch.object(asking, "about") as about, self.assertRaisesRegex(Unusable, "slash"):
            asking.ask("m.litertlm", "run/", ["sums"], 1)
        about.assert_not_called()

    def test_module_runs_without_fcntl(self):
        code = ("import runpy, sys; sys.modules['fcntl'] = None; "
                "runpy.run_module('fast.asking', run_name='__main__')")
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=HERE.parent, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_windows_lock_does_not_import_fcntl(self):
        windows = SimpleNamespace(locking=mock.Mock(), LK_NBLCK=2)
        stream = mock.Mock()
        stream.fileno.return_value = 10
        with mock.patch.dict(sys.modules, {"fcntl": None, "msvcrt": windows}), mock.patch.object(asking.os, "name", "nt"):
            asking._lock(stream, "replies.part")
            windows.locking.assert_called_once_with(10, windows.LK_NBLCK, 1)
            windows.locking.side_effect = OSError(errno.EACCES, "busy")
            with self.assertRaisesRegex(Unusable, "Wait for the other run"):
                asking._lock(stream, "replies.part")

    @unittest.skipIf(os.name == "nt", "the other platform takes its lock on a separate file")
    def test_another_writer_is_kept_out_and_a_disk_without_links_works(self):
        with tempfile.TemporaryDirectory() as folder:
            path, part = (Path(folder, name) for name in ("replies", "replies.part"))
            with mock.patch("fast.pack.os.link", side_effect=OSError(errno.EOPNOTSUPP, "no links")), asking._part(path, part) as stream:
                stream.write(b"whole\n")
                with self.assertRaisesRegex(Unusable, "Wait for the other run"):
                    with asking._part(path, part):
                        self.fail("a second writer got in")
            self.assertEqual(path.read_bytes(), b"whole\n")
            self.assertFalse(part.exists())


def help_of(add):
    parser = ArgumentParser()
    add(parser.add_subparsers())
    with redirect_stdout(io.StringIO()) as out, unittest.TestCase().assertRaises(SystemExit):
        parser.parse_args(["ask" if add is asking.add_ask_command else "compare", "--help"])
    return out.getvalue()


class Words(unittest.TestCase):
    def test_second_file_is_missing(self):
        """A misspelt name must not turn a comparison into replies of the first file alone."""
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder, "a.litertlm")
            model.touch()
            a = parser.parse_args(["ask", str(model), str(Path(folder, "b.litertlm"))])
            with mock.patch.object(asking, "ask", side_effect=AssertionError("asked one file")), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(Unusable, "two readable .litertlm files"):
                    a.run(a)

    def test_options_between_names(self):
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        args = parser.parse_args(["ask", "A.litertlm", "--cpu", "out", "--first", "2"])
        self.assertEqual((args.file, args.replies, args.cpu, args.first), ("A.litertlm", "out", True, 2))
        self.assertIsNone(parser.parse_args(["ask", "A.litertlm", "--against", "ref"]).replies)
        args = parser.parse_args(["ask", "--", "A.litertlm", "--cpu"])
        self.assertEqual((args.replies, args.cpu), ("--cpu", False))

    def test_interruption_uses_the_original_name(self):
        from fast import interrupted
        with mock.patch.object(os.path, "exists", return_value=True):
            text = interrupted.sentence(Namespace(command="ask", replies="my replies"))
        self.assertIn("original name my replies.", text)
        self.assertIn("resumes from my replies.part and skips saved errors", text)

    def test_next_thousand_is_opt_in(self):
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        args = ["ask", "model", "replies"]
        self.assertIsNone(parser.parse_args(args).sets)
        self.assertEqual(asking.names_of(None), ["sums", "only", "copies", "problems", "long"])
        self.assertEqual(asking.names_of(parser.parse_args(args + ["--sets", "sums2,only2"]).sets), ["sums2", "only2"])

    def test_ask_help(self):
        help_text = help_of(asking.add_ask_command)
        self.assertNotIn(";", help_text)
        self.assertIn("Review disagreements", " ".join(help_text.split()))
        self.assertIn("ASCII serial", " ".join(help_text.split()))
        for detail in ("sums2", "only2", "GSM8K", ".part", "64", "GPU", "enable_thinking", "broken", "cut", "48"):
            with self.subTest(detail=detail):
                self.assertIn(detail, help_text)

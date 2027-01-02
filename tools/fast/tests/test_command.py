"""The commands as somebody types them, on a small random model: what they print, what they write and how they end. No download.

    python -m unittest tests.test_command"""
import errno
import json
import os
import runpy
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tiny_file import write_tiny_file  # noqa: E402

FOR_OTHERS = "ai_edge_litert", "litert_lm", "jinja2", "huggingface_hub"


class Command(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.old, cls.new, cls.report = cls.folder / "old.litertlm", cls.folder / "new.litertlm", cls.folder / "report.json"
        write_tiny_file(cls.old)
        cls.written = cls.call("file", cls.old, cls.new, "--no-test", "--json", cls.report)

    @staticmethod
    def call(*words, **settings):
        command = [sys.executable, str(HERE.parent / "fast.py"), *map(str, words)]
        return subprocess.run(command, capture_output=True, text=True, env=os.environ | settings)

    def ends(self, code, words, *command):
        """The command ends with this exit code and says this, and nobody has to read a Python error."""
        done = self.call(*command)
        text = done.stdout + done.stderr
        self.assertEqual(done.returncode, code, text)
        self.assertIn(words, text)
        self.assertNotIn("Traceback", text)

    def test_commands_in_the_advice(self):
        from fast.check_advice import advised, for_test
        from fast.check_file import Line
        from fast.names import test_command
        from fast.next_steps import read_it

        parser = runpy.run_path(str(HERE.parent / "fast.py"))["arguments"]
        commands = set()
        for name in ("weights", "kernels", "logits", "control", "limits", "agreement", "prompts", "answers"):
            details = {"faults": [{"part": "prompt"}, {"part": "decode"}]} if name == "limits" else {}
            for model in (False, True):
                line = advised(name, Line(False, "wrong", details), model=model, options=("--bits", "8"))
                for entry in (line, for_test(line), for_test(line, gpu_only=True)):
                    if "uv run fast.py" in entry.sentence:
                        commands.add(entry.sentence[entry.sentence.index("uv run fast.py"):])
        for original in (None, "-author's folder"):
            for gpu in (False, True):
                commands.add(test_command("-old file", "-new.litertlm", original, gpu=gpu))
        commands.update(line.strip() for line in read_it("-new file", ["en"]) if "uv run fast.py" in line)
        kinds = set()
        for command in sorted(commands):
            words = shlex.split(command)
            self.assertEqual(words[:2], ["uv", "run"])
            argv = words[2:]
            with self.subTest(command=command), mock.patch.object(sys, "argv", argv):
                kinds.add(parser().parse_args().command)
        self.assertEqual(kinds, {"model", "file", "test", "pieces", "read", "compare"})

        argv = shlex.split(test_command("-old", "-new", "-author"))[2:]
        with mock.patch.object(sys, "argv", argv):
            parsed = parser().parse_args()
        self.assertEqual((parsed.old, parsed.new, parsed.original), (Path("-old"), Path("-new"), "./-author"))

    def test_test_threads(self):
        for value in ("0", "-1"):
            self.ends(2, "not a number above 0", "test", "a", "b", "--threads", value, "--form", "head.int4", "--original", "F")
        self.ends(0, "usage", "test", "a", "b", "--threads", "1", "--help")

    def test_display_and_report_encodings(self):
        help_text = self.call("--help", PYTHONIOENCODING="ascii:strict")
        self.assertEqual(help_text.returncode, 0, help_text.stderr)
        path, report = self.folder / "\u6a21\u578b.litertlm", self.folder / "display.json"
        done = self.call("file", self.old, path, "--json", report, "--no-test", PYTHONIOENCODING="cp1252:strict")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn(r"\u6a21\u578b.litertlm", done.stdout)
        found = json.loads(report.read_text())
        self.assertTrue(found["changed"])
        self.assertEqual(found["output"]["path"], str(path))

    def test_report_aliases(self):
        from fast.errors import Unusable

        file = runpy.run_path(str(HERE.parent / "fast.py"))["file"]
        with tempfile.TemporaryDirectory() as folder:
            new = str(Path(folder) / "Fast.litertlm")
            exists = os.path.exists
            for suffix in (".litertlm", ".failed.litertlm", ".unchecked.litertlm", ".unchecked.litertlm.part"):
                report = str(Path(folder) / ("fast" + suffix))
                work = mock.Mock(return_value=0)
                with (mock.patch("os.path.exists", lambda path: exists(str(path).replace("Fast.", "fast."))),
                      mock.patch.dict(file.__globals__, rewrite=work), self.assertRaises(Unusable)):
                    file(mock.Mock(old=str(self.new), new=new, json=report))
                work.assert_not_called()
                self.assertEqual(os.listdir(folder), [])

    def test_head_checks_names_before_preparing(self):
        main = runpy.run_path(str(HERE.parent / "fast.py"))["main"]
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        new = folder / "Fast.litertlm"
        exists = os.path.exists
        for report in (new, folder / "fast.litertlm", folder / "fast.unchecked.litertlm.part"):
            argv = ["fast.py", "file", str(self.old), str(new), "--json", str(report), "--form", "head.int4", "--original", "F"]
            with (mock.patch.object(sys, "argv", argv), mock.patch("fast.interrupted.listen"), mock.patch("fast.head4.Change") as prepare,
                  mock.patch("os.path.exists", lambda path: exists(str(path).replace("Fast.", "fast.")))):
                self.assertEqual(main(), 2)
            prepare.assert_not_called()
            self.assertEqual(list(folder.iterdir()), [])

    def test_incomplete_report_is_removed(self):
        from fast import model
        from fast.errors import Unusable

        def partial(report, out, **options):
            out.write("{")
            raise OSError(errno.ENOSPC, "full")

        file = runpy.run_path(str(HERE.parent / "fast.py"))["file"]
        for run, work in ((file, "rewrite"), (model.run, "convert")):
            path = self.folder / "partial.json"
            args = mock.Mock(old=str(self.old), new=self.folder / "unused.litertlm", json=path, no_test=True)
            with (self.subTest(work=work), mock.patch.dict(run.__globals__, {work: lambda *_: 0}),
                  mock.patch("json.dump", partial), self.assertRaisesRegex(Unusable, "Could not write the report")):
                run(args)
            self.assertFalse(path.exists())

    def test_no_hard_links(self):
        from fast.errors import Unusable
        from fast.new_file import named_by_result, waiting_name
        from fast.pack import give_name

        with tempfile.TemporaryDirectory() as folder, mock.patch("os.link", side_effect=OSError("no hard links")):
            new = Path(folder) / "new.litertlm"
            waiting = Path(waiting_name(new))
            waiting.write_bytes(b"ours")
            output = {}
            with mock.patch("fast.publish.exclusive_move", side_effect=OSError("busy")), self.assertRaises(OSError), named_by_result(new, output):
                output["passed"] = True
            self.assertEqual(output["path"], str(waiting))
            self.assertEqual(list(Path(folder).iterdir()), [waiting])
            from fast.publish import exclusive_move

            def raced(old, target):
                self.assertFalse(target.exists())
                self.assertEqual(old.read_bytes(), b"ours")
                exclusive_move(old, target)

            with mock.patch("fast.publish.exclusive_move", side_effect=raced) as publish:
                give_name(waiting, new)
                publish.assert_called_once()
            waiting.write_bytes(b"theirs")
            self.assertRaises(Unusable, give_name, waiting, new)
            self.assertEqual((waiting.read_bytes(), new.read_bytes()), (b"theirs", b"ours"))

    def test_reservation_close_and_interrupted_move(self):
        from fast.pack import give_name, write_sections

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old, new = folder / "old", folder / "new"
        old.write_bytes(b"finished")
        self.enterContext(mock.patch("os.link", side_effect=OSError("no hard links")))
        from fast.publish import exclusive_move
        real_open, replace = open, os.replace

        @contextmanager
        def bad_close(*args, **kwargs):
            with real_open(*args, **kwargs) as stream:
                yield stream
            raise OSError(errno.ENOSPC, "full")

        from fast.new_file import write_report
        with mock.patch("fast.new_file.open", bad_close), self.assertRaises(OSError):
            write_report(new, {"complete": True})
        self.assertFalse(new.exists())
        self.assertEqual(old.read_bytes(), b"finished")

        other = folder / "other"
        other.touch()

        def displaced(source, target):
            replace(other, target)
            exclusive_move(source, target)

        from fast.errors import Unusable
        with mock.patch("fast.publish.exclusive_move", displaced), self.assertRaises(Unusable):
            give_name(old, new)
        self.assertTrue(new.exists())
        self.assertEqual(new.read_bytes(), b"")
        self.assertEqual(old.read_bytes(), b"finished")
        new.unlink()

        def moved(source, target):
            exclusive_move(source, target)
            raise SystemExit(143)

        with mock.patch("fast.publish.exclusive_move", moved), self.assertRaises(SystemExit):
            give_name(old, new)
        self.assertEqual(new.read_bytes(), b"finished")
        self.assertFalse(old.exists())

        with mock.patch("fast.publish.exclusive_move", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            write_sections(old, [("TFLiteModel", {}, lambda: [b"finished"])])
        self.assertFalse(old.exists())
        self.assertTrue((folder / "old.part").read_bytes().endswith(b"finished"))

    def test_signal_while_reserving(self):
        from fast import interrupted
        from fast.pack import give_name

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old, new = folder / "old", folder / "new"
        old.write_bytes(b"finished")

        def reserve(*args):
            self.assertFalse(new.exists())
            interrupted._stop(signal.SIGTERM, None)

        with (mock.patch("os.link", side_effect=OSError()), mock.patch("fast.publish.exclusive_move", reserve),
              mock.patch.object(interrupted, "_signal", None), self.assertRaises(SystemExit)):
            give_name(old, new)
        self.assertEqual(list(folder.iterdir()), [old])

    def test_only_numbers_can_change_the_attention(self):
        command = runpy.run_path(str(HERE.parent / "fast.py"))
        rewrite = command["rewrite"]
        args = mock.Mock(old=str(self.old), new=str(self.new), form=[], change=None, no_test=False, gpu=False, original=None)
        plan = mock.Mock(spec=["report", "words", "gpu_only", "whole"], whole=None)
        plan.report.return_value = {"rewrite": "whole", "changed": True}
        plan.words.return_value = []
        for faults in (None, [], [{"part": "prompt"}]):
            line = {"name": "limits", "passed": False}
            if faults is not None:
                line["faults"] = faults
            report = {"test": {"checks": [line]}, "output": {"path": "output", "bytes": 1, "sha256": "sum"}}
            second = mock.Mock(return_value=False)
            with mock.patch.dict(rewrite.__globals__, plan_of=lambda *_: plan, write_and_test=lambda *_: False, second_round=second):
                self.assertEqual(rewrite(args, report), 1)
            self.assertEqual(second.call_count, int(bool(faults)))

    def test_closed_pipe(self):
        from fast import progress
        from fast.new_file import named_by_result

        main = runpy.run_path(str(HERE.parent / "fast.py"))["main"]
        with tempfile.TemporaryDirectory() as folder:
            new = Path(folder) / "new.litertlm"
            waiting = new.with_suffix(".unchecked.litertlm")
            waiting.write_bytes(b"model")
            output = {}

            def run(args):
                with named_by_result(new, output):
                    progress.step("checking", "a minute")

            with (mock.patch.object(sys, "argv", ["fast.py", "look", "model"]), mock.patch.dict(main.__globals__, look=run),
                  mock.patch("fast.interrupted.listen"), mock.patch.object(sys, "stderr") as pipe):
                pipe.write.side_effect = BrokenPipeError()
                self.assertEqual(main(), 1)
            self.assertEqual(list(Path(folder).iterdir()), [waiting])
            self.assertEqual(output["path"], str(waiting))
        with subprocess.Popen([sys.executable, HERE.parent / "fast.py", "--help"], stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            process.stdout.close()
            errors = process.stderr.read()
        self.assertNotEqual(process.returncode, 0)
        self.assertEqual(errors, b"")

    def test_pipe_during_real_check(self):
        from fast import progress

        main = runpy.run_path(str(HERE.parent / "fast.py"))["main"]
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        new = folder / "out.litertlm"
        argv = ["fast.py", "file", str(self.old), str(new), "--no-gpu", "--threads", "1"]
        step = progress.step

        def close(name, *args):
            if name == "the check weights":
                raise BrokenPipeError(errno.EPIPE, "closed")
            step(name, *args)

        with (mock.patch.object(sys, "argv", argv), mock.patch("fast.interrupted.listen"), mock.patch.object(progress, "step", close),
              mock.patch.object(sys, "stderr") as errors):
            self.assertEqual(main(), 1)
        self.assertEqual(list(folder.iterdir()), [folder / "out.unchecked.litertlm"])
        self.assertNotIn("Traceback", str(errors.write.call_args_list))

    def test_watcher_stops_publication(self):
        from fast import progress
        from fast.new_file import named_by_result

        main = runpy.run_path(str(HERE.parent / "fast.py"))["main"]
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        new, waiting = folder / "new.litertlm", folder / "new.unchecked.litertlm"
        waiting.write_bytes(b"finished")
        read, write = os.pipe()
        os.close(read)
        pipe = self.enterContext(os.fdopen(write, "w", buffering=1))
        tried = threading.Event()
        say, told = progress.say, progress.told

        def announce(line):
            try:
                say(line)
            finally:
                tried.set()

        def run(args):
            output = {}
            with named_by_result(new, output):
                progress.step("checking")
                self.assertTrue(tried.wait(5))
                output["passed"] = True
            return 0

        with (mock.patch.object(sys, "argv", ["fast.py", "look", "model"]), mock.patch.dict(main.__globals__, look=run),
              mock.patch("fast.interrupted.listen"), mock.patch.object(sys, "stderr", pipe), mock.patch("threading.excepthook") as hook,
              mock.patch.multiple(progress, FIRST=0, told=lambda: told(.001), say=announce)):
            self.assertEqual(main(), 1)
        hook.assert_not_called()
        self.assertEqual(list(folder.iterdir()), [waiting])

    def test_help(self):
        self.ends(0, "look", "--help")
        self.ends(0, "REPLIES.part, including after an input or runtime error", "--help")
        for command in ("look", "file", "model", "test", "ask", "choose"):
            self.ends(0, f"{command} [-h]", command, "--help")

    def test_pick_help(self):
        text = " ".join(self.call("pick", "--help").stdout.split())
        self.assertIn("fastest", text)
        self.assertIn("OLD the .litertlm file", text)
        self.assertIn("NEW the new .litertlm file", text)

    def test_describe_help(self):
        text = " ".join(self.call("describe", "--help").stdout.split())
        self.assertIn("fast.py describe FOLDER", text)
        self.assertIn("FOLDER the local folder with the model's config.json", text)
        self.assertNotIn("python -m fast.describe", text)

    def test_file_help(self):
        text = " ".join(self.call("file", "--help").stdout.split())
        self.assertIn("activations.fp16 and --form activations.fp16_fp32_accum run sixteen OLD", text)
        self.assertIn("unless you give --no-test", text)

    def test_draft_and_reuse_help(self):
        for command, words in ((["--help"], "language model accepts proposals"),
                               (["model", "--help"], "same checkpoint, rounding and calibration tokens")):
            self.assertIn(words, " ".join(self.call(*command).stdout.split()))

    def test_draft_calibration_help(self):
        help_text = " ".join(self.call("draft", "--help").stdout.split())
        self.assertIn("uses LiteRT-LM to tokenize samples", help_text)
        self.assertIn("Copy needs no calibration.", help_text)

    def test_numeric_draft_note(self):
        from fast.container import Container
        from fast.pack import write_sections

        old = Container(self.old)
        path = self.folder / "numeric.litertlm"
        parts = []
        for section in old.sections:
            notes = dict(section.items)
            if section.model_type.endswith("prefill_decode"):
                notes["model_drafts"] = ("Int32", 3)
            parts.append((section.number, notes, lambda s=section: [old.data(s)]))
        write_sections(path, parts, old.system, old.version)
        done = self.call("look", path, "--json")
        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout)
        self.assertTrue(result["changed"])
        self.assertNotIn("drafts", result)

    def test_numeric_backend_note(self):
        import tiny_file
        from fast.check_file import File
        from test_inplace import OddDecoder, weights_inside

        source = self.folder / "apart.litertlm"
        path = self.folder / "backend.litertlm"
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            write_tiny_file(source, cache=64, prompts=(16, 4))
        weights_inside(source, path, notes={"backend_constraint": ("Int32", 3)})
        with self.subTest("look"):
            done = self.call("look", path, "--in-place", "--json")
            self.assertEqual(done.returncode, 0, done.stderr)
        with self.subTest("copy file reader"):
            self.assertFalse(File(path).only_on_a_gpu)

    def test_the_new_file(self):
        self.assertEqual(self.written.returncode, 0, self.written.stdout + self.written.stderr)
        report = json.loads(self.report.read_text())
        self.assertEqual((report["changed"], report["exit"]), (True, 0))
        self.assertEqual(report["same_weights"]["before"], report["same_weights"]["after"])
        self.assertLess(report["operators"]["after"], report["operators"]["before"])
        self.assertEqual(sorted(p.name for p in self.folder.glob("new*")), ["new.litertlm"])

    def test_the_same_input_gives_the_same_bytes(self):
        again = self.folder / "again.litertlm"
        self.assertEqual(self.call("file", self.old, again, "--no-test").returncode, 0)
        self.assertEqual(again.read_bytes(), self.new.read_bytes())

    def test_nothing_to_do(self):
        self.assertFalse(json.loads(self.call("look", self.new, "--json").stdout)["changed"])
        self.ends(0, "", "file", self.new, self.folder / "third.litertlm", "--no-test")
        self.assertFalse((self.folder / "third.litertlm").exists())

    def test_look_and_file_need_few_packages(self):
        """The runtime and the packages of the command `model` are not touched, so `look` and `file --no-test` work where there is no package of them."""
        with tempfile.TemporaryDirectory() as folder:
            for name in FOR_OTHERS:
                (Path(folder) / f"{name}.py").write_text("raise ImportError('look and file do not need this')\n")
            for words in (("look", self.old), ("file", self.old, Path(folder) / "new.litertlm", "--no-test")):
                done = self.call(*words, PYTHONPATH=folder)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_what_can_not_be_used(self):
        text = self.folder / "text.litertlm"
        text.write_text("no model")
        self.ends(2, "missing.litertlm", "look", self.folder / "missing.litertlm")
        self.ends(2, "text.litertlm", "look", text)
        self.ends(2, "new.litertlm", "file", self.old, self.new, "--no-test")
        self.ends(2, "attention.none", "look", self.old, "--form", "attention.none")
        self.ends(2, "no such model", "model", "no such model", self.folder / "x.litertlm", "--bits", "8", "--no-test")


if __name__ == "__main__":
    unittest.main()

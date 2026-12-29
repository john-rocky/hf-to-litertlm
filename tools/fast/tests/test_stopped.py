"""A run of the test that did not get to its end says nothing about the file: it keeps the name NEW.unchecked, and a sentence says what to do."""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import write_tiny_file  # noqa: E402

from fast import check_answers, check_original, check_replies, check_template, check_texts, model, run_inplace  # noqa: E402
from fast.check_file import Line  # noqa: E402
from fast.check_original import in_own_process, no_room  # noqa: E402
from fast.check_stopped import NotFinished, was_stopped, why_stopped  # noqa: E402
from fast.new_file import named_by_result  # noqa: E402

GONE = "Traceback (most recent call last):\n  File \"x.py\", line 1, in <module>\nModuleNotFoundError: No module named 'numpy'"
WORDS = "packages of this command changed or vanished while it ran.*No module named 'numpy'.*start it again alone"


class Stopped(unittest.TestCase):
    def setUp(self):
        self.gone = subprocess.CompletedProcess([], 1, "", GONE)

    def test_words(self):
        self.assertTrue(was_stopped(1, GONE))
        self.assertFalse(was_stopped(0, GONE))
        self.assertRegex(why_stopped(GONE, "another reason"), WORDS)
        self.assertEqual(why_stopped("RuntimeError: DEADLINE_EXCEEDED", "another reason"), "another reason")

    def test_the_runtime_answers(self):
        """The packages may come back: then the second try counts."""
        good = subprocess.CompletedProcess([], 0, "\n".join(json.dumps({"task": f"task {n}", "right": True, "text": "yes"}) for n in range(7)), "")
        for runs, passed, finished in (([self.gone, self.gone], False, False), ([self.gone, good], True, True)):
            with self.subTest(finished=finished), mock.patch("fast.check_answers._run_process", side_effect=runs):
                line = check_answers.compare_answers("old", "new", 512, "cpu", 2)
                self.assertEqual((line.passed, line.details.get("finished", True)), (passed, finished), line.sentence)
                if not finished:
                    self.assertRegex(line.sentence, WORDS)

    def test_processes_of_the_other_checks(self):
        with mock.patch("subprocess.run", return_value=self.gone):
            self.assertRaisesRegex(NotFinished, WORDS, run_inplace.lines_of, "states", "new", 2)
            self.assertRaisesRegex(NotFinished, WORDS, in_own_process, "a.module", "new")

    def test_a_child_killed_without_a_message_leaves_its_check_unfinished(self):
        killed = subprocess.CompletedProcess([], -signal.SIGKILL, "", "")
        with mock.patch("fast.check_original.subprocess.run", return_value=killed):
            with self.assertRaisesRegex(NotFinished, "system ended.*memory"):
                in_own_process("a.module", "new")
            for check, args in ((check_original.compare_prompts, ([],)),
                                (check_replies.compare_replies, (None, 1)),
                                (check_texts.compare_texts, (None, None, 1))):
                line = check("new", *args)
                self.assertEqual((line.passed, line.details["finished"]), (False, False))
                self.assertIn("system ended", line.sentence)
            with (mock.patch.object(check_template.importlib.util, "find_spec", return_value=True),
                  mock.patch.object(check_template, "small_model") as small):
                small.return_value.__enter__.return_value = "small"
                chat = mock.Mock(offers_tools=False)
                chat.cases.return_value = chat.read_again.return_value = []
                with self.assertRaisesRegex(NotFinished, "system ended"):
                    check_template.check_template(None, None, None, chat)
                with self.assertRaisesRegex(NotFinished, "system ended"):
                    check_template.tokens_of(None, None, None, [])

    def test_a_chat_that_ran_out_of_time(self):
        """The runtime gives one call ten minutes. That is no fault of the chat template, and the question is not asked in plain words then."""
        runtime = mock.MagicMock()
        engine = runtime.Engine.return_value.__enter__.return_value
        engine.create_conversation.side_effect = RuntimeError("DEADLINE_EXCEEDED: Session 3 made no progress for 10m")
        with mock.patch.dict(sys.modules, litert_lm=runtime), self.assertRaisesRegex(RuntimeError, "no progress"):
            check_answers._main("new", "512", "cpu", "2", str(len(check_answers.SENTENCES)))
        engine.create_session.assert_not_called()

    def test_a_context_that_is_full(self):
        for words in ("Input token ids are too long", "Not enough space left in the context window"):
            self.assertIsNone(no_room(RuntimeError(words)))
        self.assertRaisesRegex(RuntimeError, "another", no_room, RuntimeError("another"))

    def test_a_gpu_that_is_too_small(self):
        """Where it can hold neither file, nothing is known. Where it holds the old one, the new one is not for this GPU."""
        words = "RESOURCE_EXHAUSTED: Buffer with size - 254279680 bytes can not be created. Max buffer size for this GPU - 134217728 bytes."
        small = subprocess.CompletedProcess([], 1, "", words)
        good = subprocess.CompletedProcess([], 0, "\n".join(json.dumps({"task": f"task {n}", "right": True, "text": "yes"}) for n in range(7)), "")
        for old, finished, said in ((small, False, "can hold neither of the two files"), (good, True, "does not get through the new file")):
            with self.subTest(finished=finished), mock.patch("fast.check_answers._run_process", side_effect=[small, old]):
                line = check_answers.compare_answers("old", "new", 512, "gpu", 2)
                self.assertEqual((line.passed, line.details.get("finished", True)), (False, finished), line.sentence)
                self.assertIn(said, line.sentence)

    def test_a_gpu_that_is_too_small_for_the_replies(self):
        """The checks of a file beside its original have no old file to ask, so this says nothing about the file."""
        small = subprocess.CompletedProcess([], 1, "", "RESOURCE_EXHAUSTED: Max buffer size for this GPU - 134217728 bytes.")
        with mock.patch("fast.check_original.subprocess.run", return_value=small):
            line = check_replies.compare_replies("file", None, 2)
        self.assertEqual((line.passed, line.details), (False, {"finished": False, "again": False}), line.sentence)

    def test_an_edited_file_on_a_gpu(self):
        for details, again in (({"finished": False}, True), ({"finished": False, "again": False}, False)):
            with self.subTest(again=again), mock.patch("fast.check_answers.compare_answers", lambda *_: Line(False, "why", details)):
                with self.assertRaisesRegex(NotFinished, "why") as raised:
                    run_inplace.run_on_gpu("old", "new", 512)
                self.assertEqual(raised.exception.again, again)

    def test_the_command_model(self):
        """A process that ends without a line gives a line that says so."""

        def lines():
            yield "weights", "a line"
            raise NotFinished("why")

        first, second = model.ends_told(lines())
        self.assertEqual(first, ("weights", "a line"))
        self.assertEqual((second[1].passed, second[1].sentence, second[1].details), (False, "why", {"finished": False}))

    def test_the_model_command_stops_if_the_template_process_is_killed(self):
        from test_original import write_original

        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder)
            write_original(place, "llama")
            (place / "litert_lm.py").write_text("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
            out = place / "new.litertlm"
            command = [sys.executable, "-B", str(HERE.parent / "fast.py"), "model", folder, str(out), "--bits", "4",
                       "--context", "256", "--no-test"]
            done = subprocess.run(command, capture_output=True, text=True, env=os.environ | {"PYTHONPATH": folder})
            self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
            self.assertIn("the system ended the process (signal 9)", done.stdout + done.stderr)
            self.assertFalse(out.exists())

    def test_the_command_file(self):
        """The whole command, with a runtime that can not be loaded any more when the test begins."""
        with tempfile.TemporaryDirectory() as folder:
            old, new, report, broken = (Path(folder) / name for name in ("old.litertlm", "new.litertlm", "report.json", "broken"))
            write_tiny_file(old)
            broken.mkdir()
            (broken / "litert_lm.py").write_text("raise ModuleNotFoundError(\"No module named 'numpy'\")\n")
            command = [sys.executable, "-B", str(HERE.parent / "fast.py"), "file", old, new, "--json", report, "--threads", "2", "--no-gpu"]
            done = subprocess.run([*map(str, command)], capture_output=True, text=True, env=os.environ | {"PYTHONPATH": str(broken)})
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            self.assertRegex(done.stdout, "answers +STOPPED .*" + WORDS)
            waiting = new.with_name("new.unchecked.litertlm")
            self.assertIn(f"Run it again with python fast.py test {old} {waiting}", done.stdout)
            self.assertNotIn("GPU verification is incomplete", done.stdout)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["broken", "new.unchecked.litertlm", "old.litertlm", "report.json"])
            told = json.loads(report.read_text())
            self.assertEqual((told["exit"], told["test"]["finished"], told["output"]["path"]), (1, False, str(waiting)))


class OneThread(unittest.TestCase):
    def test_a_number_that_is_set_stays(self):
        spec = importlib.util.spec_from_file_location("fast_command", HERE.parent / "fast.py")
        command = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(command)
        for before, after in ((None, "1"), ("3", "3")):
            with self.subTest(before=before), mock.patch.dict(os.environ), mock.patch.object(sys, "argv", ["fast.py", "look", "no such file"]):
                for name in command.ONE_THREAD:
                    os.environ.pop(name, None)
                    if before:
                        os.environ[name] = before
                self.assertEqual(command.main(), 2)
                self.assertEqual([os.environ[name] for name in command.ONE_THREAD], [after, after])


SIGNALS = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)]


@unittest.skipIf(os.name == "nt", "a Windows machine has other signals")
class FromOutside(unittest.TestCase):
    """The command `file` is stopped with Ctrl-C, by another program, or because its window is closed."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        write_tiny_file(self.folder / "old.litertlm")

    def start(self):
        command = [sys.executable, "-B", "-u", str(HERE.parent / "fast.py"), "file", "old.litertlm", "new.litertlm", "--threads", "2", "--json", "report.json", "--no-gpu"]
        own = lambda: [signal.signal(s, signal.SIG_DFL if s != signal.SIGINT else signal.default_int_handler) for s in SIGNALS]  # a test in the background ignores them
        return subprocess.Popen(command, cwd=self.folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=own)

    def stopped(self, process, number):
        """What it prints, its report and the files that are left. Only the command itself gets the signal, not the processes of its checks."""
        begin = time.monotonic()
        process.send_signal(number)
        text = process.communicate(timeout=60)[0]
        self.assertLess(time.monotonic() - begin, 20)
        self.assertEqual(process.returncode, 128 + number, text)
        self.assertNotIn("Traceback", text)
        report = self.folder / "report.json"
        found = json.loads(report.read_text())
        self.assertEqual((found["exit"], found["why_not"]), (128 + number, "The tool was stopped from outside."))
        report.unlink()
        return text, found, sorted(path.name for path in self.folder.iterdir())

    def test_during_the_test(self):
        """Nothing is known about the new file then, so it is not called NEW.failed."""
        waiting = self.folder / "new.unchecked.litertlm"
        for number in SIGNALS:
            with self.subTest(signal=number.name), self.start() as process:
                while not waiting.exists() and process.poll() is None:
                    time.sleep(0.01)
                text, report, left = self.stopped(process, number)
                self.assertIn("new.unchecked.litertlm remains unchecked. Run python fast.py test old.litertlm", text)
                self.assertEqual((report["changed"], left), (True, ["new.unchecked.litertlm", "old.litertlm"]))
                with self.start() as again:
                    self.assertIn("another run is testing it, or an earlier one was stopped", again.communicate()[0])
                self.assertEqual(again.returncode, 2)
                waiting.unlink()

    def test_a_stop_before_the_first_check(self):
        """The file is written, and its checks have not begun: then the context is closed and does not hear why."""
        new, output = self.folder / "new.litertlm", {}
        (self.folder / "new.unchecked.litertlm").write_bytes(b"")
        context = named_by_result(new, output)
        context.__enter__()
        context.gen.close()
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["new.unchecked.litertlm", "old.litertlm"])

    def test_a_stop_that_comes_out_as_another_error(self):
        """A compiled library that is being loaded can turn the exception of a signal into an ImportError."""
        lines = (
            "import os, signal", "from fast import interrupted", "interrupted.listen()", "print(interrupted.asked(ImportError()))",
            "try:", "    os.kill(os.getpid(), signal.SIGTERM)", "    input()", "except SystemExit:", "    print(interrupted.asked(ImportError()), interrupted.exit_code())",
        )
        done = subprocess.run([sys.executable, "-B", "-c", "\n".join(lines)], cwd=HERE.parent, capture_output=True, text=True)
        self.assertEqual(done.stdout.split(), ["False", "True", str(128 + signal.SIGTERM)], done.stderr)

    def test_before_anything_is_written(self):
        with self.start() as process:
            process.stdout.readline()
            text, report, left = self.stopped(process, signal.SIGINT)
            self.assertIn("Stopped; nothing was written.", text)
            self.assertEqual((report["changed"], report["rewrite"], left), (False, "none", ["old.litertlm"]))


if __name__ == "__main__":
    unittest.main()

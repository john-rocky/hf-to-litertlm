"""A run of the test that did not get to its end says nothing about the file: it keeps the name NEW.unchecked, and a sentence says what to do."""
import errno
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import write_tiny_file  # noqa: E402

from fast import answer_tasks, check_answers, check_original, check_replies, check_template, check_texts, model, run_inplace  # noqa: E402
from fast import check, check_agreement, check_drafts, check_opens, plans  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.check_file import Line  # noqa: E402
from fast.check_original import in_own_process, no_room  # noqa: E402
from fast.check_stopped import NotFinished, was_stopped, why_stopped  # noqa: E402
from fast.new_file import named_by_result  # noqa: E402

GONE = "Traceback (most recent call last):\n  File \"x.py\", line 1, in <module>\nModuleNotFoundError: No module named 'numpy'"
WORDS = "packages of this command changed or vanished while it ran.*No module named 'numpy'.*start it again alone"


class Stopped(unittest.TestCase):
    def setUp(self):
        self.gone = subprocess.CompletedProcess([], 1, "", GONE)

    def test_a_machine_without_a_gpu(self):
        """A driver that computes on the CPU says nothing about a GPU, in `test` as when the file is opened."""
        from fast.check_stopped import reason
        line = "I0000 environment.cc:565] Selected adapter: {}, arch=a, vendor=x, backend=Vulkan, adapterType={}\nMax buffer size for this GPU is 1 byte"
        said = reason(1, line.format("llvmpipe (LLVM 20.1.2, 256 bits)", "CPU / Software"), "", gpu=True)
        self.assertIn("found no GPU here and tried llvmpipe (LLVM 20.1.2, 256 bits)", said)
        self.assertIn("this machine's GPU", reason(1, line.format("Apple M4 Max", "Integrated GPU"), "", gpu=True))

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
                chat = mock.Mock(offers_tools=False, behind_mark="", one_question=False, example=None)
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
        with (mock.patch.dict(sys.modules, litert_lm=runtime), mock.patch.object(answer_tasks, "sizes_of", return_value=({}, 512)),
              self.assertRaisesRegex(RuntimeError, "no progress")):
            answer_tasks.main("new", "512", "cpu", "2", str(len(answer_tasks.SENTENCES)))
        engine.create_session.assert_not_called()

    def test_a_prompt_of_ten_minutes(self):
        """Two timeouts in a row show that this machine needed longer."""
        for words in ("Session 4 made no progress for 10m. Task 16 not found in task list.\nRuntimeError: Failed to run prefill",
                      "RuntimeError: DEADLINE_EXCEEDED: Task 9 did not complete within the timeout of 10m.",
                      "LiteRtLmError: litert_lm_session_run_prefill failed with status DEADLINE_EXCEEDED (4): DEADLINE_EXCEEDED: Session 4 made no progress for 10m."):
            ended = subprocess.CompletedProcess([], 1, "", words)
            with self.subTest(words), mock.patch("fast.check_answers._run_process", return_value=ended) as run:
                line = check_answers.compare_answers("old", "new", 512, "cpu", 2)
                self.assertEqual((line.passed, line.details, run.call_count), (False, {"finished": False, "again": False}, 2), line.sentence)
                self.assertIn("the run of the new file on a CPU was stopped twice. LiteRT-LM gives up after 10 minutes without progress. This machine needed longer", line.sentence)
                with mock.patch("fast.check_answers.File") as file:
                    file.return_value.decoder.slots.return_value = 512
                    line = check_original.judge_answers("new", 2)
                self.assertEqual((line.passed, line.details), (False, {"finished": False, "again": False}), line.sentence)
        ended = subprocess.CompletedProcess([], 1, "", "INVALID_ARGUMENT: a shape is wrong")
        with mock.patch("fast.check_answers._run_process", return_value=ended):
            self.assertNotIn("finished", check_answers.compare_answers("old", "new", 512, "cpu", 2).details)

    def test_deadlines_and_missing_tasks(self):
        for message in ("WaitUntilDone timed out for task 4 after 10m", "WaitUntilAllDone timed out after 10m",
                        "Timed out waiting for callback thread pool to become done."):
            for prefix in ("", "DEADLINE_EXCEEDED: "):
                self.assertTrue(was_stopped(1, prefix + message))
                self.assertFalse(was_stopped(0, prefix + message))
                ended = subprocess.CompletedProcess([], 1, "", prefix + message)
                with mock.patch.object(check_answers, "_run_process", return_value=ended):
                    line = check_answers.compare_answers("old", "new", 512, "cpu", 1)
                callback = "callback" in message
                self.assertEqual(line.details.get("again", True), callback)
                self.assertIn("callback thread pool" if callback else "10 minutes without progress", line.sentence)
                self.assertEqual("needed longer" in line.sentence, not callback)
        missing = "INVALID_ARGUMENT: Task 16 not found in task list."
        for code in (1, -11):
            self.assertFalse(was_stopped(code, missing))
        self.assertTrue(was_stopped(1, "Session 4 made no progress for 10m\n" + missing))

    def test_only_two_timeouts_mean_too_slow(self):
        killed = subprocess.CompletedProcess([], -9, "", "")
        late = subprocess.CompletedProcess([], 1, "", "WaitUntilAllDone timed out after 10m")
        for runs in ([late, killed], [killed, late], [late, late]):
            for compare, args in ((check_answers.compare_answers, ("old", "new", 512, "cpu", 1)),
                                  (check_drafts.compare_replies, ("new", "cpu", 1, 4))):
                with mock.patch.object(check_answers, "_run_process", side_effect=runs) as run:
                    line = compare(*args)
                self.assertEqual(run.call_count, 2)
                self.assertFalse(line.details["finished"])
                self.assertEqual("this machine needed longer" in line.sentence.lower(), runs == [late, late])
                self.assertEqual(line.details.get("again", True), runs != [late, late])

    def test_all_four_workers_keep_the_waiting_name(self):
        good = subprocess.CompletedProcess([], 0, "{}\n", "")
        for kind in ("states", "answers"):
            for stop in (subprocess.CompletedProcess([], -9, '{"cut":', ""), subprocess.CompletedProcess([], -15, "", ""),
                         subprocess.CompletedProcess([], 1, "", "out of memory")):
                for runs in ([stop], [good, stop]):
                    folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
                    new, waiting = folder / "x.litertlm", folder / "x.unchecked.litertlm"
                    waiting.write_bytes(b"checked so far")
                    output = {}
                    with mock.patch("subprocess.run", side_effect=runs), self.assertRaises(NotFinished), named_by_result(new, output):
                        run_inplace.same_lines(kind, "old", waiting, 1, lambda *_: None)
                    self.assertEqual(list(folder.iterdir()), [waiting])
                    self.assertEqual(output["path"], str(waiting))
        with mock.patch("subprocess.run", side_effect=[good, subprocess.CompletedProcess([], 1, "", "bad graph")]):
            self.assertRaises(Refused, run_inplace.same_lines, "answers", "old", "new", 1, None)

    def test_gpu_and_context_limits(self):
        for log, words in (("UNAVAILABLE: No GPU adapter available", "adapter"), ("VK_ERROR_DEVICE_LOST", "lost"),
                           ("Validation error: Buffer size 268435456 exceeds maxBufferSize 134217728", "buffer limit"),
                           ("VK_ERROR_OUT_OF_DEVICE_MEMORY", "memory"), ("Out of memory", "memory"),
                           ("Max buffer size for this GPU", "buffer limit"), ("exceeds maxStorageBufferBindingSize", "buffer limit"),
                           ("RESOURCE_EXHAUSTED: Max number of tokens reached, the context window is full.", "too long"),
                           ("RESOURCE_EXHAUSTED: Prefill input length exceeds available state entries", "too long"),
                           ("Chosen prefill work group size exceeds available state entries", "too long")):
            with self.subTest(log=log):
                self.assertEqual(check_original.lacks_room(log), words == "too long")
                probe = check_opens._result(1, "", log)
                self.assertIsNone(probe.opened)
                self.assertIn(words, probe.sentence)
                with mock.patch.object(check_answers, "_run_process", return_value=subprocess.CompletedProcess([], 1, "", log)) as run:
                    for line in (check_answers.compare_answers("old", "new", 512, "gpu", 1), check_drafts.compare_replies("new", "gpu", 1, 4)):
                        self.assertEqual(line.details, {"finished": False, "again": False})
                        self.assertIn(words, line.sentence)
                    self.assertEqual(run.call_count, 2)
        log = "Error while parsing WGSL: invalid\nDevice lost"
        self.assertTrue(check_opens._result(1, "", log).broken)
        with mock.patch.object(check_answers, "_run_process", return_value=subprocess.CompletedProcess([], 1, "{", log)):
            for ask, args in ((check_answers._ask, (512, "gpu", 1)), (check_drafts.ask, ("gpu", 1, "on"))):
                self.assertIn(check_answers.KERNEL_FAILURE, ask("new", *args)[1])

    def test_buffer_limit_does_not_hide_another_error(self):
        limit = "Validation error: buffer size exceeds maxStorageBufferBindingSize"
        for error in ("Validation error: invalid binding", "Error while parsing WGSL: invalid expression"):
            self.assertIn(error, check_answers.broken_kernel(limit + "\n" + error))

    def test_short_replies_check_the_gpu_log(self):
        done = subprocess.CompletedProcess([], 0, "[0, []]", "Error while parsing WGSL: invalid expression")
        with mock.patch("subprocess.run", return_value=done):
            line = check_replies.compare_replies("new", None, 1)
            self.assertFalse(line.passed)
            self.assertIn(check_answers.KERNEL_FAILURE, line.sentence)
            self.assertEqual(in_own_process("fast.check_original", "new"), ([0, []], None))

    def test_busy_gpu_can_be_tried_again(self):
        done = subprocess.CompletedProcess([], 1, "", "Failed to create DelegateKernelLiteRt: UNAVAILABLE: GPU is busy")
        with mock.patch.object(check_answers, "_run_process", return_value=done) as run:
            for line in (check_answers.compare_answers("old", "new", 512, "gpu", 1), check_drafts.compare_replies("new", "gpu", 1, 4)):
                self.assertEqual(line.details, {"finished": False})
                self.assertIn("GPU is busy", line.sentence)
            self.assertEqual(run.call_count, 4)

    def test_cut_records(self):
        for cut in ('{', '{"task": "', '{"task":"x","right":tr'):
            dead = subprocess.CompletedProcess([], -9, cut, "")
            with mock.patch.object(check_answers, "_run_process", return_value=dead) as run:
                self.assertFalse(check_answers.compare_answers("old", "new", 512, "cpu", 1).details["finished"])
                self.assertEqual(run.call_count, 2)
            with mock.patch("subprocess.run", return_value=dead) as run:
                self.assertFalse(check_agreement.asked("new", 1, 64).details["finished"])
                self.assertEqual(run.call_count, 2)
        for status in (-9, 0):
            worker = subprocess.CompletedProcess([], status, ['["kernels",true,"ok",{}]\n', '["logits",tr'], "")
            with mock.patch.object(check, "_own_process", return_value=nullcontext(worker)):
                lines = check.run_lines("worker")
                self.assertTrue(next(lines)[1].passed)
                if status:
                    self.assertFalse(next(lines)[1].details["finished"])
                else:
                    self.assertRaises(json.JSONDecodeError, next, lines)

    def test_resources_in_either_process(self):
        for number, words in ((errno.ENOSPC, "disk is full"), (errno.EDQUOT, "quota"), (errno.EMFILE, "ulimit -n")):
            error = OSError(number, os.strerror(number))
            for failure in (error, subprocess.CompletedProcess([], 1, "", str(error))):
                with mock.patch.object(check_answers, "_run_process", side_effect=[failure, failure]):
                    line = check_answers.compare_answers("old", "new", 512, "cpu", 1)
                self.assertFalse(line.details["finished"])
                self.assertIn(words, line.sentence)
                if number != errno.EMFILE:
                    self.assertIn(tempfile.gettempdir(), line.sentence)
            with mock.patch("fast.int2.has_int2", return_value=True), mock.patch.object(check_answers, "needs_copies", return_value=True), mock.patch("fast.int2.copies", side_effect=error):
                line = check_answers.cpu_answers(mock.Mock(), mock.Mock(), 512, 1)
            self.assertFalse(line.details["finished"])
            self.assertIn(words, line.sentence)
            with (mock.patch.object(check_original, "File", return_value=mock.Mock(mamba_fault=lambda: "", **{"decoder.subgraph.return_value.tensors": [], "decoder.signatures": []})),
                  mock.patch.object(check_original.cpu_budget, "checking", return_value=nullcontext(1)),
                  mock.patch.object(check_original, "compare_with_original", side_effect=error)):
                original = mock.MagicMock()
                original.config.hybrid = original.config.inkling = original.config.sage = None
                _, line = next(check_original.ends_told(check_original.checks("file", mock.Mock(), original, 1)))
            self.assertFalse(line.details["finished"])
            self.assertIn(words, line.sentence)

    def test_limits_without_numbers(self):
        def child(*args, stderr, **kwargs):
            stderr.write("OSError: [Errno 28] No space left on device\n")
            rows = [json.dumps([name, True, "ok", {}]) for name in ("kernels", "logits", "control")]
            return nullcontext(subprocess.CompletedProcess([], 1, rows, ""))

        with mock.patch.object(check, "_own_process", child):
            line = dict(check.run_lines("worker"))["limits"]
        self.assertFalse(line.details["finished"])
        self.assertIn("disk is full", line.sentence)
        self.assertEqual(plans.other_attention({"name": "limits", "passed": False}), [])
        self.assertTrue(plans.other_attention({"faults": [{"part": "prompt"}]}))

    def test_int2_disk_precheck(self):
        from test_int2 import write
        from fast.check_file import File

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tiny.litertlm"
        write(path)
        file = File(path)
        with (mock.patch("fast.check_answers.needs_copies", return_value=True),
              mock.patch("shutil.disk_usage", return_value=mock.Mock(free=0))):
            line = check_answers.cpu_answers(file, file, 512, 1)
            self.assertFalse(line.details["finished"])
            self.assertIn("INT4 copies", line.sentence)
            self.assertRaisesRegex(NotFinished, "INT4 copies", run_inplace.run_both, path, path, 1)

    def test_container_read_errors(self):
        from fast.check_line_ends import check as check_tokenizer

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        new, waiting = folder / "x.litertlm", folder / "x.unchecked.litertlm"
        waiting.write_bytes(b"finished")
        for code in (errno.EMFILE, errno.ENFILE, errno.ENOSPC, errno.EDQUOT, errno.EIO):
            for target in ("fast.container.open", "fast.container.mmap.mmap"):
                error = OSError(code, os.strerror(code), str(waiting))
                with (self.subTest(code=code, target=target), mock.patch(target, side_effect=error),
                      self.assertRaises(OSError) as raised, named_by_result(new, {})):
                    check_tokenizer(None, waiting, False)
                self.assertIs(raised.exception, error)
                self.assertEqual(list(folder.iterdir()), [waiting])

    def test_names_and_answers_are_not_diagnostics(self):
        for name in ("ENOSPC", "too many open files", "disk quota exceeded"):
            report = check.test_report(name + ".litertlm", "new", tell=lambda _: None)
            self.assertEqual(report["exit"], check.UNUSABLE)
            self.assertIn("there is no file", report["verdict"])
        for text in ("out of memory", "EMFILE", "context window is full", "WaitUntilAllDone timed out after 10m"):
            bad = subprocess.CompletedProcess([], 1, json.dumps({"answer": text}), "bad graph")
            with mock.patch("subprocess.run", side_effect=[subprocess.CompletedProcess([], 0, "{}", ""), bad]):
                self.assertRaisesRegex(Refused, "bad graph", run_inplace.same_lines, "answers", "old", "new", 1, None)

    def test_worker_stopped_in_a_letter(self):
        child = [sys.executable, "-c", "import os; os.write(1,b'{\\xe5'); os.write(2,b'\\xe5'); os.kill(os.getpid(),9)"]
        run = subprocess.run
        with mock.patch("subprocess.run", side_effect=lambda _, **how: run(child, **how)) as worker:
            self.assertFalse(check_agreement.asked("new", 1, 64).details["finished"])
            self.assertEqual(worker.call_count, 2)
            self.assertRaises(NotFinished, run_inplace.lines_of, "answers", "new", 1)
            self.assertRaises(NotFinished, in_own_process, "worker", "new")
        done = check_answers._run_process(child)
        self.assertEqual(done.returncode, -9)
        self.assertIn("\ufffd", done.stderr)
        invalid = [sys.executable, "-c", r"""import os; os.write(1,b'{"text":"\xe5"}')"""]
        self.assertRaises(UnicodeDecodeError, check_answers._run_process, invalid)

    def test_graph_exit_after_cut_record(self):
        def lines(rows, code):
            def worker(*args, stderr, **kwargs):
                os.write(stderr.fileno(), b"\xe5")
                return nullcontext(subprocess.CompletedProcess([], code, rows, ""))

            with mock.patch.object(check, "_own_process", worker):
                return list(check.run_lines("worker"))

        for first in (b"[", b'["kernels",true,"\xe5'):
            name, line = lines([first], -11)[0]
            self.assertEqual((name, line.passed), ("kernels", False))
            self.assertIn("exit -11", line.sentence)
            self.assertFalse(lines([first], -9)[0][1].details["finished"])
        self.assertRaises(UnicodeDecodeError, lines, [b'["kernels",true,"\xe5",{}]'], 0)
        good = [json.dumps([name, True, "ok", {}]).encode() for name in ("kernels", "logits", "control", "limits")]
        self.assertEqual(len(lines(good, -11)), 4)

    def test_checkpoint_gpu_probe(self):
        from test_original import write_original

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_original(folder, "llama")
        path = folder / "tiny.litertlm"
        write_tiny_file(path)
        for log, tries, words in (("Session 4 made no progress for 10m", 2, "10 minutes"), ("No GPU adapter", 1, "adapter")):
            probe = check_opens._result(1, "", log)
            for gpu in (True, False):
                with (mock.patch.object(check_original, "checks", return_value=[]), mock.patch.object(check_opens, "available", return_value=None),
                      mock.patch.object(check_opens, "_probe", return_value=probe) as opened, mock.patch.object(check_original, "judge_answers") as answer):
                    report = check.test_report(folder, path, gpu, 1, tell=lambda _: None)
                answer.assert_not_called()
                self.assertEqual(opened.call_count, tries if gpu else 1)
                self.assertEqual((report["exit"], report["passed"], report["finished"]), (int(gpu), not gpu, not gpu))
                if gpu:
                    line = report["checks"][-1]
                    self.assertFalse(line["passed"] or line["finished"] or line["again"])
                    self.assertIn(words, line["sentence"])
                    self.assertTrue(report["verdict"].startswith("Not finished"))

    def test_draft_capacity_and_delegate(self):
        row = dict(right=True, text="ok", passes=0, kept=0)
        off = subprocess.CompletedProcess([], 0, "\n".join(json.dumps(row) for _ in check_drafts.TASKS), "")
        verify = "No verify pass fits into the KV cache of 256 tokens"
        for log, words in (("Failed to modify graph with delegate\nFAILED_PRECONDITION: driver is too old", "driver"),
                           (verify, "larger context"), ("RESOURCE_EXHAUSTED: " + verify, "larger context")):
            probe = check_opens._result(1, "", log)
            self.assertIsNone(probe.opened)
            self.assertIn(words, probe.sentence)
            failure = subprocess.CompletedProcess([], 1, "", log)
            with mock.patch.object(check_answers, "_run_process", side_effect=[failure, off, failure]):
                for line in (check_answers.compare_answers("old", "new", 512, "gpu", 1), check_drafts.compare_replies("new", "gpu", 1, 4)):
                    self.assertEqual(line.details, {"finished": False, "again": False})
                    self.assertIn(words, line.sentence)

    def test_stopped_state_comparison(self):
        from fast import check_pair

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "old.litertlm"
        write_tiny_file(path)
        plan = mock.Mock(edits=[], header={}, needs_gpu=False)
        plan.check.return_value = {"what": "same"}
        plan.run.side_effect = lambda new, threads: run_inplace.run_both(path, new, threads)
        writer = plans.InPlace.__new__(plans.InPlace)
        writer.plan, writer.gpu_only = plan, False
        for log, tries in (("WaitUntilAllDone timed out after 10m", 2), ("context window is full", 1)):
            failure = subprocess.CompletedProcess([], 1, "", log)
            with (mock.patch("subprocess.run", return_value=failure) as run, mock.patch.object(check_pair, "plan_of_pair", return_value=plan)):
                pair = check.test_report(path, path, threads=1, no_gpu=True, tell=lambda _: None)
                report = {}
                self.assertIsNone(writer.test(path, path, path, False, 1, report, no_gpu=True))
            self.assertEqual(run.call_count, tries * 2)
            for result in (pair, report["test"]):
                line = result["checks"][-1]
                self.assertEqual((line["name"], line["again"], result["finished"]), ("states", False, False))
                self.assertNotIn("start the test again", result["verdict"])

    def test_a_context_that_is_full(self):
        for words in ("Input token ids are too long", "Not enough space left in the context window"):
            self.assertIsNone(no_room(RuntimeError(words)))
        self.assertRaisesRegex(RuntimeError, "another", no_room, RuntimeError("another"))

    def test_a_gpu_that_is_too_small(self):
        """The buffer limit belongs to the GPU, regardless of the old file."""
        words = "RESOURCE_EXHAUSTED: Buffer with size - 254279680 bytes can not be created. Max buffer size for this GPU - 134217728 bytes."
        small = subprocess.CompletedProcess([], 1, "", words)
        with mock.patch("fast.check_answers._run_process", return_value=small) as run:
            line = check_answers.compare_answers("old", "new", 512, "gpu", 2)
        run.assert_called_once()
        self.assertEqual((line.passed, line.details), (False, {"finished": False, "again": False}))
        self.assertIn("buffer limit", line.sentence)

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

        first, second = check_original.ends_told(lines())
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
            self.assertIn(f"Run it again with uv run fast.py test {old} {waiting}", done.stdout)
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

    def test_while_an_object_is_cleared_away(self):
        """Python drops an exception there. The stop must still end the command."""
        text = ("import signal, sys, time\nfrom fast import interrupted\n"
                "class Gone:\n    def __del__(self):\n        signal.raise_signal(int(sys.argv[1]))\n        time.sleep(0.01)\n"
                "interrupted.listen()\nx = Gone()\ndel x\nfor _ in range(500):\n    time.sleep(0.01)\nprint('it went on')\n")
        for number in SIGNALS:
            with self.subTest(signal=number.name):
                own = lambda: [signal.signal(s, signal.SIG_DFL if s != signal.SIGINT else signal.default_int_handler) for s in SIGNALS]
                done = subprocess.run([sys.executable, "-B", "-c", text, str(int(number))], cwd=HERE.parent, capture_output=True, text=True, preexec_fn=own)
                self.assertEqual((done.returncode, done.stdout, done.stderr), (128 + number, "", ""))

    def test_during_the_test(self):
        """Nothing is known about the new file then, so it is not called NEW.failed."""
        waiting = self.folder / "new.unchecked.litertlm"
        for number in SIGNALS:
            with self.subTest(signal=number.name), self.start() as process:
                while not waiting.exists() and process.poll() is None:
                    time.sleep(0.01)
                text, report, left = self.stopped(process, number)
                self.assertIn("new.unchecked.litertlm remains unchecked. Run uv run fast.py test old.litertlm", text)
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

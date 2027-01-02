"""The GPU open check, with child process stand-ins and a real software adapter."""
import io
import json
import os
import runpy
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import write_tiny_file

from fast import check_answers, check_drafts, check_opens, interrupted
from fast.plans import answered_on_gpu

CLI = HERE.parent / "fast.py"
ADAPTER = "Selected adapter: Test adapter, arch=test, vendor=test, backend=Vulkan, adapterType="
REASONS = [f"OPERATOR_{i}: reason {i}" for i in range(7)]
REFUSAL = "\n".join(["ERROR: " + check_opens.REFUSAL + ":", *REASONS, "19 operations will run on the GPU."])


def child(code=0, stdout="", stderr=""):
    process = mock.Mock(returncode=code)
    process.communicate.return_value = stdout, stderr
    return process


def taken(kind="Discrete GPU"):
    return child(stdout='OPEN "an answer"\n', stderr=ADAPTER + kind)


class Opens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.old = Path(folder.name).resolve() / "old.litertlm"  # a Mac's folder for temporary files is a link
        write_tiny_file(cls.old)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.new = self.folder / "new.litertlm"
        self.new.write_bytes(self.old.read_bytes())
        free = mock.patch.object(check_opens, "available", return_value=10**9)
        self.memory = free.start()
        self.addCleanup(free.stop)

    def children(self, *processes):
        return mock.patch.object(check_opens, "_own_process", side_effect=[nullcontext(p) for p in processes])

    def cli(self, *args):
        main = runpy.run_path(str(CLI))["main"]
        with mock.patch.object(sys, "argv", [str(CLI), *map(str, args)]), mock.patch.object(interrupted, "listen"):
            with redirect_stdout(io.StringIO()) as out:
                status = main()
        return status, out.getvalue()

    def test_taken(self):
        for kind, software in (("Discrete GPU", False), ("CPU / Software", True)):
            with self.subTest(kind=kind), self.children(taken(kind)) as run:
                line = check_opens.check_opens(self.old, self.new)
                self.assertTrue(line.passed)
                self.assertEqual(line.details["opened"], True)
                self.assertEqual(line.details["adapter"], {"name": "Test adapter", "software": software})
                self.assertIs(line.details["software"], software)
                self.assertEqual(line.details["says"], "an answer")
                self.assertNotIn("gpu", line.details)
                self.assertIn("Test adapter", line.sentence)
                self.assertEqual("software driver on the CPU" in line.sentence, software)
                self.assertEqual(run.call_args.args[0][-2:], ["fast.check_opens", str(self.new)])

    def test_one_token_repeated(self):
        """A GPU whose numbers ran over opens the file and picks the first token of the vocabulary each time."""
        def says(chat):
            return child(stdout=f"OPEN \"an answer\"\nCHAT {json.dumps(chat)}\n", stderr=ADAPTER + "Discrete GPU")

        self.assertEqual([check_opens.repeated(x) for x in ("!!!!!!", "<unk>"*6, " a"*6, "!!!!!", "", None, "Rome")], [True, True, True, False, False, False, False])
        with self.children(says("!!!!!!"), says("Rome")) as run:
            line = check_opens.check_opens(None, self.new)
        self.assertIs(line.passed, False)
        self.assertIn("'Rome'", line.sentence)
        self.assertIn("--activation-data-type fp32", line.sentence)
        self.assertEqual([call.args[0][-1] for call in run.call_args_list], [str(self.new), "cpu"])
        for what, old, replies, passed in (
                ("the same on a CPU", None, (says("!!!!!!"),), True), ("no CPU can run the file", None, (child(1),), True),
                ("the old file too", self.old, (says("Rome"), says("!!!!!!")), True), ("only the new file", self.old, (says("Rome"), says("Rome")), False)):
            with self.subTest(what), self.children(says("!!!!!!"), *replies):
                self.assertIs(check_opens.check_opens(old, self.new).passed, passed)
        with self.children(says("Rome")) as run:
            self.assertTrue(check_opens.check_opens(None, self.new).passed)
        run.assert_called_once()
        with self.children(child(-6, stdout='OPEN "an answer"\nTALK\n')):  # the chat ended the process, after the answer
            self.assertTrue(check_opens.check_opens(None, self.new).passed)

    def test_empty_reply(self):
        """The first token of the vocabulary ends a reply of some models, so an overflow leaves nothing to read."""
        def says(chat, code=0):
            return child(code, stdout=f"OPEN \"\"\nTALK\nCHAT {json.dumps(chat)}\n", stderr=ADAPTER + "Discrete GPU")

        for what, old, replies, passed in (
                ("the CPU answers", None, (says(""), says("Rome")), False), ("nor does the CPU", None, (says(""), says("")), True),
                ("the old file too", self.old, (says(""), says("Rome"), says("")), True), ("the chat could not be asked", None, (says(None),), True),
                ("a stop after that", None, (says(None, -6),), None)):
            with self.subTest(what), self.children(*replies) as run:
                self.assertIs(check_opens.check_opens(old, self.new).passed, passed)
                self.assertEqual(run.call_count, len(replies))

    def test_words_of_the_chat(self):
        engine = mock.MagicMock()
        engine.create_session.return_value.__enter__.return_value.run_decode.return_value.texts = ["Paris"]
        talk = engine.create_conversation.return_value.__enter__.return_value
        lm = mock.MagicMock()
        lm.Engine.return_value.__enter__.return_value = engine
        for reply, chat in (({"content": [{"type": "text", "text": "Rome"}]}, "Rome"), ({"content": []}, ""),
                            ({"content": [], "channels": {"thought": "Well"}}, "Well"), (RuntimeError("no template"), None)):
            talk.send_message.side_effect = [reply]
            with self.subTest(chat=chat), mock.patch.dict(sys.modules, litert_lm=lm), redirect_stdout(io.StringIO()) as out:
                check_opens._main("x.litertlm")
            self.assertEqual(out.getvalue().splitlines(), ['OPEN "Paris"', "TALK", "CHAT " + json.dumps(chat)])

    def test_slow_chat(self):
        """The time limit ends the chat, but the answer before it stands."""
        for said, passed in ((b'OPEN "an answer"\nTALK\n', True), (b'OPEN "an answer"\nTALK\nCHAT "Rome"\n', None), (b"", None), (None, None)):
            slow = child()
            slow.communicate.side_effect = subprocess.TimeoutExpired([], 300, output=said, stderr=(ADAPTER + "Discrete GPU").encode())
            with self.subTest(said=said), self.children(slow):
                line = check_opens.check_opens(None, self.new)
                self.assertIs(line.passed, passed)
                self.assertEqual(line.details["adapter"]["name"], "Test adapter")
                self.assertEqual("time limit" in line.sentence, not passed)

    def test_repeated_verdict(self):
        """The GPU took every operator, so there is none to report."""
        def says(chat):
            return child(stdout=f"OPEN \"an answer\"\nTALK\nCHAT {json.dumps(chat)}\n", stderr=ADAPTER + "Discrete GPU")

        with self.children(says("!!!!!!"), says("Rome"), says("Rome")):
            code, text = self.cli("test", self.old, self.new, "--json", "--threads", 2)
        self.assertEqual(code, 1, text)
        verdict = json.loads(text)["verdict"]
        self.assertTrue(verdict.endswith(check_opens.NOT_IN_16_BITS), verdict)

    def test_passed_verdict(self):
        with self.children(taken("CPU / Software")):
            code, text = self.cli("test", self.old, self.new, "--json", "--threads", 2)
        report = json.loads(text)
        self.assertEqual(code, 0, report)
        names = [line["name"] for line in report["checks"]]
        self.assertEqual(names[-3:], ["limits", "opens", "answers"])
        self.assertIn(check_opens.OPENED, report["verdict"])
        self.assertFalse(answered_on_gpu({"test": report}))

    def test_refused_file(self):
        self.new.unlink()
        report_path = self.folder / "report.json"
        with self.children(child(1, stderr=REFUSAL), taken()) as run:
            code, text = self.cli("file", self.old, self.new, "--json", report_path, "--threads", 2)
        self.assertEqual(code, 1, text)
        self.assertEqual([p.name for p in self.folder.glob("*.litertlm")], ["new.failed.litertlm"])
        checks = json.loads(report_path.read_text())["test"]["checks"]
        self.assertEqual([line["name"] for line in checks][-2:], ["limits", "opens"])
        self.assertEqual(checks[-1]["reasons"], REASONS[:5])
        self.assertFalse(checks[-1]["opened"])
        self.assertFalse(checks[-1]["passed"])
        self.assertEqual(run.call_args.args[0][-1], str(self.old))
        lines = text.splitlines()
        self.assertEqual([line.strip() for line in lines if line.lstrip().startswith("OPERATOR_")], REASONS[:5])
        self.assertTrue(lines[-1].endswith(check_opens.NOW), text)

    def test_delegate_status_is_a_refusal(self):
        invalid = "INVALID_ARGUMENT: Linear layout can not have more than one non-linear dimension"
        for message, reason in (("Failed to modify graph with delegate", invalid), ("Failed to create GPU Delegate", invalid),
                                ("Failed to create GPU Delegate", "INTERNAL: unsupported layout")):
            with self.subTest(message), self.children(child(1, stderr=f"{message}\nRuntimeError: {reason}\n"), taken()) as run:
                line = check_opens.check_opens(self.old, self.new)
                self.assertIs(line.details["opened"], False)
                self.assertEqual(line.details["reasons"], [reason])
                self.assertEqual(run.call_args.args[0][-1], str(self.old))
                self.assertIs(line.passed, False)
                self.assertIn(reason, line.sentence)

    def test_delegate_status_of_the_machine(self):
        for reason, said in (
            ("INTERNAL: Device lost", None), ("INTERNAL: Failed to request device", None), ("UNKNOWN: Could not get a WebGPU adapter", None),
            ("FAILED_PRECONDITION: driver is too old", None), ("UNAVAILABLE: No GPU adapter available", "the runtime found no GPU adapter."),
            ("UNAVAILABLE: GPU is busy", "the GPU open process ended with an unrecognized error (exit 1)."), ("RESOURCE_EXHAUSTED: vkAllocateMemory", "the GPU runtime ran out of memory."),
            ("INVALID_ARGUMENT: Max buffer size for this GPU is 1 byte", "a buffer of this file is over the buffer limit of this machine's GPU. Another GPU can still open it."),
        ):
            with self.subTest(reason=reason):
                probe = check_opens._result(1, "", ADAPTER + "GPU\nFailed to create DelegateKernelLiteRt: " + reason)
                self.assertIsNone(probe.opened)
                self.assertEqual(probe.sentence, said or reason)
        limit = "Failed to create DelegateKernelLiteRt: INVALID_ARGUMENT: Max buffer size for this GPU is 1 byte"
        probe = check_opens._result(1, "", ADAPTER.replace("a GPU", "a CPU") + "CPU\n" + limit)
        self.assertTrue(probe.adapter["software"])
        self.assertIsNone(probe.opened)
        self.assertRegex(probe.sentence, "^the runtime found no GPU here and tried .+, which computes on the CPU. .* This says nothing about a GPU.$")
        for reason in ("INVALID_ARGUMENT: device layout", "UNIMPLEMENTED: driver layout", "INTERNAL: no such kernel"):
            with self.subTest(reason=reason):
                probe = check_opens._result(1, "", ADAPTER + "GPU\nFailed to modify graph with delegate\n" + reason)
                self.assertIs(probe.opened, False)
                self.assertEqual(probe.reasons, (reason,))

    def test_kernel_failure_determines_the_filename(self):
        real = check_answers._ask
        for both in (True, False):
            def ask(path, context, backend, *args):
                if backend == "cpu":
                    return real(path, context, backend, *args)
                failure = check_answers.KERNEL_FAILURE if both or Path(path) != self.old else None
                return None, failure, None

            with self.subTest(both=both), mock.patch.object(check_answers, "_ask", ask):
                path = self.folder / f"kernel{both}.litertlm"
                code, text = self.cli("file", self.old, path, "--threads", 1, "--gpu")
                self.assertEqual(code, 1, text)
                self.assertTrue(path.with_suffix(".unchecked.litertlm" if both else ".failed.litertlm").exists(), text)
                if both:
                    self.assertIn("one kernel does not compile in either file, so this GPU path cannot check them", text)
                    self.assertNotIn("Run it again", text)

    def test_broken_in_both_files(self):
        reason = "Error while parsing WGSL: invalid expression"
        with self.children(child(stderr=reason), child(stderr=reason)):
            line = check_opens.check_opens(self.old, self.new)
        self.assertIsNone(line.passed)
        self.assertEqual(line.sentence, "one kernel does not compile in either file, so replies on this GPU path can be wrong or empty with both.")
        self.assertIn(reason, line.details["reasons"][0])

    def test_both_refused(self):
        with self.children(child(1, stderr=REFUSAL), child(1, stderr=REFUSAL)):
            line = check_opens.check_opens(self.old, self.new)
        self.assertIsNone(line.passed)
        self.assertIs(line.details["opened"], False)
        self.assertEqual(line.sentence, f"the GPU path refuses the old file as well as the new one ({REASONS[0]}). If this tool wrote the old file, make it again with this version.")

    def test_old_gave_no_verdict(self):
        with self.children(child(1, stderr=REFUSAL), child(-signal.SIGSEGV)):
            line = check_opens.check_opens(self.old, self.new)
        self.assertIsNone(line.passed)
        self.assertIn("old file gave no verdict", line.sentence)

    def test_runtime_diagnostics_with_successful_exit(self):
        for log, good in (("Validation error: invalid binding", False), ("Shape mismatch", False),
                          ("Invalid shader module", False), ("[Invalid ShaderModule", False),
                          ("WARNING: validation enabled. Shader cache unavailable.", True),
                          ("CPU warning: input shape changed. No errors.", True)):
            with self.subTest(log=log):
                probe = check_opens._result(0, 'OPEN "answer"', log)
                self.assertIs(probe.opened, good)
                self.assertEqual(probe.says, "answer" if good else None)
                ended = subprocess.CompletedProcess([], 0, '{"task":"x","right":true,"text":"y"}', log)
                with mock.patch.object(check_answers, "_run_process", return_value=ended):
                    found, why, _ = check_answers._ask_once(self.new, 1024, "gpu", 2, "1", ())
                self.assertEqual(found is not None, good)
                self.assertEqual(why is None, good)

    def test_a_kernel_that_does_not_compile(self):
        """The runtime goes on without it, ends as if nothing had happened, and says so in its log only. Whatever the process does then, the file is at fault."""
        log = ADAPTER + "Discrete GPU\nE0000 environment.cc:110] Validation error: Error while parsing WGSL: :43:102 error: unable to parse expression\n  {var x"
        late = child()
        late.communicate.side_effect = subprocess.TimeoutExpired([], 300, stderr=log.encode())
        for process in (child(stdout='OPEN "an answer"\n', stderr=log), child(-signal.SIGSEGV, stderr=log), late):
            for old, words in ((taken(), "answered with the old file"), (child(-signal.SIGSEGV), "(Error while parsing WGSL: :43:102 error: unable to parse expression).")):
                with self.subTest(words=words, code=process.returncode), self.children(process, old):
                    line = check_opens.check_opens(self.old, self.new)
                    self.assertIs(line.passed, False)
                    self.assertIs(line.details["opened"], False)
                    self.assertIn("the GPU path went on after an error", line.sentence)
                    self.assertIn(words, line.sentence)
        broken = child(stdout='OPEN "an answer"\n', stderr=log)
        with self.children(broken, broken):
            self.assertIsNone(check_opens.check_opens(self.old, self.new).passed)
        from fast.check_original import opens_alone

        with self.children(broken):
            self.assertIs(opens_alone(self.new, False).passed, False)
        for kind in ("[Invalid ShaderModule (unlabeled)] is invalid", "[Invalid ComputePipeline] is invalid"):
            self.assertIn(kind, check_answers.broken_kernel(f"x\n{kind} due to a previous error."))

    def test_answers_with_such_a_kernel_do_not_count(self):
        ended = subprocess.CompletedProcess([], 0, '{"task": "x", "right": true, "text": "y"}\n', "Error while parsing WGSL: :1:2 error")
        with mock.patch.object(check_answers, "_run_process", return_value=ended):
            found, why, _ = check_answers._ask_once(self.new, 1024, "gpu", 2, "1", ())
            self.assertIsNone(found)
            self.assertIn("the GPU path went on after an error", why)
            for mode in ("off", "on"):
                found, why, _ = check_drafts.ask(self.new, "gpu", 2, mode)
                self.assertIsNone(found)
                self.assertIn("the GPU path went on after an error", why)

    def test_no_verdict(self):
        cases = [
            (child(-signal.SIGSEGV, stdout='OPEN "answer"', stderr=REFUSAL), "SIGSEGV"),
            (child(1, stderr="INTERNAL: No adapters found"), "no GPU adapter"),
            (child(1, stderr="out of memory\n" + REFUSAL), "out of memory"),
            (child(1, stderr="Max buffer size for this GPU"), "buffer limit"),
            (child(1, stderr="unrecognized failure"), "unrecognized error"),
            (child(), "without an answer"),
        ]
        for process, reason in cases:
            with self.subTest(reason=reason), self.children(process) as run:
                line = check_opens.check_opens(self.old, self.new)
                self.assertIsNone(line.passed)
                self.assertIsNone(line.details["opened"])
                self.assertIn(reason, line.sentence)
                run.assert_called_once()

    def test_timeout(self):
        process = child()
        process.communicate.side_effect = subprocess.TimeoutExpired([], 300, stderr=(ADAPTER + "CPU / Software").encode())
        with self.children(process):
            probe = check_opens._probe(self.new, 2_000_000_000)
        process.communicate.assert_called_once_with(timeout=300)
        self.assertIsNone(probe.opened)
        self.assertTrue(probe.adapter["software"])
        self.assertIn("time limit", probe.sentence)

    def test_not_asked(self):
        for gpu, no_gpu, free, reason in ((True, False, 10**9, "--gpu"), (False, True, 10**9, "--no-gpu"), (False, False, 100, "available memory")):
            with self.subTest(reason=reason), self.children() as run:
                self.memory.return_value = free
                line = check_opens.check_opens(self.old, self.new, gpu, no_gpu)
                self.assertIsNone(line.passed)
                self.assertIsNone(line.details["opened"])
                self.assertEqual(line.details["seconds"], 0)
                self.assertIn(reason, line.sentence)
                run.assert_not_called()

    def test_file_for_another_path(self):
        for path in ("cpu", "metal", "opencl"):
            with self.subTest(path=path), self.children() as run:
                target = self.folder / f"{path}.litertlm"
                report = self.folder / f"{path}.json"
                code, text = self.cli("file", self.old, target, "--path", path, "--threads", 2, "--json", report)
                self.assertEqual(code, 0, text)
                line = next(line for line in json.loads(report.read_text())["test"]["checks"] if line["name"] == "opens")
                self.assertIsNone(line["passed"])
                self.assertIsNone(line["opened"])
                self.assertIn(f"the file is for {check_opens.PATH_NAMES[path]}", line["sentence"])
                run.assert_not_called()

    def test_without_an_old_file(self):
        """The command that writes from the original model has nothing to compare with: a refusal is told, and is no fault of the file."""
        from fast.check_original import opens_alone

        with self.children(child(1, stderr=REFUSAL)) as run:
            line = opens_alone(self.new, False)
        run.assert_called_once()
        self.assertTrue(line.passed)
        self.assertFalse(line.details["shown"] or line.details["opened"])
        self.assertIn(REASONS[0], line.sentence)
        self.assertIn("use it on a CPU here", line.sentence)
        with self.children(taken()):
            self.assertNotIn("shown", opens_alone(self.new, False).details)


class SoftwareDriver(unittest.TestCase):
    def test_tiny_file(self):
        icd = "/usr/share/vulkan/icd.d/lvp_icd.json"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.litertlm"
            write_tiny_file(path, vectors=True, layers=1, cache=64)
            with mock.patch.dict(os.environ, {"VK_ICD_FILENAMES": icd, "VK_DRIVER_FILES": icd}):
                line = check_opens.check_opens(path, path)
        print(f"GPU open on the tiny file took {line.details['seconds']} seconds.", file=sys.stderr)
        if "no GPU adapter" in line.sentence or "ended by SIG" in line.sentence:
            self.skipTest(line.sentence)
        self.assertTrue(line.passed, line)
        self.assertEqual(line.details["software"], sys.platform != "darwin", line)  # a Mac has no such driver: its own GPU opens the file
        self.assertIsInstance(line.details["says"], str)


if __name__ == "__main__":
    unittest.main()

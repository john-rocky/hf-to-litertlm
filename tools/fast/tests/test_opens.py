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

from fast import check_opens, interrupted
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

    def test_both_refused(self):
        with self.children(child(1, stderr=REFUSAL), child(1, stderr=REFUSAL)):
            line = check_opens.check_opens(self.old, self.new)
        self.assertIsNone(line.passed)
        self.assertIs(line.details["opened"], False)
        self.assertIn("both files", line.sentence)

    def test_old_gave_no_verdict(self):
        with self.children(child(1, stderr=REFUSAL), child(-signal.SIGSEGV)):
            line = check_opens.check_opens(self.old, self.new)
        self.assertIsNone(line.passed)
        self.assertIn("old file gave no verdict", line.sentence)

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
        from fast.model import opens_alone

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

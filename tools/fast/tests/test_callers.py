"""The exit codes and JSON fields that callers of `fast.py file` use. No download."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import OddDecoder  # noqa: E402
from fast.plans import plan_for  # noqa: E402

ABSENT = object()
# Case, exit, report, changed, same_weights.same, output name, input SHA-256, why_not (start or key words).
# An output name requires both output.path and output.sha256. An absent report has no fields.
CASES = (
    ("changed",          0, True,  True,   True,   "new.litertlm",           True,  None),
    ("metal",            0, True,  True,   True,   "new.litertlm",           True,  None),
    ("webgpu",           0, True,  True,   True,   "new.litertlm",           True,  None),
    ("opencl",           0, True,  True,   True,   "new.litertlm",           True,  None),
    ("cpu",              0, True,  True,   True,   "new.litertlm",           True,  None),
    ("whole path",       0, True,  True,   True,   "new.litertlm",           True,  None),
    ("already fast",     0, True,  False,  ABSENT, ABSENT,                   True,  "This file is in the fast form already."),
    ("in place",         0, True,  True,   True,   "new.litertlm",           True,  None),
    ("no model",         2, True,  False,  ABSENT, ABSENT,                   False, "does not hold"),
    ("missing input",    2, True,  False,  ABSENT, ABSENT,                   False, "there is no file"),
    ("missing NEW",      2, False, ABSENT, ABSENT, ABSENT,                   False, ABSENT),
    ("bad output name",  2, False, ABSENT, ABSENT, ABSENT,                   False, ABSENT),
    ("unsupported",      3, True,  False,  ABSENT, ABSENT,                   False, "only for a multiple of 4."),
    ("head already INT4", 3, False, ABSENT, ABSENT, ABSENT,                  False, ABSENT),
    ("failed check",     1, True,  True,   False,  "new.failed.litertlm",    True,  "The new file does not hold the weights of the old one."),
    ("unchecked",        1, True,  True,   True,   "new.unchecked.litertlm", True,  "GPU verification is incomplete."),
    ("tool fault",       4, True,  False,  ABSENT, "new.failed.litertlm",    True,  "The tool has a fault of its own."),
)

# Only the weight check is given a stand-in. The child still runs the script and writes its own report.
WEIGHT_CHECK = """\
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

case, sys.argv = sys.argv[1], sys.argv[2:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
from fast import rewrite

hash_weights = rewrite.weights_hash
calls = 0

def weights_hash(matrices):
    global calls
    calls += 1
    if case == "tool fault":
        raise RuntimeError("fault during the weight check")
    result = hash_weights(matrices)
    if calls == 2:
        result["sha256"] = "0" * 64
    return result

with patch.object(rewrite, "weights_hash", weights_hash):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Callers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        tiny_file.write_tiny_file(old := folder / "old.litertlm", cache=64, prompts=(16, 4))
        plan_for(old).write(fast := folder / "fast.litertlm")
        cls.plain, cls.fast = old.read_bytes(), fast.read_bytes()

    def call(self, folder, *words, check=None):
        prefix = ["-c", WEIGHT_CHECK, check] if check else []
        command = [sys.executable, "-B", *prefix, str(HERE.parent / "fast.py"), "file", *words, "--no-test", "--threads", "1"]
        threads = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1")
        return subprocess.run(command, cwd=folder, env=os.environ | threads, capture_output=True, text=True, timeout=25)

    def prepare(self, case, folder):
        old = folder / "old.litertlm"
        if case == "no model":
            old.write_text("no model", encoding="utf-8")
        elif case == "in place":
            with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
                tiny_file.write_tiny_file(old, cache=64, prompts=(16, 4))
        elif case in ("head already INT4", "unsupported"):
            tiny_file.write_tiny_file(old, bits=4 if case == "head already INT4" else 8,
                                      cache=62 if case == "unsupported" else 64, prompts=(16, 4))
        elif case in ("already fast", "unchecked"):
            old.write_bytes(self.fast)
        elif case != "missing input":
            old.write_bytes(self.plain)
        return old

    def field(self, report, name, expected_type):
        message = f"caller loses {name}"
        value = report
        parts = name.split(".")
        for i, part in enumerate(parts):
            self.assertIs(type(value), dict, f"{message}: {'.'.join(parts[:i]) or 'the report'} must be an object")
            if part not in value:
                self.assertIs(expected_type, ABSENT, f"{message}: field is missing")
                return ABSENT
            value = value[part]
        self.assertIsNot(expected_type, ABSENT, f"caller sees unexpected {name}: {value!r}")
        self.assertIs(type(value), expected_type, f"{message}: expected {expected_type.__name__}, got {type(value).__name__}")
        return value

    def test_file(self):
        options = {path: ("--path", path) for path in ("metal", "webgpu", "opencl", "cpu")} | {
            "in place": ("--in-place",),
            "missing NEW": ("--in-place",),
            "head already INT4": ("--form", "head.int4", "--original", "."),
            "unchecked": ("--in-place", "--form", "activations.fp16_fp32_accum"),
        }
        with tempfile.TemporaryDirectory() as name, ThreadPoolExecutor(max_workers=2) as callers:
            runs = []
            for row in CASES:
                case = row[0]
                folder = Path(name, case)
                folder.mkdir()
                old = self.prepare(case, folder)
                before = sha256(old) if old.exists() else None
                new = {"missing NEW": (), "bad output name": ("new.txt",)}.get(case, ("new.litertlm",))
                if case == "whole path":  # a path that the tool could write in another way
                    (folder / "up").mkdir()
                    new = (f"{folder}/up/../new.litertlm",)
                report_file = folder / "report.json"
                check = case if case in ("failed check", "tool fault") else None
                run = callers.submit(self.call, folder, old.name, *new, "--json", report_file.name, *options.get(case, ()), check=check)
                runs.append((row, report_file, old, before, new, run))
            for row, report_file, old, before, new, run in runs:
                with self.subTest(case=row[0]):
                    self.check_case(row, report_file, old, before, new, run.result())

    def check_case(self, row, report_file, old, before, new, done):
        case, code, has_report, changed, same, output, has_input, why = row
        folder = report_file.parent
        self.assertEqual(done.returncode, code, f"caller loses exit code {code} for {case}\n{done.stdout}{done.stderr}")
        self.assertEqual(report_file.is_file(), has_report, f"caller expects report.json to {'exist' if has_report else 'be absent'}")
        written = sorted(path.name for path in folder.glob("new*"))
        self.assertEqual(written, [] if output is ABSENT else [output], "caller cannot find the expected model on disk")
        self.assertEqual(sha256(old) if old.exists() else None, before, "caller loses the original input")
        if not has_report:
            return
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
        except ValueError as error:
            self.fail(f"caller cannot read report.json: {error}")
        self.assertEqual(self.field(report, "exit", int), done.returncode, "caller sees different exit codes in JSON and the process")
        self.assertIs(self.field(report, "changed", bool), changed, "caller gets the wrong changed flag")
        self.assertIs(self.field(report, "same_weights.same", ABSENT if same is ABSENT else bool), same,
                      "caller gets the wrong same_weights.same flag")
        path = self.field(report, "output.path", ABSENT if output is ABSENT else str)
        digest = self.field(report, "output.sha256", ABSENT if output is ABSENT else str)
        if output is not ABSENT:
            if output == "new.litertlm":
                self.assertEqual(path, *new, "output.path is not the path that the caller gave")
            else:
                self.assertEqual(folder / path, folder / output, "output.path sends the caller to the wrong file")
            self.assertEqual(digest, sha256(folder / output), "output.sha256 does not match the written file")
        input_digest = self.field(report, "input.sha256", str if has_input else ABSENT)
        if has_input:
            self.assertEqual(input_digest, before, "input.sha256 does not match the original file")
        reason = self.field(report, "why_not", type(why))
        if why is not None:
            self.assertIn(why, reason, "why_not no longer tells the caller what happened")
            self.assertEqual(reason.splitlines(), [reason], "why_not is not one line")


if __name__ == "__main__":
    unittest.main()

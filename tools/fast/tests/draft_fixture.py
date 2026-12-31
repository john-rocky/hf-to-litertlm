"""Small local models for the draft command and its checks."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tests.test_drafter import DFLASH, DSPARK, LANGUAGE as BASE_LANGUAGE, LIBRARY, write_drafter
from tests.test_original import VOCAB, write_original

TOOL = Path(__file__).resolve().parents[1] / "fast.py"
LANGUAGE = replace(BASE_LANGUAGE, vocab=VOCAB)
LICENCE = "apache-2.0"


def command(folder, *words):
    environment = os.environ | {
        "HF_HUB_OFFLINE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, "-B", str(TOOL), *map(str, words)],
        cwd=folder, env=environment, capture_output=True, text=True,
    )


def model(folder, original, output, *options, context=256):
    return command(folder, "model", original, output, "--context", context, "--no-test", "--threads", 1, *options)


def draft(folder, old, drafter, new, *options):
    return command(folder, "draft", old, drafter, new, "--threads", 1, *options)


def original_at(folder, name, kind="llama", weights=None, **settings):
    path = folder / name
    path.mkdir()
    return write_original(path, kind, weights, **settings)


def drafter_at(folder, name, kind="dspark", short=False, **weights):
    settings = (DSPARK | {"markov_rank": 32}) if kind == "dspark" else DFLASH
    block = 6 if kind == "dspark" else 7
    settings = settings | {"block_size": block, "vocab_size": VOCAB}
    if short:
        settings = LIBRARY | {
            "speculators_model_type": kind,
            "sample_from_anchor": kind == "dspark",
            "block_size": settings["block_size"],
            "draft_vocab_size": 64,
            "transformer_layer_config": LIBRARY["transformer_layer_config"] | {"vocab_size": VOCAB},
        }
        if kind == "dspark":
            settings |= {"markov_rank": 32}
    path = write_drafter(folder / name, settings, LANGUAGE, **weights)
    (path / "README.md").write_text(f"---\nlicense: {LICENCE}\n---\n")
    return path


def size_and_hash(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class DraftCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)

    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=self.folder)
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)

    def ended(self, done, code):
        text = done.stdout + done.stderr
        self.assertEqual(done.returncode, code, text)
        self.assertNotIn("Traceback", text)

    def build(self, original, name, *options, context=256):
        old = self.work / name
        self.ended(model(self.work, original, old, *options, context=context), 0)
        self.assertTrue(old.is_file())
        return old

    def write(self, old, drafter, *options, code=0):
        before = set(self.work.iterdir())
        new, report = self.work / "new.litertlm", self.work / "report.json"
        done = draft(self.work, old, drafter, new, *options, "--json", report)
        self.ended(done, code)
        output = new if code == 0 else self.work / "new.failed.litertlm"
        self.assertEqual(set(self.work.iterdir()), before | {output, report})
        self.assertTrue(output.is_file())
        return output, json.loads(report.read_text()), done

    def refused(self, sentence, *options, old=None, drafter=None, code=3, existing=False):
        if old is None:
            old = self.old
        if drafter is None:
            drafter = self.drafter
        new = self.work / "new.litertlm"
        if existing:
            new.write_bytes(b"already here")
        before = set(self.work.rglob("*"))
        old_data = old.read_bytes() if old.is_file() else None
        done = draft(self.work, old, drafter, new, "--no-test", *options)
        self.ended(done, code)
        self.assertEqual(done.stderr.splitlines()[-1], sentence)
        self.assertEqual(set(self.work.rglob("*")), before)
        if old_data is not None:
            self.assertEqual(old.read_bytes(), old_data)
        if existing:
            self.assertEqual(new.read_bytes(), b"already here")

    def check_results(self, report, done, replies_passed):
        self.assertIs(report["changed"], True)
        self.assertEqual(report["exit"], done.returncode)
        self.assertEqual(set(report["test"]), {"passed", "checks", "complete", "not_run"})
        self.assertIs(report["test"]["passed"], replies_passed is not False)
        checks = graphs, numbers, sizes, opens, replies = report["test"]["checks"]
        missing = [check["name"] for check in checks if check["passed"] is None]
        self.assertIs(report["test"]["complete"], not missing)
        self.assertEqual(report["test"]["not_run"], missing)
        self.assertEqual([check["name"] for check in checks], ["graphs", "numbers", "range", "opens", "replies"])
        self.assertIn(opens["passed"], [None] if replies_passed is None else [None, True], opens["sentence"])  # not every machine has a GPU path
        gpu = opens["passed"] and opens.get("software") is False or replies.get("gpu")
        warning = "look at   No GPU has opened the new file. Before you share it, ask it a question on the GPU that it is for."
        self.assertEqual(warning in done.stdout, report["meant_for"]["path"] != "cpu" and not gpu and replies_passed is not False)
        self.assertEqual(set(graphs), {"name", "passed", "sentence"})
        self.assertIs(graphs["passed"], True, graphs["sentence"])
        self.assertIn("graphs are the ones that were proved", graphs["sentence"])
        self.assertEqual(set(numbers), {"name", "passed", "sentence", "weights"})
        self.assertIs(numbers["passed"], True, numbers["sentence"])
        self.assertIn("every byte as computed", numbers["sentence"])
        self.assertGreater(numbers["weights"], 0)
        self.assertEqual(set(sizes), {"name", "passed", "sentence"})
        self.assertIs(sizes["passed"], None if replies_passed is None else True, sizes["sentence"])
        self.assertIs(replies["passed"], replies_passed, replies["sentence"])
        for check in checks:
            status = {True: "ok", False: "FAILED", None: "not run"}[check["passed"]]
            self.assertIn(f"{check['name']:9} {status:7} {check['sentence']}", done.stdout)
        if replies_passed is None:
            self.assertEqual(replies, {"name": "replies", "passed": None, "sentence": "not asked: --no-test"})
        return replies

    def check_runtime_report(self, replies, passed):
        self.assertEqual(set(replies), {
            "name", "passed", "sentence", "backend", "adapter", "gpu", "replies", "tokens_for_each_pass",
        })
        self.assertEqual((replies["backend"], replies["adapter"], replies["gpu"]), ("cpu", None, False))
        self.assertEqual(set(replies["replies"]), {"off", "on"})
        off, on = replies["replies"]["off"], replies["replies"]["on"]
        self.assertEqual((len(off), len(on)), (4, 4))
        for plain, drafted in zip(off, on):
            self.assertEqual(set(plain), {"text", "right", "passes", "kept"})
            self.assertEqual(set(drafted), set(plain))
            self.assertEqual(drafted["text"], plain["text"])
            self.assertTrue(plain["text"].strip())
            self.assertIs(plain["right"], False)
            self.assertIs(drafted["right"], False)
            self.assertEqual((plain["passes"], plain["kept"]), (0, 0))
            self.assertGreater(drafted["passes"], 0)
            self.assertGreaterEqual(drafted["kept"], drafted["passes"])
        each = round(sum(reply["kept"] for reply in on) / sum(reply["passes"] for reply in on), 2)
        self.assertEqual(replies["tokens_for_each_pass"], each)
        if passed:
            self.assertGreater(each, 4)
        else:
            self.assertLess(each, 1.5)
            self.assertIn("Too few tokens per pass", replies["sentence"])


class LocalDraftCase(DraftCase):
    context = 256

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.original = original_at(cls.folder, "language")
        cls.old = cls.folder / "old.litertlm"
        done = model(cls.folder, cls.original, cls.old, "--bits", 8, context=cls.context)
        if done.returncode:
            raise RuntimeError(done.stdout + done.stderr)
        cls.old_bytes = cls.old.read_bytes()
        cls.drafter = drafter_at(cls.folder, "random-drafter")

    def tearDown(self):
        self.assertEqual(self.old.read_bytes(), self.old_bytes)

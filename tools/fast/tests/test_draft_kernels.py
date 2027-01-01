"""A tiny file with each kind of draft model, opened on the GPU path of the released runtime. Linux needs Mesa's software driver for it.

LiteRT-LM 0.21.0 goes on without a kernel that does not compile, and a CPU never makes these kernels: only the log of the GPU path tells."""
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_dflash2 import C, SMALL  # noqa: E402
from test_draft_kinds import arguments, checkpoint, old_file  # noqa: E402
from test_drafter import write_drafter  # noqa: E402

from fast import check_opens  # noqa: E402
from fast.graph import Graph, INT32  # noqa: E402
from tests.draft_fixture import DraftCase, draft, drafter_at, model, original_at  # noqa: E402

DRIVER = os.environ.get("VK_DRIVER_FILES") or "/usr/share/vulkan/icd.d/lvp_icd.json"


class Kernels(DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.old = cls.folder / "old.litertlm"
        done = model(cls.folder, original_at(cls.folder, "original"), cls.old, "--bits", 8)
        if done.returncode:
            raise RuntimeError(done.stdout + done.stderr)

    def opened(self, path):
        with mock.patch.dict(os.environ, {"VK_ICD_FILENAMES": DRIVER, "VK_DRIVER_FILES": DRIVER}):
            probe = check_opens._probe(path, path.stat().st_size, 2)
        if "no GPU adapter" in probe.sentence:
            self.skipTest(probe.sentence)
        return probe

    def dflash2(self):
        return write_drafter(self.folder / f"dflash2-{self.id().split('.')[-1]}", SMALL | dict(vocab_size=128), replace(C, vocab=128))

    def test_every_kind_compiles(self):
        made = {}
        for kind, folder in (("dspark", drafter_at(self.folder, "dspark")), ("dflash", drafter_at(self.folder, "dflash", "dflash")), ("dflash2", self.dflash2())):
            made[kind] = self.work / f"{kind}.litertlm"
            self.ended(draft(self.work, self.old, folder, made[kind], "--no-test"), 0)
        made["rows"] = self.work / "rows.litertlm"
        self.ended(draft(self.work, self.old, self.folder / "dflash", made["rows"], "--path", "metal", "--no-test"), 0)
        parent = self.work / "parent"
        parent.mkdir()
        checkpoint(parent)
        made["look_ahead"] = self.work / "look_ahead.litertlm"
        args = arguments(old_file(parent), parent, made["look_ahead"], "--no-test")
        with redirect_stdout(StringIO()):
            self.assertEqual(args.run(args), 0)
        for kind, path in made.items():
            with self.subTest(kind):
                probe = self.opened(path)
                self.assertFalse(probe.broken, probe.sentence)
                self.assertIsNot(probe.opened, False, probe.sentence)
                if probe.opened:
                    print(f"\nGPU open  {kind} opened and answered.", flush=True)
                else:
                    self.assertIn("ended by ", probe.sentence)
                    print(f"\nGPU open  {kind} {probe.sentence}", flush=True)

    def test_a_list_with_one_axis_does_not(self):
        """The numbers of the 256 groups as a plain list, without the check of the writer: the static check and the log both refuse the file."""
        constant = Graph.constant

        def plain(g, values, shape, type=0, shared=True):
            if type == INT32 and len(shape) == 3 and shape[:2] == [1, 1] and shape[2] > 1:
                shape = shape[2:]
            return constant(g, values, shape, type, shared)

        new, report = self.work / "new.litertlm", self.work / "report.json"
        args = arguments(self.old, self.dflash2(), new, "--no-test", "--json", str(report))
        with mock.patch.object(Graph, "constant", plain), mock.patch.object(Graph, "whole_on_a_gpu"), redirect_stdout(StringIO()):
            self.assertEqual(args.run(args), 1)
        self.assertIn("a constant list of whole numbers with fewer axes", json.loads(report.read_text())["test"]["checks"][-1]["sentence"])
        probe = self.opened(self.work / "new.failed.litertlm")
        self.assertTrue(probe.broken, probe.sentence)
        self.assertIn("the GPU path went on after an error", probe.sentence)


if __name__ == "__main__":
    unittest.main()

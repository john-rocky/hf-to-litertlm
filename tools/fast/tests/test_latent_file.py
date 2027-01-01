"""Write the two-shard models, read the bytes back and run the released CPU path."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from fast import model
from fast.check import test_report as checkpoint_report
from tests.latent_model import CLASSES, checkpoint
from tests.test_original import Folder, run_model


class Written(Folder):
    def write(self, kind, *options):
        extra = dict(initializer_range=.02) if kind == "deepseek_v3" else {}
        checkpoint(self.folder, kind, **extra)
        path = self.folder / (kind + ".litertlm")
        code, result = run_model(self.folder, path, "--bits", 4, "--context", 256, "--threads", 1, *options)
        self.assertEqual(code, 0, result)
        self.assertIn("every byte as computed", result)
        return path

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs the released runtime")
    def test_full_checkpoint_comparison(self):
        for kind in CLASSES:
            with self.subTest(kind=kind):
                path = self.write(kind)
                report = checkpoint_report(self.folder, path, False, 1, no_gpu=True)
                self.assertTrue(report["passed"], report)
                checks = {line["name"]: line for line in report["checks"]}
                for name in ("weights", "kernels", "logits", "control", "limits", "prompts", "agreement", "sums", "answers"):
                    self.assertTrue(checks[name]["passed"], checks[name])

    def test_text_inputs(self):
        pieces = np.random.default_rng(77).integers(3, 259, (8, 32)).tolist()
        for piece in pieces:
            piece[0] = 1
        with patch.object(model, "text_pieces", return_value=pieces), patch.object(model, "prove_graph", return_value=0), \
                patch.object(model, "check_template", return_value=("", True, None)):
            for kind in ("glm4_moe_lite", "deepseek_v3"):
                with self.subTest(kind=kind):
                    self.write(kind, "--rounding", "text")

    def test_packed_shared_experts(self):
        from fast.check_file import File
        from fast.check_rounding import compare_with_original

        for kind in ("glm4_moe_lite", "deepseek_v3"):
            with self.subTest(kind=kind):
                path = self.write(kind, "--form", "experts.with_dense")
                line = compare_with_original(File(path), self.folder, 1)
                self.assertTrue(line.passed, line.sentence)

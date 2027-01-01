"""Write the original as four-bit weights and check it on the released runtime."""
from fast.check import test_report as comparison
from tests.corrected_model import CLASSES, checkpoint
from tests.test_original import Folder, run_model


class Written(Folder):
    def test_full_checkpoint_comparison(self):
        for kind in CLASSES:
            with self.subTest(kind=kind):
                checkpoint(self.folder, kind)
                path = self.folder / (kind + ".litertlm")
                code, log = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 256)
                self.assertEqual(code, 0, log)
                report = comparison(self.folder, path, False, 1, no_gpu=True)
                checks = {x["name"]: x for x in report["checks"]}
                self.assertTrue(report["passed"], [x for x in checks.values() if not x["passed"]])
                for name in ("weights", "kernels", "logits", "control", "limits", "prompts", "agreement", "sums", "answers"):
                    self.assertTrue(checks[name]["passed"], checks[name])
                print(kind, path.stat().st_size, list(checks))

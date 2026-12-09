import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_quality


class VerifierTimeoutTests(unittest.TestCase):
    @patch.dict(os.environ)
    def test_default_timeout_by_token_budget(self):
        os.environ.pop("VERIFY_TIMEOUT_S", None)
        for budget, seconds in ((512, 600), (3200, 1186), (4400, 1586)):
            with self.subTest(budget=budget):
                self.assertEqual(verify_quality.verifier_timeout(budget), seconds)

    @patch.dict(os.environ, VERIFY_TIMEOUT_S="37")
    def test_explicit_timeout_overrides_budget(self):
        self.assertEqual(verify_quality.verifier_timeout(4400), 37)

    @patch.dict(os.environ)
    @patch.object(verify_quality.subprocess, "run")
    def test_run_verifier_uses_retry_budget_for_subprocess(self, run):
        os.environ.pop("VERIFY_TIMEOUT_S", None)
        run.return_value = subprocess.CompletedProcess([], 0, "OUTPUT: [0.9]", "")
        verify_quality.run_verifier("verifier", "model.litertlm", "Compare", 4400, backend="cpu")
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["timeout"], 1586)


if __name__ == "__main__":
    unittest.main()

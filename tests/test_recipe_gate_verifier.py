"""Check the verifier selected by the conversion exit gate without loading a model."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_bundle
import convert


class RecipeGateVerifier(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.mac_verifier = self.out / "litert-mac-verify"
        self.cli = str(self.out / "bin" / "litert-lm")
        self.recipe = convert.HYBRID_RECIPE["granitemoehybrid"]

    def check_gate(self, platform, recipe, expect_cli, image=None):
        bundle = self.out / "model_int8.litertlm"
        bundle.touch()
        args = SimpleNamespace(no_gate=False, smoke=False, gate_script=None,
                               reference=None, min_correct=6)
        report = {"output_dir": str(self.out), "bundle_bytes": 0, "model": "org/model", "revision": "pinned"}
        if image is not None:
            report["image_gate"] = image
        score = {"score": 8, "of": 8, "passed": True, "degenerate": False}
        check = {"engine": "test", "backend": "cpu", "seconds": 0, "answer_head": "pineapple",
                 "pass": True, "arithmetic": {"answer_head": "42"}}

        def run_gate(cmd, *, text, env):
            self.assertEqual(cmd[:8], [sys.executable, str(convert.VERIFY), str(bundle),
                                       "--max-tokens", "512", "--min-correct", "6", "--json"])
            options = ["--backend", "cpu"]
            if expect_cli:
                options = ["--verifier", str(convert.CLI_VERIFIER)] + options
                self.assertEqual(env["LITERT_LM_CLI"], self.cli)
            else:
                self.assertIsNone(env)
            self.assertEqual(cmd[9:], options)
            Path(cmd[8]).write_text(json.dumps(score))
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(sys, "platform", platform), \
                patch.object(convert, "DEFAULT_VERIFIER", self.mac_verifier), \
                patch.object(convert, "resolve_litert_lm_cli", return_value=self.cli), \
                patch.object(convert, "converter_info", return_value={"repo_commit": "commit"}), \
                patch.object(convert, "check_chat_turns", return_value={"passed": True, "turns": [{}, {}, {}]}), \
                patch.object(subprocess, "run", side_effect=run_gate) as run, \
                patch.object(check_bundle, "check", return_value=check), \
                self.assertRaises(SystemExit) as stopped:
            convert.finish_conversion(args, report, self.out, bundle, None, None,
                                      recipe=recipe, gate_backend="cpu")
        run.assert_called_once()
        self.assertEqual(stopped.exception.code, int(image is not None and not image["passed"]))
        if image is not None:
            combined = json.loads((self.out / "gate.json").read_text())
            self.assertTrue(combined["text_passed"])
            self.assertEqual(combined["image"], image)
            self.assertEqual(combined["passed"], image["passed"])
        expected = dict(score)
        if expect_cli:
            expected.update(engine="litert-lm CLI (scripts/litert_lm_cli_verifier.py)", backend="cpu")
        self.assertEqual(report["gate"], expected)

    def test_linux_recipe_uses_cli_even_with_mac_binary_present(self):
        self.mac_verifier.touch(mode=0o755)
        self.check_gate("linux", self.recipe, expect_cli=True)

    def test_mac_recipe_with_missing_binary_uses_cli(self):
        self.check_gate("darwin", self.recipe, expect_cli=True)

    def test_mac_recipe_with_non_executable_binary_uses_cli(self):
        self.mac_verifier.touch(mode=0o644)
        self.check_gate("darwin", self.recipe, expect_cli=True)

    def test_mac_recipe_with_executable_keeps_default_verifier(self):
        self.mac_verifier.touch(mode=0o755)
        self.check_gate("darwin", self.recipe, expect_cli=False)

    def test_stock_on_mac_uses_cli_even_with_mac_binary_present(self):
        self.mac_verifier.touch(mode=0o755)
        self.check_gate("darwin", None, expect_cli=True)


    def test_image_failure_is_part_of_the_published_gate(self):
        self.check_gate("linux", None, True, image={"passed": False, "first_token_flips": 2})

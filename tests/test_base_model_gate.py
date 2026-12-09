"""Choose the exit check for text models without downloading or loading a checkpoint."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert


class BaseModelGate(unittest.TestCase):
    def test_base_suffix_of_repo_name(self):
        cases = {
            "Qwen/Qwen3-0.6B-Base": True,
            "Qwen/Qwen3-1.7B-Base": True,
            "org/model-base": True,
            "Qwen/Qwen3-1.7B": False,
            "org/model-Base-Instruct": False,
            "org/model-Chat": False,
            "org/database": False,
            "org/model-baseline": False,
            "org-base/model": False,
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                self.assertEqual(convert.base_model_decision(model), {"detected": expected, "by": "name"})

    def test_overrides_win_over_name(self):
        self.assertEqual(convert.base_model_decision("org/model", True), {"detected": True, "by": "--base"})
        self.assertEqual(convert.base_model_decision("org/model-Base", False), {"detected": False, "by": "--no-base"})

    def test_gate_selection_with_a_template(self):
        for model, override, expected in (
            ("Qwen/Qwen3-1.7B-Base", None, True),
            ("Qwen/Qwen3-1.7B", None, False),
            ("org/model", True, True),
            ("org/model-Base", False, False),
        ):
            with self.subTest(model=model, override=override):
                decisions = {"template": {"form": "dual"}, "base_model": convert.base_model_decision(model, override)}
                self.assertEqual(convert.uses_continuation_gate(decisions), expected)

    def test_absent_template_still_uses_continuations_with_no_base(self):
        decisions = {"template": {"form": "none", "absent": True},
                     "base_model": convert.base_model_decision("org/model-Base", False)}
        self.assertTrue(convert.uses_continuation_gate(decisions))

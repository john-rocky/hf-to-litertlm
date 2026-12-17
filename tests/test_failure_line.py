"""First matching hint for converter and checker failures, including overlapping messages."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from failure_line import HINTS, failure


# Exercise every listed stage. The quality check messages also occur in test_source_reference.py.
EXAMPLES = {
    "revision_not_found": "revision abc not found in org/model",
    "repo_not_found": "model not found on the Hub: org/model",
    "rate_limited": "HTTP 429",
    "checksum_mismatch": "model.safetensors: size mismatch",
    "hybrid_without_model_ext": "AttributeError: linear_key_head_dim",
    "data_dependent_guard": "GuardOnDataDependentSymNode: Eq(u0, 1)",
    "template_unwrapped": "the runtime's render differs from transformers' in c1, c2, c3",
    "echo_missing": "the answer does not carry 'pineapple' from the prompt: 'Fruit'",
    "echo_lost": "the answer does not carry 'pineapple' from the prompt, which the source model repeats in float32: "
                 "'Repeat pi\u00f1ata.'",
    "source_loops": "8-question check 1/8 (bar 6/8, degenerate); the source model in float32: 1/8, degenerate",
    "lost_source_answers": "8-question check 5/8 (bar 6/8); the source model in float32: 5/8; "
                           "wrong on 17+25=42 the source model answers right",
    "continuation_source_size_limit": "continuation source size limit: parameter count unavailable",
    "continuation_check": "continuation check 0/8 (bar 6/8)",
    "continuation_verifier": "continuation verifier did not finish (exit 2)",
    "degenerate_gate_regression": "8-question check 0/8 (bar 6/8, degenerate); 1 newly degenerate",
    "shared_degeneracy": "8-question check 0/8 (bar 6/8, degenerate); all degenerate replies also fail in float32",
    "quality_gate": "8-question check 4/8 (bar 6/8); the source model in float32: 5/8",
    "asr_gate_system_gl": "ImportError: libGL.so.1",
    "time_cap": "timeout after 60 s",
    "no_cli": "litert-lm CLI not found",
    "runtime_error_as_answer": "the answer does not carry 'pineapple' from the prompt: 'An error occurred'",
    "remote_code_architecture": "remote_code: config.json declares auto_map (['AutoConfig', 'AutoModel']) "
                                "and model_type 'new-model' is not in transformers — the architecture lives in repo code",
}


class FailureHints(unittest.TestCase):
    def test_first_match(self):
        rows = {row["id"]: row for row in json.loads(HINTS.read_text())["hints"]}
        for key, what in EXAMPLES.items():
            row = rows[key]
            context = ""
            for stage in row["stages"]:
                with self.subTest(row=key, stage=stage):
                    self.assertEqual(failure(stage, what, context=context)["hint"], row["hint"])

    def test_adapter_refusal_keeps_its_hint(self):
        action = "merge the adapter into the base yourself, then convert the merged repo"
        what = "remote_code: base org/model is model_type 'klm', which converts only through its family recipe"
        self.assertEqual(failure("gate", what, hint=action)["hint"], action)


if __name__ == "__main__":
    unittest.main()

"""Exercise the echo verdict through the converter's exit gate with controlled CLI output."""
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
from verify_quality import QUESTIONS, SUFFIX

LOOP = "PINEAPPLE is a tropical fruit. " * 5


class EchoReference(unittest.TestCase):
    def verdict(self, candidate, source, *, prompt=check_bundle.PROMPT, dtype="float32",
                revision="abc", returncode=0, context=4096, form="string", automatic=False, gate_passes=True):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ref = out / "reference.json"
            rows = [{"messages": [{"role": "user", "content": q + SUFFIX}], "decoded_text": "Tokyo"}
                    for _, q, _ in QUESTIONS]
            data = {
                "model": "org/model", "revision": revision, "dtype": dtype, "content_form": form,
                "source": "transformers float32 CPU, greedy, scripts/source_reference.py",
                "prompts": rows + [{"messages": [{"role": "user", "content": prompt}],
                                    "decoded_text": source, "max_tokens": context}],
            }
            ref.write_text(json.dumps(data))
            args = SimpleNamespace(model="org/model", no_gate=False, smoke=False, gate_script=None,
                                   reference=None if automatic else str(ref), min_correct=6, keep_merged=False)
            report = {"output_dir": d, "revision": "abc", "bundle_bytes": 1,
                      "decisions": {"params": 400_000_000 if automatic else None,
                                    "template": {"form": "dual", "basis": {"c1": "string"}}}}
            bundle = out / "model.litertlm"
            bundle.write_bytes(b"x")
            self.source_runs = []

            def run(cmd, **kwargs):
                if str(convert.VERIFY) in cmd:
                    gate = {"score": 7 if gate_passes else 1, "of": 8, "passed": gate_passes, "degenerate": False}
                    Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(gate))
                    return subprocess.CompletedProcess(cmd, 0 if gate_passes else 1)
                if len(cmd) > 1 and Path(cmd[1]).name == "source_reference.py":
                    self.source_runs.append(cmd)
                    Path(cmd[3]).write_text(json.dumps(data))
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "version 0.18.0", "")
                text = candidate if cmd[cmd.index("--prompt") + 1] == check_bundle.PROMPT else "42"
                return subprocess.CompletedProcess(cmd, returncode, text, "error loading" if returncode else "")

            with patch.object(check_bundle, "resolve_cli", return_value="test-cli"), \
                    patch.object(convert, "check_chat_turns", return_value={"passed": True, "turns": [{}, {}, {}]}), \
                    patch.object(subprocess, "run", side_effect=run), self.assertRaises(SystemExit) as stopped:
                lock = {"recipe": {"export_kwargs": {"cache_length": 4096}}}
                convert.finish_conversion(args, report, out, bundle, lock, out / "lock.json")
            return stopped.exception.code, report

    def test_shared_loop_passes(self):
        code, report = self.verdict(LOOP, LOOP)
        self.assertEqual(code, 0)
        self.assertTrue(report["check"]["pass"])

    def test_clean_source_fails(self):
        code, report = self.verdict(LOOP, "pineapple")
        self.assertEqual(code, 1)
        self.assertIn("degenerate answer", report["failure"]["what"])

    def test_measures_only_the_echo_after_a_passing_gate(self):
        code, _ = self.verdict(LOOP, LOOP, automatic=True)
        self.assertEqual(len(self.source_runs), 1)
        cmd, = self.source_runs
        self.assertEqual(cmd[cmd.index("--echo-only") + 1], "4096")
        self.assertEqual(code, 0)
        self.assertEqual(self.verdict("pineapple", LOOP, automatic=True)[0], 0)
        self.assertFalse(self.source_runs)

    def test_reuses_one_load_when_both_checks_need_the_source(self):
        code, report = self.verdict(LOOP, LOOP, automatic=True, gate_passes=False)
        cmd, = self.source_runs
        self.assertIn("--with-echo", cmd)
        self.assertTrue(report["check"]["pass"])
        self.assertEqual((code, report["status"]), (1, "converted_gate_failed"))

    def test_dropped_user_text_fails(self):
        for answer in ("Hello!", "[thought] pineapple [/thought]\nHello!"):
            code, report = self.verdict(answer, LOOP)
            self.assertEqual(code, 1)
            self.assertIn("does not carry", report["failure"]["what"])

    def test_missing_word_compares_both_replies(self):
        for bundle, source in (("Blank JSON schema. " * 12, "Empty object. " * 12),
                               ("Repeat piñata.", "Say piñata.")):
            with self.subTest(bundle=bundle):
                code, report = self.verdict(bundle, source, automatic=True)
                self.assertEqual(code, 0)
                cmd, = self.source_runs
                self.assertIn("--echo-only", cmd)
                self.assertEqual(report["check"]["echo_replies"], {"bundle": bundle.strip(), "source": source.strip()})

    def test_missing_word_cannot_hide_a_regression(self):
        for bundle, source in (("Repeat piñata.", "Repeat PINEAPPLE."), ("Repeat piñata.", LOOP),
                               ("Empty object. " * 12, "A single object."), ("Repeat piñata.", "")):
            with self.subTest(bundle=bundle, source=source):
                code, report = self.verdict(bundle, source)
                self.assertEqual(code, 1)
                self.assertFalse(report["check"]["pass"])
                self.assertEqual(report["check"]["echo_replies"]["source"], source.strip())

    def test_lost_word_is_not_called_dropped_user_text(self):
        for source, named in (("Repeat PINEAPPLE.", True), ("", False)):
            with self.subTest(source=source):
                failed = self.verdict("Repeat piñata.", source)[1]["failure"]
                self.assertEqual("which the source model repeats in float32" in failed["what"], named)
                self.assertEqual("did not reach the model" in failed["hint"], not named)
        failed = self.verdict("An error occurred", "Repeat PINEAPPLE.")[1]["failure"]
        self.assertIn("the runtime printed its error as the answer", failed["hint"])

    def test_missing_word_requires_a_passing_eight_question_gate(self):
        code, report = self.verdict("Repeat piñata.", "Say piñata.", gate_passes=False, automatic=True)
        self.assertEqual(code, 1)
        self.assertFalse(report["check"]["pass"])
        self.assertNotIn("source_echo", report["check"])
        self.assertFalse(any("--with-echo" in cmd or "--echo-only" in cmd for cmd in self.source_runs))

    def test_empty_and_load_errors(self):
        for answer, rc, stage, what in (("<think>pineapple", 0, "generate", "empty answer"),
                                        ("", 1, "engine-load", "error loading")):
            code, report = self.verdict(answer, LOOP, returncode=rc)
            self.assertEqual((code, report["failure"]["stage"]), (1, stage))
            self.assertIn(what, report["failure"]["what"])

    def test_other_evidence_cannot_excuse_loop(self):
        for overrides in (dict(prompt="Another question"), dict(dtype="bfloat16"),
                          dict(revision="other"), dict(context=512), dict(form="parts")):
            with self.subTest(overrides=overrides):
                self.assertEqual(self.verdict(LOOP, LOOP, **overrides)[0], 1)
        self.assertEqual(self.verdict(LOOP, "[thought]" + LOOP + "[/thought]pineapple")[0], 1)
        self.assertEqual(self.verdict("other words " * 20, LOOP)[0], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

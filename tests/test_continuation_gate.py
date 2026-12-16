"""The base gate checks raw inputs and takes the place of both chat checks."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_bundle
import convert
import verify_continuation as vc


class ContinuationGate(unittest.TestCase):
    def test_reply_agreement_cannot_hide_a_different_input(self):
        tok = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()), decode=bytes)
        actual = dict(bundle_prompt_ids=[1, 12], prefilled=2, bundle_text="abc")
        for ids, count, same in (([1, 12], 2, True), ([1, 13], 2, False), ([1, 12], 3, False)):
            with self.subTest(ids=ids, count=count):
                result = vc.compare(dict(actual, prefilled=count), tok, ids, "abd")
                self.assertEqual(result["common_prefix"], 2)
                self.assertEqual(result["input_match"], same)

    def test_restart_credit_requires_a_nonblank_initial_reply(self):
        tok = SimpleNamespace(encode=lambda text, **kw: list(text.encode()),
                              decode=lambda ids, **kw: bytes(ids).decode())
        expected = "\n    if n <= "
        ids = tok.encode("code:")

        def result(text, reply):
            return dict(text=text, bundle_text=reply, bundle_prompt_ids=tok.encode(text),
                        prefilled=len(tok.encode(text)))

        def restart(engine, text, budget):
            offset = len(text) - len("code:")
            return result(text, expected[offset:offset + budget])

        for raw, matched in (("\t\n   ", False), ("", False), ("\n    return", True)):
            with self.subTest(raw=raw), patch.object(vc, "generate", side_effect=restart):
                row = dict(prompt="code:", source_prompt_ids=ids, source_text=expected,
                           source_generated_ids=tok.encode(expected))
                vc.check_prompt(None, tok, row, [], [], result("code:", raw))
                self.assertGreaterEqual(row["credit"], vc.MIN_CREDIT)
                self.assertEqual(row["matched"], matched)
                self.assertEqual(row["checks"][0]["bundle_text"], raw)

    def test_exit_uses_the_continuations_and_requires_a_fresh_verdict(self):
        args = SimpleNamespace(no_gate=False, smoke=False, gate_script=None, min_correct=6)
        for writes_result in (True, False):
            with self.subTest(writes_result=writes_result), TemporaryDirectory() as temp:
                out = Path(temp)
                bundle, source = out / "model.litertlm", out / "snapshot"
                report = dict(output_dir=temp, revision="pinned", bundle_bytes=0,
                              decisions={"params": convert.SOURCE_REFERENCE_UNCONDITIONAL_PARAMS})
                bundle.touch()
                gate_json = out / "gate.json"
                gate_json.write_text('{"passed": true}')

                def run(cmd):
                    self.assertEqual(Path(cmd[1]).name, "verify_continuation.py")
                    self.assertEqual(cmd[2:-1], [str(bundle), str(source), "--revision", "pinned", "--json"])
                    if writes_result:
                        Path(cmd[-1]).write_text(json.dumps(dict(kind="continuation", passed=True, prompts=[])))
                    return subprocess.CompletedProcess(cmd, 0)

                lock = {}
                with patch.object(subprocess, "run", side_effect=run), patch.object(check_bundle, "check") as echo, \
                        patch.object(convert, "check_chat_turns", return_value=convert.skip_chat_turns("no template")):
                    with self.assertRaises(SystemExit) as stopped:
                        convert.finish_conversion(args, report, out, bundle, lock, out / "lock.json",
                                                  continuation_source=source)
                echo.assert_not_called()
                self.assertEqual(stopped.exception.code, 0 if writes_result else 1)
                self.assertEqual(report["check"]["pass"], writes_result)
                self.assertEqual(lock["check"], report["check"])
                self.assertEqual(gate_json.exists(), writes_result)
                saved = json.loads((out / "lock.json").read_text())
                if writes_result:
                    self.assertEqual(saved.pop("gate"), {"file": gate_json.name,
                                                         "sha256": hashlib.sha256(gate_json.read_bytes()).hexdigest()})
                self.assertEqual(saved, {"check": report["check"]})

    def test_large_remote_checkpoint_uses_its_measured_reference(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "model.litertlm").touch()
            reference = "olala_work/reference_base_continuations.json"
            args = SimpleNamespace(no_gate=False, smoke=False, gate_script=None, min_correct=6,
                                   reference=str(convert.REPO_ROOT / reference))
            report = dict(output_dir=temp, model="org/model", revision="pinned", bundle_bytes=0,
                          decisions=dict(params=6_773_124_144, remote_recipe={"model_type": "olala"},
                                         reference=reference))

            def run(cmd):
                self.assertEqual(Path(cmd[1]).name, "verify_continuation.py")
                self.assertEqual(cmd[-2:], ["--reference", str(convert.REPO_ROOT / reference)])
                Path(cmd[cmd.index("--json") + 1]).write_text('{"passed": true}')
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(convert, "converter_info", return_value={"repo_commit": "commit"}), \
                    patch.object(convert, "check_chat_turns", return_value=convert.skip_chat_turns("no template")), \
                    patch.object(subprocess, "run", side_effect=run) as verifier, self.assertRaises(SystemExit) as stopped:
                convert.finish_conversion(args, report, out, out / "model.litertlm", None, None,
                                          continuation_source=out / "snapshot")
            saved = json.loads((out / "model.lock.json").read_text())
            self.assertEqual(saved["gate"], {"file": "gate.json",
                                             "sha256": hashlib.sha256((out / "gate.json").read_bytes()).hexdigest()})
            verifier.assert_called_once()
            self.assertEqual(stopped.exception.code, 0)

    def test_source_size_limit_stops_before_launching_the_verifier(self):
        args = SimpleNamespace(no_gate=False, smoke=False, gate_script=None, min_correct=6)
        for params, why in ((4_000_000_001, "4,000,000,001 parameters"), (None, "parameter count unavailable")):
            with self.subTest(params=params), TemporaryDirectory() as temp:
                out = Path(temp)
                report = dict(output_dir=temp, revision="pinned", bundle_bytes=0, decisions={"params": params})
                (out / "model.litertlm").touch()
                lock = {"check": None}
                (out / "gate.json").write_text('{"passed": true}')
                with (patch.object(subprocess, "run") as run, patch.object(check_bundle, "check") as echo,
                      patch.object(convert, "available_source_memory", return_value=None)):
                    with self.assertRaises(SystemExit) as stopped:
                        convert.finish_conversion(args, report, out, out / "model.litertlm", lock, out / "lock.json",
                                                  continuation_source=out / "snapshot")
                run.assert_not_called()
                echo.assert_not_called()
                self.assertEqual(stopped.exception.code, 1)
                saved = json.loads((out / "convert_report.json").read_text())
                self.assertEqual(saved["status"], "converted_gate_failed")
                self.assertFalse(saved["gate"]["passed"])
                self.assertIsNone(saved["check"])
                self.assertIsNone(lock["check"])
                self.assertFalse((out / "gate.json").exists())
                line = saved["failure"]["line"]
                self.assertIn(f"FAIL generate: continuation source size limit: {why}", line)
                self.assertIn("available memory unreadable", line)
                self.assertIn("scripts/verify_continuation.py", line)
                self.assertIn("enough RAM", line)

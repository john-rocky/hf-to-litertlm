"""Bundle identity at the shared text/VLM exit gate."""
import hashlib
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


class BundleIdentity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.bundle = self.out / "model_int8.litertlm"
        self.bundle.write_bytes(b"export")
        self.export_size = self.bundle.stat().st_size
        self.path = self.out / "model.lock.json"
        self.source = {"repo": "org/model", "revision": "pinned"}
        self.converter = {"repo_commit": "a" * 40, "sha256": "b" * 64, "path": "scripts/convert.py"}
        self.check = {"engine": "test", "backend": "cpu", "seconds": 0, "prompt": "echo",
                      "answer_head": "echo", "arithmetic": {}, "pass": True}

    def start(self):
        # Stop the real entry point immediately after its first report, before fetching a model.
        write_report = convert.write_report

        def started(report):
            self.assertEqual(report["status"], "started")
            write_report(report)
            raise SystemExit(0)

        with patch.object(sys, "argv", ["convert.py", self.source["repo"], "--out", str(self.out)]), \
                patch.object(convert, "_REPORT", None), patch.object(convert, "write_report", started), \
                self.assertRaises(SystemExit):
            convert.main()

    def finish(self, *, gate_exit=0, lock=None, error=None):
        self.start()
        args = SimpleNamespace(no_gate=False, smoke=False, gate_script="task_gate.py", min_correct=6)
        report = dict(model=self.source["repo"], revision=self.source["revision"], output_dir=str(self.out),
                      bundle=str(self.bundle), bundle_bytes=self.export_size, status="started")
        if lock is not None:
            report["lock"] = str(self.path)
        with patch.object(convert, "resolve_litert_lm_cli", return_value="litert-lm"), \
                patch.object(convert, "check_chat_turns", return_value={"passed": True, "turns": [{}, {}, {}]}), \
                patch.object(convert.subprocess, "run", return_value=SimpleNamespace(returncode=gate_exit)), \
                patch.object(convert, "converter_info", return_value=self.converter), \
                patch.object(check_bundle, "check", return_value=self.check), self.assertRaises(SystemExit) as stopped:
            try:
                convert.finish_conversion(args, report, self.out, self.bundle, lock, self.path if lock is not None else None)
            except OSError as exc:
                self.assertEqual(str(exc), error)
                with patch.object(convert, "_REPORT", report):
                    convert.fail(str(exc), stage="generate")
        self.assertEqual(stopped.exception.code, 3 if error else int(bool(gate_exit) or not self.check["pass"]))
        return json.loads((self.out / "convert_report.json").read_text())

    def test_family_pass_hashes_final_bundle(self):
        # A post-export edit left the report with the export's original size.
        self.bundle.write_bytes(b"final bundle")
        digest = hashlib.sha256(b"final bundle").hexdigest()
        report = self.finish()
        self.assertEqual(report["status"], "converted_pass")
        self.assertEqual(report["bundle_sha256"], digest)
        self.assertEqual(report["lock"], str(self.path))
        identity = json.loads(self.path.read_text())
        self.assertTrue(identity.pop("built_at"))
        self.assertEqual(identity, {"kind": "identity-only", "source": self.source, "converter": self.converter,
                                    "bundle": {"file": self.bundle.name, "size": 12, "sha256": digest}})

    def test_gate_failure_leaves_no_identity_even_for_same_bytes(self):
        digest = hashlib.sha256(b"export").hexdigest()
        for old in (None, {"kind": "identity-only", "bundle": {"file": self.bundle.name, "sha256": digest}}):
            with self.subTest(old=old):
                if old:
                    self.path.write_text(json.dumps(old))
                report = self.finish(gate_exit=1)
                self.assertEqual(report["status"], "converted_gate_failed")
                self.assertEqual(report["bundle_sha256"], digest)
                self.assertNotIn("lock", report)
                self.assertFalse(self.path.exists())

    def test_final_check_failure_removes_only_identified_stale_locks(self):
        self.finish()
        self.check["pass"] = False
        self.assertEqual(self.finish()["status"], "converted_check_failed")
        self.assertFalse(self.path.exists())

    def test_int8_failure_preserves_int4_full_lock(self):
        int4 = self.out / "model_int4.litertlm"
        int4.write_bytes(b"passing int4")
        bundle = {"file": int4.name, "size": int4.stat().st_size, "sha256": hashlib.sha256(int4.read_bytes()).hexdigest()}
        contents = json.dumps({"lock_version": 1, "bundle": bundle, "check": {"pass": True}})
        self.path.write_text(contents)
        self.assertEqual(self.finish(gate_exit=1)["status"], "converted_gate_failed")
        self.assertEqual(self.path.read_text(), contents)

    def test_family_verdicts_preserve_occupied_lock(self):
        for contents in ('{"bundle": {"file": "model_int8.litertlm", "sha256": "old"}}',
                         "unreadable JSON", "{}", "null"):
            for gate_exit in (0, 1):
                with self.subTest(contents=contents, gate_exit=gate_exit):
                    self.path.write_text(contents)
                    with patch.object(sys, "stdout", wraps=sys.stdout) as stdout:
                        self.assertNotIn("lock", self.finish(gate_exit=gate_exit))
                    if gate_exit == 0:
                        self.assertIn("no identity written", "".join(c.args[0] for c in stdout.write.call_args_list))
                    self.assertEqual(self.path.read_text(), contents)

    def test_int4_pass_then_int8_pass(self):
        int8 = self.bundle
        self.bundle = self.out / "model_int4.litertlm"
        self.bundle.write_bytes(b"int4")
        self.finish()
        self.assertEqual(json.loads(self.path.read_text())["bundle"]["file"], self.bundle.name)
        self.bundle = int8
        report = self.finish()
        identity = json.loads(self.path.read_text())
        self.assertEqual(identity["bundle"]["file"], Path(report["bundle"]).name)
        self.assertEqual(identity["bundle"]["sha256"], report["bundle_sha256"])
        self.assertEqual(report["lock"], str(self.path))

    def test_started_report_already_retired_previous_identity(self):
        self.finish()
        other = self.out / "previous-model.lock.json"
        self.path.rename(other)
        replace = Path.replace

        def observe(tmp, target):
            if target.name == "convert_report.json":
                self.assertFalse(other.exists())
            return replace(tmp, target)

        with patch.object(Path, "replace", observe):
            self.start()
        self.assertEqual(json.loads((self.out / "convert_report.json").read_text())["status"], "started")

    def test_unreadable_identity_is_preserved(self):
        self.finish()
        original = self.path.read_bytes()
        read_text = Path.read_text

        def unreadable(path, *args, **kwargs):
            if path == self.path:
                raise OSError("cannot read old identity")
            return read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", unreadable):
            report = self.finish()
        self.assertEqual(report["status"], "converted_pass")
        self.assertNotIn("lock", report)
        self.assertEqual(self.path.read_bytes(), original)

    def test_timeout_after_identity_rename(self):
        self.finish()
        self.assertTrue(self.path.is_file())
        args = SimpleNamespace(max_minutes=1, model=self.source["repo"])
        with patch.object(subprocess, "Popen") as popen, patch.object(convert.os, "killpg"):
            popen.return_value.wait.side_effect = [subprocess.TimeoutExpired("convert", 60), -9]
            self.assertEqual(convert.run_capped(args, self.out), 3)
        self.assertFalse(self.path.exists())
        report = json.loads((self.out / "convert_report.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertNotIn("lock", report)

    def test_generic_pass_uses_existing_full_lock_writer_once(self):
        lock = {"bundle": {"sha256": hashlib.sha256(b"export").hexdigest()}, "check": None}
        expected = {**lock, "check": dict(self.check)}
        self.path.write_text(json.dumps(lock))
        with patch.object(convert, "write_lock", wraps=convert.write_lock) as write:
            report = self.finish(lock=lock)
        write.assert_called_once_with(self.path, expected)
        self.assertEqual(json.loads(self.path.read_text()), expected)
        self.assertEqual(report["bundle_sha256"], lock["bundle"]["sha256"])
        self.assertEqual(report["lock"], str(self.path))

    def test_identity_write_is_atomic(self):
        self.finish()  # The previous pass identifies these exact bytes.
        replace = Path.replace

        def interrupt(tmp, target):
            if target != self.path:
                return replace(tmp, target)
            self.assertEqual(tmp.parent, self.path.parent)
            self.assertEqual(json.loads(tmp.read_text())["kind"], "identity-only")
            self.assertFalse(self.path.exists())
            report = json.loads((self.out / "convert_report.json").read_text())
            self.assertEqual(report["status"], "converted_pass")
            raise OSError("interrupted rename")

        with patch.object(Path, "replace", interrupt):
            self.assertEqual(self.finish(error="interrupted rename")["status"], "failed")
        self.assertCountEqual(self.out.iterdir(), [self.out / "convert_report.json", self.bundle])

    def test_report_write_failure_leaves_no_identity(self):
        self.finish()
        write_report = convert.write_report

        def interrupt(report):
            if report["status"] == "converted_pass":
                self.assertFalse(self.path.exists())
                raise OSError("report write failed")
            write_report(report)

        with patch.object(convert, "write_report", side_effect=interrupt):
            self.assertEqual(self.finish(error="report write failed")["status"], "failed")
        self.assertCountEqual(self.out.iterdir(), [self.out / "convert_report.json", self.bundle])

    def test_exception_after_rename_retires_published_identity(self):
        replace = Path.replace

        def interrupt(tmp, target):
            result = replace(tmp, target)
            if target == self.path:
                raise OSError("after rename")
            return result

        with patch.object(Path, "replace", interrupt):
            self.assertEqual(self.finish(error="after rename")["status"], "failed")
        self.assertFalse(self.path.exists())

"""Offline stock text retry, including the public report, gate and replay lock."""
from contextlib import ExitStack, redirect_stderr
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert as cv
import int8_picked
import int8_sensitivity as sensitivity
import verify_lock
from check_bundle import PROMPT
from verify_quality import QUESTIONS, SUFFIX


MODEL, SHA = "offline/Tiny", "a" * 40
LAYERS = {"model.layers.0.mlp.down_proj": {"shape": [32, 64], "regex": "^down;"}}


class TriggerTest(unittest.TestCase):
    def test_conditions(self):
        args = SimpleNamespace(recipe="int8", no_finer_int8=False, min_correct=5)
        options = dict(quantization_recipe=cv.RECIPES["int8"])
        lock = dict(task="text", recipe=dict(export_kwargs=options))
        gate = dict(of=8, passed=False, degenerate=False, min_correct=6)
        source = dict(score=6, degenerate=False, lost=["one"])
        report = dict(status="converted_gate_failed", gate=gate, source_reference=source)
        self.assertTrue(cv.needs_finer_int8(args, report, lock))
        for obj, changes in [
            (vars(args), dict(no_finer_int8=True)), (vars(args), dict(recipe="int8-wo")),
            (lock, dict(task="vlm")), (options, dict(quantization_recipe="none")),
            (report, dict(status="converted_check_failed")), (report, dict(finer_int8={})),
            (gate, dict(of=7)), (gate, dict(passed=True)),
            (report, dict(source_reference=None)), (report, dict(source_reference={"skipped": "memory"})),
            (source, dict(score=5)), (source, dict(degenerate=True)), (source, dict(lost=[])),
        ]:
            with self.subTest(changes=changes), patch.dict(obj, changes):
                self.assertFalse(cv.needs_finer_int8(args, report, lock))
        source["lost"] = []
        gate.update(score=8, degenerate=True)
        self.assertTrue(cv.needs_finer_int8(args, report, lock))
        gate["degenerate"] = False
        for passed, carries, loops, expected in [(False, True, False, True), (False, True, True, False),
                                                 (False, False, False, False), (True, True, False, False)]:
            report["check"] = {"pass": passed, "source_echo": dict(carries_word=carries, degenerate=loops)}
            self.assertEqual(cv.needs_finer_int8(args, report, lock), expected)

    def test_wrong_weight_types(self):
        picked = dict(kind="FULLY_CONNECTED", scope="down;", shape=(32, 64), subgraph=0, op=1,
                      dtype="float32", stored=True)
        other = dict(picked, op=2, scope="up;", dtype="int8", scales=32, dequantized=False)
        int8_picked.validate_picked([picked, other], set(), LAYERS, {})
        for row, wrong in [(picked, "int8"), (other, "float32")]:
            with patch.dict(row, dtype=wrong), self.assertRaisesRegex(ValueError, "expected constant"):
                int8_picked.validate_picked([picked, other], set(), LAYERS, {})

    def test_calibration_excludes_gate_and_echo(self):
        rows = sensitivity.calibration_specs()
        for split in ("choose", "held"):
            self.assertEqual(sum(r["split"] == split for r in rows), 20)
        excluded = {PROMPT, *(q for _, q, _ in QUESTIONS), *(q + SUFFIX for _, q, _ in QUESTIONS)}
        self.assertEqual(len(rows), 40)
        self.assertTrue(excluded.isdisjoint(r["prompt"] for r in rows))


class ConversionTest(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.out = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.stderr = stack.enter_context(redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(cv, "_REPORT", None))
        stack.enter_context(patch.object(cv.hub_retry, "install"))
        info = SimpleNamespace(sha=SHA, last_modified=datetime.now(timezone.utc),
                               siblings=[SimpleNamespace(rfilename="model.safetensors")])
        stack.enter_context(patch("huggingface_hub.HfApi.model_info", return_value=info))
        self.exports, self.gates, self.timeouts = [], [], []
        self.timeout = self.still_fails = False
        self.validate = stack.enter_context(patch("int8_picked.validate_bundle"))
        self.echo = stack.enter_context(patch("check_bundle.check", return_value={
            "pass": True, "prompt": PROMPT, "backend": "cpu", "engine": "cli", "seconds": 1,
            "answer_head": "pineapple", "arithmetic": {}}))
        self.chat = stack.enter_context(patch.object(cv, "check_chat_turns", return_value={"passed": True}))
        for name in ("builder_compat", "install_uniform_sliding", "install_tokenizer_null_guard",
                     "install_tokenizer_json_for_added", "install_sentencepiece_metadata_token_ids",
                     "ensure_turn_end_stop", "ensure_no_spurious_start_token", "ensure_thought_channel",
                     "check_runtime_template", "pin_system_metadata"):
            stack.enter_context(patch.object(cv, name, return_value=None))
        stack.enter_context(patch.object(cv.StageTracker, "install"))
        stack.enter_context(patch.object(cv, "hub_text", return_value='{"model_type":"llama"}'))
        stack.enter_context(patch.object(cv, "get_chat_template", return_value="chat"))
        stack.enter_context(patch.object(cv, "prepare_template", return_value=({"form": "original"}, None)))
        stack.enter_context(patch.object(cv, "download_source", side_effect=self.download))
        stack.enter_context(patch.object(cv, "verify_source", return_value=[]))
        stack.enter_context(patch.object(cv, "source_reference", side_effect=self.source))
        stack.enter_context(patch.object(cv, "export_bundle", side_effect=self.export))
        stack.enter_context(patch.object(cv, "bundle_identity", side_effect=lambda p: dict(
            file=p.name, size=p.stat().st_size, sha256=cv.sha256_file(p), system_metadata={})))
        stack.enter_context(patch.object(cv, "subprocess", SimpleNamespace(
            run=self.child, TimeoutExpired=subprocess.TimeoutExpired, CalledProcessError=subprocess.CalledProcessError)))

    def download(self, report, *args):
        report["download"] = dict(verified=1, bytes_fetched=0, files_already_cached=1, seconds=0)
        return self.out, set()

    def source(self, args, report, *more, **kwargs):
        report["source_reference"] = dict(score=8, degenerate=False, right=[q[0] for q in QUESTIONS])
        return report["source_reference"]

    def export(self, *, output_dir, quantization_recipe, **kwargs):
        self.exports.append(quantization_recipe)
        data = b"stock" if quantization_recipe == cv.RECIPES["int8"] else b"rebuilt"
        (Path(output_dir) / "model.litertlm").write_bytes(data)

    def child(self, cmd, **kwargs):
        if cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout="b" * 40)
        if Path(cmd[1]).name == "int8_sensitivity.py":
            self.timeouts.append(kwargs["timeout"])
            self.assertEqual(cmd[2:4], [MODEL, SHA])
            if self.timeout:
                raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
            sensitivity.write_recipes(self.out, dict(identity=dict(model=MODEL, revision=SHA), layers=LAYERS,
                                                       budgets={"0.1": dict(float_layers=list(LAYERS))}))
            return subprocess.CompletedProcess(cmd, 0)
        self.assertEqual(cmd[1], str(cv.VERIFY))
        passed = bool(self.gates) and not self.still_fails
        self.gates.append(cmd)
        score = 8 if passed else 4
        cv.write_json(Path(cmd[cmd.index("--json") + 1]), dict(
            model=cmd[2], of=8, score=score, min_correct=6, degenerate=False, passed=passed,
            questions=[dict(label=q[0], answer="reply", ok=i < score) for i, q in enumerate(QUESTIONS)]))
        return subprocess.CompletedProcess(cmd, int(not passed))

    def convert(self, *extra, code=0):
        argv = ["convert.py", MODEL, "--out", str(self.out), *extra]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as done:
            cv.main()
        self.assertEqual(done.exception.code, code, self.stderr.getvalue())
        return int8_picked.read_json(self.out / "convert_report.json")

    def test_retrofit_once_after_retry_publishes(self):
        calls = []

        def make_form(bundle, out_dir):
            report = int8_picked.read_json(out_dir / "convert_report.json")
            calls.append((bundle, bundle.read_bytes(), report["status"]))
            return {"status": "made", "file": "gpu.litertlm"}

        with patch("gpu_form.make_gpu_form", side_effect=make_form), \
                patch.object(cv, "finish_gpu_form_report", wraps=cv.finish_gpu_form_report) as finish:
            report = self.convert("--gpu-form", "retrofit")
        finish.assert_called_once()
        self.assertEqual(finish.call_args.kwargs["exit_code"], 0)
        self.assertEqual(report["finer_int8"]["stock_result"]["status"], "converted_gate_failed")
        self.assertEqual(calls, [(Path(report["bundle"]), b"rebuilt", "converted_pass")])
        self.assertEqual(report["gpu_form"]["status"], "made")

    def test_retry_and_replay(self):
        report = self.convert()
        self.assertEqual(self.timeouts, [14400])
        stock, retry = self.exports
        self.assertEqual(stock, cv.RECIPES["int8"])
        self.assertEqual(Path(retry).name, cv.FINER_RECIPE)
        self.assertEqual(Path(retry).parent.parent, self.out)
        self.validate.assert_called_once_with(self.out / "model.litertlm", self.out, LAYERS)
        self.assertEqual(self.echo.call_count, 2)
        self.chat.assert_called_once()
        finer = report["finer_int8"]
        self.assertTrue(finer["tried"])
        self.assertEqual(finer["picked"], list(LAYERS))
        self.assertEqual(finer["extra_bytes"], 2)
        self.assertGreaterEqual(finer["seconds"], 0)
        self.assertEqual((self.out / finer["stock_bundle"]).read_bytes(), b"stock")
        self.assertEqual(finer["stock_result"]["gate"]["score"], 4)
        self.assertEqual(report["status"], "converted_pass")
        self.assertNotIn("failure", report)
        self.assertNotIn("source_reference", report)
        self.assertTrue(report["chat_turns"]["passed"])
        self.assertEqual(report["recipe"], "int8")
        bundle, lock_file = Path(report["bundle"]), Path(report["lock"])
        self.assertEqual(list(self.out.glob("*.litertlm")), [bundle])
        self.assertEqual(list(self.out.glob("*.lock.json")), [lock_file])
        gate = int8_picked.read_json(self.out / "gate.json")
        lock = int8_picked.read_json(lock_file)
        self.assertEqual(bundle.name, "Tiny_int8.litertlm")
        self.assertEqual(lock["bundle"]["file"], bundle.name)
        self.assertEqual(gate["model"], str(bundle))
        for k in ("passed", "score", "of", "min_correct", "degenerate"):
            self.assertEqual(report["gate"][k], gate[k])
        self.assertTrue(gate["passed"])
        self.assertEqual(lock["gate"]["sha256"], cv.sha256_file(self.out / "gate.json"))
        self.assertEqual(lock["bundle"]["sha256"], report["bundle_sha256"])
        self.assertEqual(cv.sha256_file(bundle), report["bundle_sha256"])
        self.assertEqual(lock["bundle"]["size"], report["bundle_bytes"])
        self.assertEqual(lock["converter"]["sha256"], cv.sha256_file(cv.__file__))
        self.assertEqual(lock["recipe"]["picked"], list(LAYERS))
        replay = verify_lock.conversion_args(lock["command"])
        self.assertEqual(replay[-2:], ["--finer-int8-lock", lock_file.name])
        recipe = self.out / cv.FINER_RECIPE
        self.assertEqual(lock["recipe"]["quantization_recipe_sha256"], cv.sha256_file(recipe))
        self.assertEqual(lock["recipe"]["export_kwargs"]["quantization_recipe"], recipe.name)
        self.out = self.out / "fresh"
        self.assertEqual(self.convert(*replay[1:-1], str(lock_file), "--no-gate")["status"], "built")
        self.assertEqual(int8_picked.read_json(self.out / lock_file.name)["recipe"], lock["recipe"])
        self.assertEqual(self.timeouts, [14400])

    def test_tampered_recipe(self):
        path = Path(self.convert()["lock"])
        lock = int8_picked.read_json(path)
        lock["recipe"]["quantization_recipe_sha256"] = "0" * 64
        cv.write_json(path, lock)
        self.out = self.out / "fresh"
        report = self.convert("--task", "text", "--recipe", "int8", "--finer-int8-lock", str(path),
                              "--no-gate", code=3)
        self.assertIn("SHA-256 differs", report["failure"]["line"])
        self.assertEqual(len(self.exports), 2)

    def test_stock_int4_hashes_original_path_after_export(self):
        recipe = self.out / cv.INT4_RECIPE.name
        recipe.write_bytes(cv.INT4_RECIPE.read_bytes())
        before = cv.sha256_file(recipe)

        def export(**kwargs):
            self.assertEqual(kwargs["quantization_recipe"], str(recipe))
            recipe.write_bytes(recipe.read_bytes() + b"\n")
            self.export(**kwargs)

        with (patch.dict(cv.RECIPES, int4=str(recipe)), patch.object(cv, "install_int4_scale_floor"),
              patch.object(cv, "export_bundle", export)):
            report = self.convert("--recipe", "int4", "--no-gate")
        digest = int8_picked.read_json(Path(report["lock"]))["recipe"]["quantization_recipe_sha256"]
        self.assertNotEqual(digest, before)
        self.assertEqual(digest, cv.sha256_file(recipe))

    def test_public_recipe_replacement_during_retry_and_replay(self):
        inputs = []

        def export(**kwargs):
            if kwargs["quantization_recipe"] != cv.RECIPES["int8"]:
                private = Path(kwargs["quantization_recipe"])
                public = self.out / cv.FINER_RECIPE
                expected = public.read_bytes()
                public.write_bytes(expected + b"  ")
                self.assertEqual(private.read_bytes(), expected)
                self.assertEqual(private.parent.parent, self.out)
                if not inputs:
                    self.assertEqual(private.parent, Path(kwargs["output_dir"]))
                self.assertEqual(private.parent.stat().st_mode & 0o077, 0)
                self.assertEqual(private.stat().st_mode & 0o222, 0)
                inputs.append((private, cv.sha256_file(private)))
            self.export(**kwargs)

        with patch.object(cv, "export_bundle", export):
            lock = Path(self.convert()["lock"])
            self.out = self.out / "replay"
            replay = self.convert("--task", "text", "--recipe", "int8", "--finer-int8-lock", str(lock),
                                  "--no-gate")
        for path, (private, digest) in zip((lock, Path(replay["lock"])), inputs, strict=True):
            self.assertFalse(private.exists())
            self.assertEqual(int8_picked.read_json(path)["recipe"]["quantization_recipe_sha256"], digest)
            self.assertNotEqual(cv.sha256_file(path.parent / cv.FINER_RECIPE), digest)
        self.assertEqual(len(self.timeouts), 1)

    def test_private_recipe_never_reused(self):
        path = self.out / cv.FINER_RECIPE
        path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            cv.write_private_finer_recipe(path, LAYERS)
        self.assertEqual(path.read_bytes(), b"existing")

    def fake_memory(self, host_gib, maximum="max", current=0):
        proc = self.out / "proc"
        mount = self.out / "cgroup"
        group = mount / "job"
        (proc / "self").mkdir(parents=True)
        group.mkdir(parents=True)
        (proc / "meminfo").write_text(f"MemAvailable: {host_gib * 1024**2} kB\n")
        (proc / "self/cgroup").write_text("0::/job\n")
        (proc / "self/mountinfo").write_text(f"1 0 0:1 / {mount} rw - cgroup2 cgroup rw\n")
        (group / "memory.max").write_text(str(maximum))
        (group / "memory.current").write_text(str(current))
        return proc

    def test_estimates_scale_and_allow_equality(self):
        peak = 22_159_314_944
        proc = self.fake_memory(64, peak + 100, 100)
        with patch.dict(os.environ):
            os.environ.pop("FINER_INT8_MAX_GIB", None)
            self.assertIsNone(cv.finer_measurement_skip_reason(1_480_000_000, 2416 / 60, proc=proc))
            self.assertIsNone(cv.finer_measurement_skip_reason(740_000_000, 1208 / 60, proc=proc))
            (self.out / "cgroup/job/memory.current").write_text("101")
            self.assertIn("memory", cv.finer_measurement_skip_reason(1_480_000_000, 60, proc=proc))
            self.assertIn("time", cv.finer_measurement_skip_reason(740_000_000, 20, proc=proc))

    def test_retry_uses_every_readable_memory_limit(self):
        proc = self.fake_memory(16, 32 * cv.GIB, 20 * cv.GIB)
        mount = self.out / "cgroup"
        (mount / "memory.max").write_text(str(20 * cv.GIB))
        (mount / "memory.current").write_text(str(6 * cv.GIB))

        def reason():
            return cv.finer_measurement_skip_reason(1_480_000_000, 60, proc=proc)

        with patch.dict(os.environ):
            os.environ.pop("FINER_INT8_MAX_GIB", None)
            mountinfo = proc / "self/mountinfo"
            mounts = mountinfo.read_text()
            mountinfo.unlink()
            self.assertIn("16.000 GiB", reason() or "")
            (proc / "meminfo").unlink()
            self.assertEqual(reason(), "memory limit unknown")
            os.environ["FINER_INT8_MAX_GIB"] = "18"
            self.assertIn("18.000 GiB", reason())
            mountinfo.write_text(mounts)
            (mount / "job/memory.current").unlink()
            self.assertIn("14.000 GiB", reason())
            (mount / "job/memory.current").write_text(str(20 * cv.GIB))
            (mount / "memory.current").unlink()
            self.assertIn("12.000 GiB", reason())

    def test_over_budget_retry_skips_directory_lock(self):
        from huggingface_hub import HfApi
        HfApi.model_info.return_value.safetensors = SimpleNamespace(total=1_480_000_000)
        (self.out / ".finer-int8.lock").mkdir()
        with (patch.dict(os.environ, FINER_INT8_MAX_GIB="0"),
              patch.object(cv, "lock_finer_output", wraps=cv.lock_finer_output) as lock):
            report = self.convert(code=1)
        lock.assert_not_called()
        self.assertEqual(report["status"], "converted_gate_failed")
        self.assertIs(report["finer_int8"]["tried"], False)
        self.assertIn("estimated peak RSS", report["finer_int8"]["skipped"])
        self.assertEqual(self.timeouts, [])

    def test_admitted_measurement_keeps_actual_timeout(self):
        from huggingface_hub import HfApi
        HfApi.model_info.return_value.safetensors = SimpleNamespace(total=740_000_000)
        proc = self.fake_memory(12)
        read_memory = cv.available_source_memory
        self.timeout = True
        with (patch.dict(os.environ, FINER_INT8_MAX_GIB="11"),
              patch.object(cv, "available_source_memory", side_effect=lambda _, **kw: read_memory(proc, **kw))):
            finer = self.failed_retry("--finer-int8-minutes", "21", code=1)
        self.assertEqual(self.timeouts, [1260])
        self.assertIn("timed out", finer["failure"]["line"])

    def test_estimate_skips_preserve_stock_failure(self):
        from huggingface_hub import HfApi
        HfApi.model_info.return_value.safetensors = SimpleNamespace(total=1_480_000_000)
        root = self.out
        read_memory = cv.available_source_memory
        for case, host, cap, minutes, reason in (
            ("host", 20, "64", 60, "available memory"),
            ("cgroup", 64, None, 60, "available memory"),
            ("cap", 64, "20.5", 60, "FINER_INT8_MAX_GIB"),
            ("time", 64, None, 40, "--finer-int8-minutes"),
        ):
            with self.subTest(case=case), patch.dict(os.environ), patch("builtins.print", wraps=print) as log:
                self.out = root / case
                self.gates.clear()
                self.exports.clear()
                proc = self.fake_memory(host, 32 * cv.GIB, 12 * cv.GIB if case == "cgroup" else 0)
                (self.out / "cgroup/job/memory.stat").write_text(f"inactive_file {10 * cv.GIB}\n")
                os.environ.pop("FINER_INT8_MAX_GIB", None)
                if cap:
                    os.environ["FINER_INT8_MAX_GIB"] = cap
                with patch.object(cv, "available_source_memory", side_effect=lambda _, **kw: read_memory(proc, **kw)):
                    report = self.convert("--finer-int8-minutes", str(minutes), code=1)
                self.assertEqual(report["status"], "converted_gate_failed")
                self.assertIn(report["failure"]["line"], self.stderr.getvalue())
                finer = report["finer_int8"]
                self.assertEqual(set(finer), {"tried", "skipped"})
                self.assertIs(finer["tried"], False)
                self.assertIn(reason, finer["skipped"])
                self.assertEqual(self.timeouts, [])
                self.assertEqual(self.exports, [cv.RECIPES["int8"]])
                self.assertEqual(Path(report["bundle"]).read_bytes(), b"stock")
                self.assertNotIn("picked", int8_picked.read_json(Path(report["lock"]))["recipe"])
                line, = [c.args[0] for c in log.call_args_list if c.args and "estimated peak RSS" in str(c.args[0])]
                self.assertIn("20.637 GiB", line)
                self.assertIn("2416.0 s", line)
                self.assertIn(f"limit {minutes} min", line)
                self.assertIn("limit " + {"cap": "20.500", "time": "32.000"}.get(case, "20.000") + " GiB", line)

    def test_disabled(self):
        self.assertNotIn("finer_int8", self.convert("--no-finer-int8", code=1))
        self.assertEqual(self.timeouts, [])

    def public_files(self):
        return {name: (self.out / name).read_bytes() for name in
                ("Tiny_int8.litertlm", "gate.json", "Tiny.lock.json", "convert_report.json")}

    def test_passing_stock_matches_disabled(self):
        # Freeze only the converter's timestamps and durations.
        with patch.object(cv, "time", SimpleNamespace(time=lambda: 1000, strftime=lambda fmt: "fixed")):
            self.gates.append(None)  # The fixture passes subsequent gates.
            self.convert("--no-finer-int8")
            before = self.public_files()
            self.convert()
            self.assertEqual(self.public_files(), before)
        self.assertEqual(self.timeouts, [])
        self.assertEqual(self.exports, [cv.RECIPES["int8"]] * 2)

    def failed_retry(self, *flags, code):
        before = {}
        def measure(*args):
            before.update(self.public_files())
            return original(*args)
        original = cv.measure_finer_int8
        with patch.object(cv, "measure_finer_int8", measure):
            report = self.convert(*flags, code=code)
        after = self.public_files()
        stock = json.loads(before.pop("convert_report.json"))
        after.pop("convert_report.json")
        self.assertEqual(before, after)
        self.assertFalse(list(self.out.glob("*.stock")))
        retry = report.pop("finer_int8")
        self.assertEqual(report, stock)
        self.assertTrue(retry["tried"])
        self.assertIn(retry["failure"]["line"], self.stderr.getvalue())
        return retry

    def test_timeout(self):
        self.timeout = True
        retry = self.failed_retry("--finer-int8-minutes", "0.5", code=1)
        self.assertEqual(self.timeouts, [30])
        self.assertIn("timed out", retry["failure"]["line"])
        self.assertEqual(len(self.exports), 1)
        self.assertEqual(set(retry), {"tried", "picked", "failure"})
        self.assertEqual(retry["picked"], [])

    def test_rejected_graph(self):
        self.validate.side_effect = ValueError("wrong float FC")
        retry = self.failed_retry(code=3)
        self.assertIn("wrong float FC", retry["failure"]["line"])
        self.assertEqual(len(self.gates), 1)
        self.assertEqual(retry["picked"], list(LAYERS))

    def test_failed_retry(self):
        self.still_fails = True
        retry = self.failed_retry(code=1)
        self.assertEqual(len(self.gates), 2)
        self.assertEqual(len(self.timeouts), 1)
        self.assertEqual(set(retry), {"tried", "picked", "gate", "failure"})
        self.assertEqual(retry["picked"], list(LAYERS))
        self.assertFalse(retry["gate"]["passed"])
        self.assertIn("finer int8 rebuild", retry["failure"]["line"])


if __name__ == "__main__":
    unittest.main()

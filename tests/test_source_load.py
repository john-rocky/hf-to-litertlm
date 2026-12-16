"""Exercise the float32 source decisions without loading any models."""
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_bundle
import convert
from verify_quality import QUESTIONS, SUFFIX

GIB = 1 << 30
FABLE = AGENT_CPM = 4_022_468_096
GENSTRUCT = 7_241_740_288
MELLUM = 4_019_248_128
YI = 6_061_035_520
REAL_RUN = subprocess.run
NO_COMPARISON = "; no comparison with the source model: "


class SourceMemory(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.proc = Path(temp, "proc")
        self.mount = Path(temp, "cgroup")
        self.leaf = self.mount / "job" / "worker"
        self.leaf.mkdir(parents=True)
        (self.proc / "self").mkdir(parents=True)
        self.write_meminfo(40 * GIB)
        self.write_cgroup("0::/job/worker")
        (self.proc / "self/mountinfo").write_text(
            f"30 29 0:26 / {self.mount} rw - cgroup2 cgroup rw\n")
        (self.leaf / "memory.max").write_text("max\n")

    def write_cgroup(self, rows):
        (self.proc / "self/cgroup").write_text(rows + "\n")

    def write_meminfo(self, available):
        (self.proc / "meminfo").write_text(
            f"MemTotal: {60 * GIB // 1024} kB\nMemAvailable: {available // 1024} kB\n")

    def limit(self, path, maximum, current, inactive):
        (path / "memory.max").write_text(f"{maximum}\n")
        (path / "memory.current").write_text(f"{current}\n")
        (path / "memory.stat").write_text(f"file 4321\ninactive_file {inactive}\n")

    def reason(self, params):
        return convert.source_load_skip_reason(params, proc=self.proc)

    def test_small_count_is_allowed_even_without_proc(self):
        (self.proc / "meminfo").unlink()
        self.assertIsNone(self.reason(4_000_000_000))
        self.assertIsNone(self.reason(1))

    def test_real_parameter_counts_and_headroom(self):
        self.write_meminfo(40 * GIB)
        for model, params in (("fable-traces", FABLE), ("AgentCPM-Explore", AGENT_CPM),
                              ("Genstruct-7B", GENSTRUCT), ("Mellum-4b-base", MELLUM), ("Yi-6B", YI)):
            with self.subTest(model=model):
                self.assertIsNone(self.reason(params))
                self.write_meminfo(20 * GIB)
                self.assertEqual(self.reason(params),
                                 f"{params:,} parameters need {(4 * params + 6 * GIB) / GIB:.2f} GiB, "
                                 "20.00 GiB available")
                self.write_meminfo(40 * GIB)

    def test_headroom_and_ceiling_boundaries(self):
        self.write_meminfo(50 * GIB)
        needed = 4 * YI + 6 * GIB
        self.limit(self.leaf, needed, 0, 0)
        self.assertIsNone(self.reason(YI))
        self.limit(self.leaf, needed - 1, 0, 0)
        self.assertIn(f"{YI:,} parameters need", self.reason(YI))
        (self.leaf / "memory.max").write_text("max")
        self.assertIsNone(self.reason(8_500_000_000))
        reason = self.reason(8_500_000_001)
        for part in ("8,500,000,001 parameters", "8,500,000,000", "37.66 GiB", "50.00 GiB available"):
            self.assertIn(part, reason)

    def test_minimum_of_host_and_cgroup_ancestors(self):
        self.limit(self.mount, 42 * GIB, 12 * GIB, 2 * GIB)
        self.limit(self.leaf.parent, 30 * GIB, 16 * GIB, 10 * GIB)
        self.assertEqual(convert.available_source_memory(self.proc), 24 * GIB)
        self.limit(self.leaf, 20 * GIB, 3 * GIB, 0)
        self.assertEqual(convert.available_source_memory(self.proc), 17 * GIB)
        self.limit(self.leaf, 20 * GIB, 24 * GIB, GIB)
        self.assertEqual(convert.available_source_memory(self.proc), 0)
        (self.leaf / "memory.max").write_text("max\n")
        self.write_meminfo(23 * GIB)
        self.assertEqual(convert.available_source_memory(self.proc), 23 * GIB)

    def test_nonroot_mount_and_no_v2_limit(self):
        self.write_cgroup("0::/jobs/run/job/worker")
        (self.proc / "self/mountinfo").write_text(
            f"30 29 0:26 /jobs/run {self.mount} rw - cgroup2 cgroup rw\n")
        self.limit(self.mount, 25 * GIB, 0, 0)
        self.assertEqual(convert.available_source_memory(self.proc), 25 * GIB)
        self.write_cgroup("5:memory:/jobs/run/job/worker")
        self.assertEqual(convert.available_source_memory(self.proc), 40 * GIB)

    def test_unknown_or_zero_parameter_count(self):
        for params in (None, 0):
            with self.subTest(params=params):
                reason = self.reason(params)
                self.assertIn("parameter count unavailable", reason)
                self.assertIn("need unknown", reason)
                self.assertIn("40.00 GiB available", reason)

    def test_missing_or_unreadable_memory_files(self):
        self.limit(self.leaf, 30 * GIB, GIB, 0)
        for file in (self.proc / "meminfo", self.proc / "self/cgroup", self.proc / "self/mountinfo",
                     self.leaf / "memory.current", self.leaf / "memory.stat"):
            with self.subTest(file=file.name):
                original = file.read_text()
                file.unlink()
                reason = self.reason(FABLE)
                self.assertIn(f"{FABLE:,} parameters need 20.98 GiB", reason)
                self.assertIn("available memory unreadable", reason)
                file.write_text(original)
        (self.proc / "meminfo").write_text("MemAvailable: bogus kB\n")
        self.assertIn("available memory unreadable", self.reason(FABLE))


class SourceComparison(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.bundle = self.out / "model.litertlm"
        self.bundle.write_text("test")
        self.args = SimpleNamespace(model="org/model", no_gate=False, smoke=False, gate_script=None,
                                    reference=None, min_correct=6, keep_merged=True)
        self.report = {"output_dir": str(self.out), "model": self.args.model, "revision": "pinned",
                       "bundle_bytes": 4, "decisions": {"params": FABLE, "template": {"form": "dual"}}}
        self.gate = {"score": 1, "of": 8, "passed": False, "degenerate": False,
                     "questions": [{"label": label, "ok": label == "17+25=42"} for label, _, _ in QUESTIONS]}
        self.answers = {"17+25=42": "42"}
        self.calls = []
        self.source_error = None
        self.echo = False
        self.available = 40 * GIB
        self.memory = self.enterContext(
            patch.object(convert, "available_source_memory", side_effect=lambda proc: self.available, create=True))
        self.enterContext(patch.object(convert, "resolve_litert_lm_cli", return_value=None))
        self.enterContext(patch.object(convert, "converter_info", return_value={"repo_commit": "commit"}))

    def run_command(self, cmd, **kwargs):
        name = Path(cmd[1]).name
        self.calls.append(cmd)
        if name == Path(convert.VERIFY).name:
            self.memory.assert_not_called()
            Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(self.gate))
            return subprocess.CompletedProcess(cmd, 0 if self.gate["passed"] else 1)
        if name == "verify_continuation.py":
            Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps({"passed": True}))
            return subprocess.CompletedProcess(cmd, 0)
        self.assertEqual(name, "source_reference.py")
        self.assertNotIn("--trust-remote-code", cmd)
        if self.source_error:
            return subprocess.CompletedProcess(cmd, 1, "", self.source_error + "\n")
        prompts = [{"messages": [{"role": "user", "content": q + SUFFIX}],
                    "decoded_text": self.answers.get(label, "I do not know.")}
                   for label, q, _ in QUESTIONS]
        prompts.append({"messages": [{"role": "user", "content": check_bundle.PROMPT}],
                        "decoded_text": "PINEAPPLE is a fruit. " * 10, "max_tokens": 4096})
        Path(cmd[3]).write_text(json.dumps(dict(model=self.args.model, revision=self.report["revision"],
                                               source=convert.SOURCE_RUN, dtype="float32", prompts=prompts,
                                               content_form="string")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def check_bundle(self, bundle, *, source_echo, gate_passed):
        if self.echo:
            passed = source_echo(check_bundle.PROMPT) is not None
        else:
            passed = True
        return dict(engine="mock", backend="cpu", seconds=0, prompt="prompt", answer_head="answer",
                    arithmetic=None, failure=check_bundle.failure("generate", "degenerate answer"), **{"pass": passed})

    def finish(self, **kwargs):
        self.calls.clear()
        self.memory.reset_mock()
        self.stderr = io.StringIO()
        lock = {"recipe": {"export_kwargs": {"cache_length": 4096}}} if self.echo else {}
        with patch.object(subprocess, "run", side_effect=self.run_command), \
                patch.object(check_bundle, "check", side_effect=self.check_bundle), \
                redirect_stderr(self.stderr), self.assertRaises(SystemExit) as stopped:
            convert.finish_conversion(self.args, self.report, self.out, self.bundle, lock,
                                      self.out / "model.lock.json", **kwargs)
        return stopped.exception.code, json.loads((self.out / "convert_report.json").read_text())

    def assert_skip(self, saved, expected):
        reason, = saved["source_reference"].values()
        self.assertEqual(saved["source_reference"], {"skipped": reason})
        self.assertIn(expected, reason)
        # A refused continuation check states the reason itself, once.
        said = reason if reason.startswith("continuation source size limit") else NO_COMPARISON + reason
        self.assertIn(said + " -> next:", self.stderr.getvalue())
        self.assertEqual(saved["failure"]["line"].count(reason), 1)
        self.assertIn(said, saved["failure"]["line"])

    def test_chat_skip_reasons_are_in_report_and_stderr(self):
        model = self.out / "local"
        model.mkdir()
        (model / "config.json").write_text("{}")
        original = self.report
        cases = (
            ({}, {"model": str(model)}, {}, 40 * GIB, "local model"),
            ({}, {}, {"merged_dir": self.out / "merged"}, 40 * GIB, "merged or edited source"),
            ({}, {}, {"normalized_dir": self.out / "edited"}, 40 * GIB, "merged or edited source"),
            ({"template": {"form": "none"}}, {}, {}, 40 * GIB, "no chat template"),
            ({}, {"revision": None}, {}, 40 * GIB, "no pinned revision"),
            ({"params": None}, {}, {}, 40 * GIB, "parameter count unavailable"),
            ({"params": 8_500_000_001}, {}, {}, 40 * GIB, "exceeds"),
            ({"params": AGENT_CPM}, {}, {}, None, "available memory unreadable"),
            ({"params": FABLE}, {}, {}, 20 * GIB, "20.00 GiB available"),
            ({"params": 150_000_000, "remote_recipe": {"model_type": "quark"}}, {}, {"recipe": {}},
             40 * GIB, "transformers does not register"),
        )
        for decisions, fields, kwargs, available, expected in cases:
            with self.subTest(reason=expected):
                self.report = dict(original, decisions=dict(original["decisions"], **decisions))
                self.report.update(fields)
                self.args.model = self.report["model"]
                self.available = available
                code, saved = self.finish(**kwargs)
                self.assertEqual(code, 1)
                self.assertEqual(len(self.calls), 1)
                self.assert_skip(saved, expected)

    def test_family_runs_reference_after_the_gate(self):
        code, saved = self.finish(recipe={"script": "recipe.py"})
        self.assertEqual(code, 1)
        self.assertEqual(len(self.calls), 2)
        self.memory.assert_called_once()
        self.assertEqual(saved["source_reference"]["score"], 1)
        self.assertIn("the source model in float32: 1/8", self.stderr.getvalue())

    def test_native_family_entry_point_preserves_template_for_source_comparison(self):
        snapshot = self.out / "snapshot"
        snapshot.mkdir()
        config = {"model_type": "falcon_h1"}
        (snapshot / "config.json").write_text(json.dumps(config))
        (snapshot / "chat_template.jinja").write_text("{{ messages[0].content }}")
        metadata = SimpleNamespace(sha="pinned", last_modified=datetime(2026, 12, 17, tzinfo=timezone.utc),
                                   safetensors=SimpleNamespace(total=150_000_000),
                                   siblings=[SimpleNamespace(rfilename="model.safetensors")])
        argv = ["convert.py", self.args.model, "--out", str(self.out)]
        with (patch.object(sys, "argv", argv), patch.dict(convert.os.environ),
              patch("huggingface_hub.HfApi.model_info", return_value=metadata),
              patch.multiple(convert, _REPORT=None, hub_text=Mock(return_value=json.dumps(config)),
                             checked_recipe_checkout=Mock(return_value=snapshot),
                             download_source=Mock(return_value=(snapshot, set())),
                             convert_via_recipe=Mock(return_value=self.bundle), ensure_turn_end_stop=Mock(),
                             ensure_no_spurious_start_token=Mock(), ensure_thought_channel=Mock()),
              patch.object(subprocess, "run", side_effect=self.run_command),
              patch.object(check_bundle, "check", side_effect=self.check_bundle),
              redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped):
            convert.main()
        self.assertEqual(stopped.exception.code, 1)
        saved = json.loads((self.out / "convert_report.json").read_text())
        self.assertEqual(saved["source_reference"]["score"], 1)
        self.assertEqual(len(self.calls), 2)
        self.memory.assert_not_called()

    def test_family_preserves_an_error_returned_by_the_source_script(self):
        self.report["decisions"]["params"] = 150_000_000
        self.source_error = "config.json declares auto_map: the architecture is repo code, not run here"
        code, saved = self.finish(recipe={"script": "recipe.py"})
        self.assertEqual(code, 1)
        self.assertEqual(saved["source_reference"], {"error": self.source_error, "exit": 1})
        self.assertIn(self.source_error, self.stderr.getvalue())

    def test_screen_and_post_gate_comparison_read_memory_again(self):
        self.available = 20 * GIB
        with patch.object(subprocess, "run") as run:
            self.assertIsNone(convert.source_screen(self.args, self.report, self.out, 512, plain=True))
        run.assert_not_called()
        self.assertIn("20.00 GiB available", self.report["source_check"]["skipped"])
        self.available = 40 * GIB
        code, saved = self.finish()
        self.assertEqual(code, 1)
        self.assertEqual(saved["source_reference"]["score"], 1)
        self.memory.assert_called_once()

    def test_pre_export_screen_can_start_with_more_than_four_billion_parameters(self):
        def run_screen(cmd, **kwargs):
            self.assertIn("--stop-on-degenerate", cmd)
            Path(cmd[3]).write_text(json.dumps(dict(model=self.args.model, revision=self.report["revision"],
                                                   source=convert.SCREEN_SOURCE, max_tokens=512,
                                                   screen_rows=[], stop_ids=[], applies=False,
                                                   turn_end=None, thinking_template=False)))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch.object(subprocess, "run", side_effect=run_screen) as run:
            screened = convert.source_screen(self.args, self.report, self.out, 512, plain=True)
        run.assert_called_once()
        self.memory.assert_called_once()
        self.assertEqual(screened["asked"], 0)

    def test_continuation_launch_depends_on_available_memory(self):
        for params in (GENSTRUCT, MELLUM, YI):
            with self.subTest(params=params):
                self.report["decisions"]["params"] = params
                self.available = 20 * GIB
                code, saved = self.finish(continuation_source=self.out / "snapshot")
                self.assertEqual((code, self.calls), (1, []))
                self.assertTrue(self.stderr.getvalue().startswith("FAIL generate: continuation source size limit:"))
                self.assert_skip(saved, f"{params:,} parameters")
                self.report.pop("failure")
                self.report.pop("source_reference")
                self.available = 40 * GIB
                code, saved = self.finish(continuation_source=self.out / "snapshot")
                self.memory.assert_called_once()
                self.assertEqual(code, 0)
                self.assertTrue(saved["gate"]["passed"])
                self.assertEqual(len(self.calls), 1)

    def test_echo_can_share_large_source_load_without_passing_a_failed_gate(self):
        self.echo = True
        code, saved = self.finish()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.calls), 2)
        self.assertIn("--with-echo", self.calls[1])
        self.assertEqual(saved["source_reference"]["score"], 1)

    def test_echo_only_on_a_larger_model_keeps_the_earlier_failure(self):
        self.echo = True
        self.gate.update(score=8, passed=True)
        code, saved = self.finish()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.calls), 2)
        self.assertIn("--echo-only", self.calls[1])
        self.assertEqual(saved["status"], "converted_check_failed")

    def test_echo_only_explains_why_it_could_not_load(self):
        self.echo = True
        self.gate.update(score=8, passed=True)
        self.available = 20 * GIB
        code, saved = self.finish()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.calls), 1)
        self.assert_skip(saved, "20.00 GiB available")

    def test_low_nonlooping_source_with_no_lost_correct_answers(self):
        code, saved = self.finish()
        self.assertEqual(code, 1)
        hint = saved["failure"]["hint"]
        self.assertIn("below the bar in float32", hint)
        self.assertIn("keeps every answer it gets right", hint)
        self.assertIn("not a conversion fault", hint)

    def test_low_source_note_keeps_the_lost_answers_hint(self):
        answer = next(row for row in self.gate["questions"] if row["label"] == "17+25=42")
        answer["ok"] = False
        self.gate["score"] = 0
        code, saved = self.finish()
        self.assertEqual(code, 1)
        hint = saved["failure"]["hint"]
        self.assertIn("the conversion lost answers", hint)
        self.assertIn("the source model itself is below the bar", hint.lower())

    def test_task_gate_failure_claims_no_missing_comparison(self):
        for name in ("gate_script", "reference"):
            with self.subTest(name=name):
                setattr(self.args, name, "given")
                report = {"gate": {"score": 3}, "source_reference": {"skipped": "no chat template"}}
                self.assertFalse(convert.comparison_missing(self.args, report, "8-question check 3/8"))
                setattr(self.args, name, None)
        self.assertTrue(convert.comparison_missing(self.args, report, "8-question check 3/8"))
        report["gate"] = {}  # the verifier ended without a result
        self.assertFalse(convert.comparison_missing(self.args, report, "8-question check 3/8"))

    def test_image_text_template_is_not_called_absent(self):
        report = {"revision": "pinned", "decisions": {"params": None, "template": {"cases": 3}}}
        self.assertEqual(convert.source_run_skip_reason(self.args, report, True), "the source run covers text models")
        report["decisions"]["template"] = {"form": "none"}
        self.assertEqual(convert.source_run_skip_reason(self.args, report, True), "no chat template")

    def test_child_output_with_a_broken_byte_is_read(self):
        import sys
        from pathlib import Path
        script = self.out / "scripts" / "source_reference.py"
        script.parent.mkdir()
        script.write_text("import sys; sys.stderr.buffer.write(b'bad \\xff byte\\n'); sys.exit(1)")
        report = {"revision": "pinned", "decisions": {"template": {"form": "dual"}}, "output_dir": str(self.out)}
        with patch.object(convert, "REPO_ROOT", Path(self.out)), patch.object(subprocess, "run", REAL_RUN):
            _, proc = convert.run_reference(self.args, report, self.out, "source_reference", [], "the questions")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("byte", proc.stderr)

    def test_looping_hint_keeps_priority(self):
        self.answers["0.9>0.11"] = "the the the the the the the the the the the the"
        code, saved = self.finish()
        self.assertEqual(code, 1)
        self.assertIn("the source model itself loops or gives no answer", saved["failure"]["hint"])

    def test_new_bundle_loops_keep_the_regression_hint(self):
        self.gate["degenerate"] = True
        for question in self.gate["questions"]:
            question["degenerate"] = question["ok"]
        code, saved = self.finish()
        self.assertEqual(code, 1)
        self.assertIn("next-token logits", saved["failure"]["hint"])

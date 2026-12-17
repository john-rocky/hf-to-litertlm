"""Offline GPU-form checks with a tiny FlatBuffer and mocked generation."""
import contextlib
import datetime
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_bundle
import convert
import gpu_form
import litert_lm_cli_verifier
from verify_quality import QUESTIONS, SUFFIX
from tools.gpu_graph import gpu_graph_retrofit as retrofit
from tools.gpu_graph.test_litertlm_section_swap import T, write_old


def attention_graph():
    import numpy as np

    fb, op, types = retrofit.fb, retrofit.OP, retrofit.TT
    model = fb.ModelT(version=3, buffers=[fb.BufferT()], subgraphs=[], operatorCodes=[], signatureDefs=[])
    for key, tokens in (("prefill_2", 2), ("decode", 1)):
        graph = fb.SubGraphT(name=key, tensors=[], operators=[])
        attention_shape = [1, 1, tokens, 8]
        k = retrofit.add_tensor(model, graph, "kv_cache_k_0", types.FLOAT32, [1, 1, 8, 4])
        v = retrofit.add_tensor(model, graph, "kv_cache_v_0", types.FLOAT32, [1, 1, 4, 8])
        ks = retrofit.add_tensor(model, graph, "k_slice", types.FLOAT32, [1, 1, tokens, 4])
        vs = retrofit.add_tensor(model, graph, "v_slice", types.FLOAT32, [1, 1, 4, tokens])
        mask = retrofit.add_tensor(model, graph, "mask", types.FLOAT32, attention_shape)
        idx = retrofit.add_tensor(model, graph, "indices", types.INT32, [4], np.zeros(4, dtype=np.int32))
        kout = retrofit.add_tensor(model, graph, "k_out", types.FLOAT32, [1, 1, 8, 4])
        vout = retrofit.add_tensor(model, graph, "v_out", types.FLOAT32, [1, 1, 4, 8])
        logits = retrofit.add_tensor(model, graph, "logits", types.FLOAT32, attention_shape)
        masked = retrofit.add_tensor(model, graph, "masked", types.FLOAT32, attention_shape)
        graph.inputs, graph.outputs = [k, v, ks, vs, mask], [kout, vout, masked]
        graph.operators = [
            retrofit.make_op(model, op.DYNAMIC_UPDATE_SLICE, [k, ks, idx], [kout]),
            retrofit.make_op(model, op.DYNAMIC_UPDATE_SLICE, [v, vs, idx], [vout]),
            retrofit.make_op(model, op.BATCH_MATMUL, [ks, kout], [logits],
                             fb.BuiltinOptions.BatchMatMulOptions, fb.BatchMatMulOptionsT(adjY=True)),
            retrofit.make_op(model, op.ADD, [logits, mask], [masked]),
        ]
        model.signatureDefs.append(fb.SignatureDefT(signatureKey=key, subgraphIndex=len(model.subgraphs),
                                                    inputs=[fb.TensorMapT(name=graph.tensors[i].name, tensorIndex=i)
                                                            for i in graph.inputs],
                                                    outputs=[fb.TensorMapT(name=graph.tensors[i].name, tensorIndex=i)
                                                             for i in graph.outputs]))
        model.subgraphs.append(graph)
    return retrofit.pack_model(model)


class GpuForm(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.base = self.out / "model_int8.litertlm"
        write_old(self.base, [(T.TFLiteModel, "prefill_decode", attention_graph())])
        self.form_dir = self.out / "gpu_form"
        self.destination = self.form_dir / "model_int8_composites.litertlm"

    def run_form(self, report=None):
        result = gpu_form.make_gpu_form(self.base, self.out, report)
        self.assertEqual(json.loads((self.form_dir / "gpu_form.json").read_text()), result)
        return result

    @unittest.skipUnless((Path(sys.executable).parent / "litert-lm").exists() or shutil.which("litert-lm"),
                         "LiteRT-LM CLI required for synthetic bundle pack/unpack")
    def test_made_with_real_retrofit(self):
        before = self.base.read_bytes()
        with patch.object(gpu_form, "run_verifier", return_value=("same\nanswer", None)) as run:
            result = self.run_form()
        self.assertEqual(result["status"], "made", result["reason"])
        self.assertEqual(result["file"], self.destination.name)
        self.assertEqual(result["dir"], "gpu_form")
        self.assertEqual(result["base_sha256"], gpu_form.sha256(self.base))
        self.assertEqual(result["sha256"], gpu_form.sha256(self.destination))
        self.assertEqual(result["bytes"], self.destination.stat().st_size)
        self.assertEqual(result["weights_identical"], {"ok": True, "buffers": 3})
        self.assertEqual(result["composites"], dict(zip((*gpu_form.COMPOSITES, *gpu_form.PLAIN_OPS), (2, 2, 0, 0))))
        self.assertEqual(self.base.read_bytes(), before)
        self.assertEqual(result["cpu_answers"]["equal"], 8)
        self.assertEqual([call.args[2] for call in run.call_args_list],
                         [q + SUFFIX for _, q, _ in QUESTIONS] * 2)
        self.assertTrue(all(call.kwargs == {"backend": "cpu", "max_output_tokens": 256}
                            for call in run.call_args_list))

    @unittest.skipUnless((Path(sys.executable).parent / "litert-lm").exists() or shutil.which("litert-lm"),
                         "LiteRT-LM CLI required for synthetic bundle pack/unpack")
    def test_made_run_keeps_gpu_artifacts_out_of_plain_output(self):
        with patch.object(gpu_form, "run_verifier", return_value=("same answer", None)):
            result = self.run_form()
        self.assertEqual(result["status"], "made", result["reason"])
        self.assertEqual(sorted(self.out.glob("*.litertlm")), [self.base])
        self.assertEqual(list(self.out.glob("gpu_form*.json")), [])
        self.assertTrue((self.form_dir / "gpu_form_retrofit.json").is_file())

    def test_tool_refusals_keep_the_tools_reason(self):
        self.form_dir.mkdir()
        for reason in (
            "model: refused, the ExecutorMetadata declares 1 linear-attention state buffer(s) (kv_cache_c_0)",
            "prefill_2: mask consumer op 6 (ADD) is not CONCATENATION(mask x g, axis 2)",
            "decode: no attention layer found",
            "decode: already has param_tensor",
        ):
            with self.subTest(reason=reason):
                self.destination.touch()
                error = subprocess.CompletedProcess([], 1, "", f"RuntimeError: {reason}\n")
                with patch.dict(os.environ, LITERT_LM_CLI="/test/litert-lm"), \
                        patch.object(gpu_form.subprocess, "run", return_value=error) as run, \
                        patch.object(gpu_form, "run_verifier") as verify:
                    result = self.run_form()
                self.assertEqual((result["status"], result["reason"]), ("not_applicable", reason))
                self.assertFalse(self.destination.exists())
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[0], sys.executable)
                self.assertEqual(Path(cmd[3]).parent.parent, self.form_dir)
                self.assertEqual(cmd[4:], ["--decomp", "exporter", "--mask", "add_bcast",
                                           "--report", str(self.form_dir / "gpu_form_retrofit.json")])
                self.assertGreater(run.call_args.kwargs["timeout"], 0)
                verify.assert_not_called()

    @unittest.skipUnless((Path(sys.executable).parent / "litert-lm").exists() or shutil.which("litert-lm"),
                         "LiteRT-LM CLI required for synthetic bundle pack/unpack")
    def test_cpu_mismatch_leaves_no_output(self):
        self.form_dir.mkdir()
        self.destination.write_bytes(b"previous")
        with patch.object(gpu_form, "cpu_answers", side_effect=[["base"] * 8, ["base"] * 7 + ["new"]]):
            result = self.run_form()
        self.assertEqual(result["status"], "failed", result)
        self.assertEqual(result["cpu_answers"]["equal"], 7)
        self.assertIsNone(result["file"])
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.form_dir.glob(".gpu-form-*")), [])

    def test_cached_gate_answers_require_matching_settings_and_raw_text(self):
        gate = dict(backend="cpu", top_k=1, max_new_tokens=256, litert_lm="v",
                    questions=[dict(label=label, question=q, raw="result", retried=False)
                               for label, q, _ in QUESTIONS])
        report = dict(bundle_sha256="sha", gate=gate)
        self.assertEqual(gpu_form.cached_answers(report, "sha", "v"), ["result"] * 8)
        self.assertIsNone(gpu_form.cached_answers(report, "other", "v"))
        self.assertIsNone(gpu_form.cached_answers(report, "sha", "other"))
        gate["max_new_tokens"] = 512
        self.assertIsNone(gpu_form.cached_answers(report, "sha", "v"))

    def test_verifier_uses_a_templated_message_and_caps_output_tokens(self):
        runtime = SimpleNamespace(Engine=MagicMock(), Backend=Mock(), SamplerConfig=Mock())
        engine = runtime.Engine.return_value.__enter__.return_value
        conversation = engine.create_conversation.return_value.__enter__.return_value
        conversation.send_message.return_value = " exact\ntext ⏎ "
        output = io.StringIO()
        with patch.dict(sys.modules, litert_lm=runtime), contextlib.redirect_stdout(output):
            self.assertEqual(litert_lm_cli_verifier.main(
                [str(self.base), "prompt", "--backend", "cpu", "--max-output-tokens", "64"]), 0)
        runtime.SamplerConfig.assert_called_once_with(top_k=1)
        engine.create_conversation.assert_called_once_with(
            sampler_config=runtime.SamplerConfig.return_value, max_output_tokens=64)
        conversation.send_message.assert_called_once_with("prompt")
        self.assertEqual(json.loads(output.getvalue()), {"text": " exact\ntext ⏎ "})

    def test_standalone_cli_exit_codes(self):
        for status, code in (("made", 0), ("not_applicable", 3), ("failed", 1)):
            with self.subTest(status=status), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(sys, "argv", ["gpu_form.py", str(self.base), "--out", str(self.out)]), \
                    patch.object(gpu_form, "make_gpu_form",
                                 return_value={"status": status, "file": "made", "reason": "reason"}) as make:
                self.assertEqual(gpu_form.main(), code)
                make.assert_called_once_with(self.base, self.out, None)

    def test_stale_files_are_cleared_before_temp_directory_failure(self):
        self.form_dir.mkdir()
        names = [self.destination.name, "gpu_form.json", "gpu_form_retrofit.json"]
        stale = [directory / name for directory in (self.form_dir, self.out) for name in names]
        other = self.out / "another_int8_composites.litertlm"
        for path in [*stale, other]:
            path.write_bytes(b"previous")
        with patch.object(gpu_form.tempfile, "TemporaryDirectory", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            gpu_form.make_gpu_form(self.base, self.out, None)
        self.assertFalse(any(path.exists() for path in stale))
        self.assertEqual(other.read_bytes(), b"previous")

    @unittest.skipUnless((Path(sys.executable).parent / "litert-lm").exists() or shutil.which("litert-lm"),
                         "LiteRT-LM CLI required for synthetic bundle pack/unpack")
    def test_both_cpu_runs_use_256_tokens_and_blank_pairs_fail(self):
        replies = [("answer", None)] * 7 + [(" \n", None)]
        with patch.object(gpu_form, "run_verifier", side_effect=replies * 2) as run:
            result = self.run_form()
        self.assertEqual(result["status"], "failed", result)
        self.assertEqual(result["cpu_answers"]["equal"], 7)
        self.assertEqual(result["cpu_answers"]["max_new_tokens"], 256)
        self.assertFalse(self.destination.exists())
        self.assertEqual(run.call_count, 16)
        for call in run.call_args_list:
            self.assertEqual(call.args[3], 256)
            self.assertEqual(call.kwargs, {"backend": "cpu", "max_output_tokens": 256})
        self.assertEqual([call.args[1] for call in run.call_args_list[:8]], [self.base] * 8)
        self.assertEqual({call.args[1].name for call in run.call_args_list[8:]}, {"candidate.litertlm"})

    @unittest.skipUnless((Path(sys.executable).parent / "litert-lm").exists() or shutil.which("litert-lm"),
                         "LiteRT-LM CLI required for synthetic bundle pack/unpack")
    def test_kv_writes_without_a_mask_input_are_not_applicable(self):
        model = retrofit.fb.ModelT.InitFromObj(retrofit.fb.Model.GetRootAsModel(attention_graph(), 0))
        for sig in model.signatureDefs:
            for entry in sig.inputs:
                if entry.name == b"mask":
                    entry.name = "other_input"
        write_old(self.base, [(T.TFLiteModel, "prefill_decode", retrofit.pack_model(model))])
        with patch.object(gpu_form, "run_verifier") as run:
            result = self.run_form()
        self.assertEqual(result["status"], "not_applicable", result)
        self.assertIn("missing the mask input", result["reason"])
        self.assertFalse(self.destination.exists())
        run.assert_not_called()


class ConverterGpuForm(unittest.TestCase):
    def run_converter(self, flags, *, task="text", route=None, status="converted_pass"):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            bundle = out / "plain.litertlm"
            bundle.write_bytes(b"base")
            lock = out / "plain.lock.json"
            lock.write_bytes(b"lock")
            argv = ["convert.py", "org/model", "--out", work, *flags]
            info = SimpleNamespace(sha="revision", last_modified=datetime.datetime.now(datetime.timezone.utc),
                                   siblings=[], gated=False)

            def complete(_converter, args, report, *_rest):
                report["decisions"]["task"] = task
                if route:
                    report["decisions"]["route"] = route
                report.update(status=status, stage=None, bundle=str(bundle), bundle_bytes=4,
                              chat_turns={"passed": True})
                convert.write_report(report)
                return 2 if status == "refused" else 0

            output = io.StringIO()
            # Intercept the dispatch at the ASR route to exercise the real CLI
            # parser and report lifecycle without fetching or exporting.
            with patch.object(sys, "argv", argv), patch.object(sys, "stdout", output), \
                    patch.object(output, "reconfigure", create=True), \
                    patch.object(convert, "retire_report_identities"), patch.object(convert, "in_gemma4_env", return_value=False), \
                    patch.object(convert, "curated_key", return_value="fixture"), \
                    patch("curated_build.run", side_effect=lambda c, a, r, *rest: complete(c, a, r, *rest)), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", return_value='{"model_type":"whisper"}'), \
                    patch.object(convert.asr_route, "wants_asr", return_value=True), \
                    patch.object(convert.asr_route, "run", side_effect=complete), \
                    patch.object(gpu_form, "make_gpu_form",
                                 return_value={"status": "made", "file": "new.litertlm", "dir": "gpu_form"}) as make, \
                    self.assertRaises(SystemExit) as stop:
                convert.main()
            record = json.loads((out / "convert_report.json").read_text())
            self.assertEqual(bundle.read_bytes(), b"base")
            self.assertEqual(lock.read_bytes(), b"lock")
            return stop.exception.code, record, output.getvalue(), make

    def test_skipped_options_and_routes_keep_the_status_and_exit(self):
        cases = [
            (["--recipe", recipe], "text", None, "converted_pass", f"recipe {recipe}")
            for recipe in ("gpu", "float32", "int8-wo")
        ] + [
            ([], task, None, "converted_pass", f"task {task}")
            for task in ("asr", "vlm", "tts", "document")
        ] + [
            (["--recipe", "fp16"], "text", None, "refused", "recipe fp16"),
            (["--check"], "text", None, "accepted", "--check"),
            (["--smoke", "--max-minutes", "0"], "text", None, "smoke_pass", "--smoke"),
            (["--no-gate"], "text", None, "built", "--no-gate"),
            (["--curated"], "text", None, "converted_pass", "--curated"),
            ([], "text", "gemma4_v2", "converted_pass", "route gemma4_v2"),
            ([], "text", None, "refused", "conversion status refused"),
        ]
        for flags, task, route, status, reason in cases:
            with self.subTest(reason=reason):
                code, record, output, make = self.run_converter(
                    ["--gpu-form", "retrofit", *flags], task=task, route=route, status=status)
                plain_code, plain, _, _ = self.run_converter(flags, task=task, route=route, status=status)
                self.assertEqual((code, record["status"]), (plain_code, plain["status"]))
                self.assertEqual(record["gpu_form"], {"status": "not_applicable", "reason": reason})
                self.assertEqual(output.count("gpu_form: "), 1)
                make.assert_not_called()

    def test_off_and_default_leave_the_report_key_absent(self):
        for flags in ([], ["--gpu-form", "off"]):
            with self.subTest(flags=flags):
                code, record, out, make = self.run_converter(flags, task="asr")
                self.assertEqual((code, record["status"]), (0, "converted_pass"))
                self.assertNotIn("gpu_form", record)
                self.assertNotIn("gpu_form:", out)
                make.assert_not_called()

    def test_passing_dedicated_text_route_is_eligible(self):
        code, report, out, make = self.run_converter(["--gpu-form", "retrofit"], route="needle3")
        self.assertEqual((code, report["status"]), (0, "converted_pass"))
        self.assertEqual(report["gpu_form"], {"status": "made", "file": "new.litertlm", "dir": "gpu_form"})
        self.assertEqual(out.count("gpu_form: "), 1)
        make.assert_called_once()

    def test_passing_text_conversion_records_optional_result_and_preserves_exit(self):
        for recipe, err in (("int8", None), ("int4", RuntimeError("test failure"))):
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as work:
                out = Path(work)
                bundle = out / "base.litertlm"
                bundle.touch()
                args = SimpleNamespace(recipe=recipe, task="text", no_gate=False, smoke=False,
                                       gate_script=None, reference=None, min_correct=6, gpu_form="retrofit")
                report = dict(model="org/model", revision="rev", output_dir=work, bundle_bytes=0,
                              decisions={"task": "text"}, chat_turns={"passed": True})
                gate = dict(score=8, of=8, passed=True, degenerate=False)
                check = dict(engine="runtime", backend="cpu", seconds=0, answer_head="pineapple",
                             pass_=True, arithmetic={})
                check["pass"] = check.pop("pass_")

                def run_gate(cmd, **_kwargs):
                    Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(gate))
                    return subprocess.CompletedProcess(cmd, 0)

                with patch.object(convert, "resolve_litert_lm_cli", return_value="litert-lm"), \
                        patch.object(convert, "converter_info", return_value={}), \
                        patch.object(convert.subprocess, "run", side_effect=run_gate), \
                        patch.object(check_bundle, "check", return_value=check), \
                        patch.object(gpu_form, "make_gpu_form",
                                     return_value={"status": "made", "file": "new.litertlm", "dir": "gpu_form"},
                                     side_effect=err) as make, self.assertRaises(SystemExit) as stop:
                    convert.finish_conversion(args, report, out, bundle, None, None)
                loaded = json.loads((out / "convert_report.json").read_text())
                self.assertEqual((stop.exception.code, loaded["status"]), (0, "converted_pass"))
                self.assertEqual(loaded["gpu_form"]["status"], "failed" if err else "made")
                self.assertEqual(make.call_args.args[:2], (bundle, out))
                self.assertEqual(make.call_args.args[2]["status"], "converted_pass")
                self.assertTrue((out / "model.lock.json").is_file())

    def test_capped_conversion_runs_retrofit_after_the_plain_child_finishes(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            bundle = out / "base.litertlm"
            args = SimpleNamespace(recipe="int8", task=None, max_minutes=1, gpu_form="retrofit")
            report = dict(output_dir=work, status="converted_pass", bundle=str(bundle), decisions={"task": "text"})
            order = []

            def finish_child(timeout):
                self.assertEqual(timeout, 60)
                convert.write_report(report)
                order.append("plain")
                return 0

            def make_form(*_args):
                self.assertEqual(order, ["plain"])
                return {"status": "failed", "reason": "parity"}

            child = SimpleNamespace(wait=finish_child)
            with patch.object(convert.subprocess, "Popen", return_value=child), \
                    patch.object(gpu_form, "make_gpu_form", side_effect=make_form), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(convert.run_capped(args, out), 0)
            self.assertEqual(output.getvalue(), "gpu_form: failed parity\n")
            result = json.loads((out / "convert_report.json").read_text())
            self.assertEqual(result["status"], "converted_pass")
            self.assertEqual(result["gpu_form"], {"status": "failed", "reason": "parity"})


class BrokenGpuOutput(io.StringIO):
    def write(self, text):
        if text.startswith("gpu_form:"):
            raise BrokenPipeError("closed GPU output")
        return super().write(text)


class ConverterGpuFormRegressions(unittest.TestCase):
    def test_flag_off_capped_timeout_preserves_previous_gpu_form_and_raises_broken_pipe(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            path = out / "convert_report.json"
            model = "org/model"
            argv = ["convert.py", model, "--out", work, "--max-minutes", "1"]
            previous = dict(model=model, status="started", stage="trace", decisions={"task": "text"},
                            gpu_form={"status": "made", "file": "model_int8_composites.litertlm"})
            path.write_text(json.dumps(previous))
            expected = dict(previous, output_dir=work, status="failed",
                            failure=convert.failure("trace", "timeout after 1 min (--max-minutes)",
                                                    seconds=60, toolchain=None))
            child = Mock()
            child.wait.side_effect = [subprocess.TimeoutExpired("convert", 60), -9]
            reader, writer = os.pipe()
            os.close(reader)
            with io.TextIOWrapper(io.FileIO(writer, "w"), write_through=True) as stderr, \
                    contextlib.redirect_stderr(stderr), patch.object(sys, "argv", argv), \
                    patch.dict(os.environ, {convert.CAPPED_CHILD_ENV: ""}), \
                    patch.object(convert.subprocess, "Popen", return_value=child), \
                    patch.object(convert.os, "killpg"), patch.object(convert.time, "time", side_effect=[100, 160]), \
                    self.assertRaises(BrokenPipeError):
                convert.main()
            self.assertEqual(path.read_bytes(), json.dumps(expected, indent=2).encode())

    def test_flag_off_main_exception_calls_fail_with_base_traceback(self):
        script = ROOT / "scripts" / "convert.py"
        fail = Mock(side_effect=SystemExit(3))

        def crash(converter, _args, report, _out):
            converter.fail = fail
            report["stage"] = "trace"
            raise RuntimeError("conversion crashed")

        with tempfile.TemporaryDirectory() as work, \
                patch.object(sys, "argv", [str(script), convert.overtone_route.MODEL, "--out", work]), \
                patch.dict(os.environ, PYTHONHASHSEED=convert.HASH_SEED), \
                patch.object(convert.overtone_route, "run", crash), \
                contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as stop:
            runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(stop.exception.code, 3)
        tb = stderr.getvalue()
        fail.assert_called_once_with("RuntimeError: conversion crashed", stage="trace", context=tb)
        self.assertEqual(re.findall(r'^  File ".*", line \d+, in (\w+|<module>)$', tb, re.MULTILINE),
                         ["<module>", "main", "convert_model", "crash"])
        self.assertTrue(tb.endswith("RuntimeError: conversion crashed\n"))

    def test_optional_update_runs_after_plain_report_and_lock_and_retries_as_failed(self):
        for fail_retry in (False, True):
            with self.subTest(fail_retry=fail_retry), tempfile.TemporaryDirectory() as work:
                out = Path(work)
                bundle = out / "base.litertlm"
                bundle.touch()
                path = out / "convert_report.json"
                lock = out / "model.lock.json"
                args = SimpleNamespace(recipe="int8", task="text", no_gate=False, smoke=False,
                                       gate_script=None, reference=None, min_correct=6, gpu_form="retrofit")
                report = dict(model="org/model", revision="rev", output_dir=work, bundle_bytes=0,
                              decisions={"task": "text"}, chat_turns={"passed": True})
                gate = dict(score=8, of=8, passed=True, degenerate=False)
                check = {"engine": "runtime", "backend": "cpu", "seconds": 0,
                         "answer_head": "pineapple", "pass": True, "arithmetic": {}}
                plain = {}
                replace = Path.replace

                def run_gate(cmd, **_kwargs):
                    Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(gate))
                    return subprocess.CompletedProcess(cmd, 0)

                def make_form(*_args):
                    plain["report"] = path.read_bytes()
                    plain["lock"] = lock.read_bytes()
                    return {"status": "made", "file": "new.litertlm", "dir": "gpu_form"}

                def fail_replace(src, dest):
                    if dest == path and (result := json.loads(src.read_text()).get("gpu_form")):
                        if fail_retry or result["status"] == "made":
                            raise OSError("disk full")
                    return replace(src, dest)

                with patch.object(convert, "resolve_litert_lm_cli", return_value="litert-lm"), \
                        patch.object(convert, "converter_info", return_value={}), \
                        patch.object(convert.subprocess, "run", side_effect=run_gate), \
                        patch.object(check_bundle, "check", return_value=check), \
                        patch.object(gpu_form, "make_gpu_form", side_effect=make_form), \
                        patch.object(Path, "replace", fail_replace), \
                        contextlib.redirect_stdout(BrokenGpuOutput()), self.assertRaises(SystemExit) as stop:
                    convert.finish_conversion(args, report, out, bundle, None, None)
                self.assertEqual(stop.exception.code, 0)
                self.assertEqual(lock.read_bytes(), plain["lock"])
                if fail_retry:
                    self.assertEqual(path.read_bytes(), plain["report"])
                else:
                    loaded = json.loads(path.read_bytes())
                    self.assertEqual(loaded.pop("gpu_form"), {"status": "failed", "reason": "disk full"})
                    self.assertEqual(loaded, json.loads(plain["report"]))

    def test_exit_callback_cleans_skipped_artifacts_and_preserves_system_exit(self):
        for mode in ("retrofit", "off"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                out = Path(work)
                argv = ["convert.py", "org/model", "--out", work, "--gpu-form", mode]
                bundle = out / "model_int8.litertlm"
                form_dir = out / "gpu_form"
                form_dir.mkdir()
                stale = [form_dir / "model_int8_composites.litertlm", form_dir / "gpu_form.json",
                         form_dir / "gpu_form_retrofit.json"]
                other = out / "other_composites.litertlm"
                for path in [bundle, *stale, other]:
                    path.write_bytes(b"previous")
                info = SimpleNamespace(sha="revision", last_modified=datetime.datetime.now(datetime.timezone.utc),
                                       siblings=[], gated=False)
                output = BrokenGpuOutput()

                def refuse(_converter, _args, report, *_rest):
                    report.update(status="refused", stage=None)
                    convert.write_report(report)
                    return 2

                with patch.object(sys, "argv", argv), contextlib.redirect_stdout(output), \
                        patch.object(output, "reconfigure", create=True), \
                        patch.object(convert, "in_gemma4_env", return_value=False), \
                        patch("huggingface_hub.HfApi.model_info", return_value=info), \
                        patch.object(convert, "hub_text", return_value='{"model_type":"whisper"}'), \
                        patch.object(convert.asr_route, "wants_asr", return_value=True), \
                        patch.object(convert.asr_route, "run", side_effect=refuse), \
                        self.assertRaises(SystemExit) as stop:
                    convert.main()
                self.assertEqual(stop.exception.code, 2)
                report = json.loads((out / "convert_report.json").read_text())
                self.assertEqual(report["status"], "refused")
                self.assertEqual("gpu_form" in report, mode == "retrofit")
                self.assertEqual([path.exists() for path in stale], [mode == "off"] * 3)
                self.assertEqual(form_dir.exists(), mode == "off")
                self.assertEqual(bundle.read_bytes(), b"previous")
                self.assertEqual(other.read_bytes(), b"previous")

    def test_capped_timeout_publishes_plain_failure_before_optional_print(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            bundle = out / "model_int8.litertlm"
            form_dir = out / "gpu_form"
            form_dir.mkdir()
            stale = [form_dir / "model_int8_composites.litertlm", form_dir / "gpu_form.json",
                     form_dir / "gpu_form_retrofit.json"]
            for path in stale:
                path.write_bytes(b"previous")
            args = SimpleNamespace(model="org/model", recipe="int8", task=None, max_minutes=1, gpu_form="retrofit")
            convert.write_report(dict(output_dir=work, model=args.model, status="started",
                                      stage="trace", bundle=str(bundle), decisions={"task": "text"},
                                      gpu_form={"status": "made", "file": stale[0].name, "dir": "gpu_form"}))
            child = Mock()
            child.wait.side_effect = [subprocess.TimeoutExpired("convert", 60), -9]
            with patch.object(convert.subprocess, "Popen", return_value=child), \
                    patch.object(convert.os, "killpg"), contextlib.redirect_stdout(BrokenGpuOutput()):
                self.assertEqual(convert.run_capped(args, out), 3)
            report = json.loads((out / "convert_report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["failure"]["stage"], "trace")
            self.assertEqual(report["gpu_form"]["status"], "not_applicable")
            self.assertFalse(any(path.exists() for path in stale))

    def test_capped_early_exit_uses_current_stem_and_preserves_previous_report(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            path = out / "convert_report.json"
            form_dir = out / "gpu_form"
            form_dir.mkdir()
            current = form_dir / "model_int8_composites.litertlm"
            previous = form_dir / "other_int8_composites.litertlm"
            for artifact in (current, previous, form_dir / "gpu_form.json", form_dir / "gpu_form_retrofit.json"):
                artifact.touch()
            convert.write_report(dict(output_dir=work, model="org/other", status="converted_pass",
                                      bundle=str(out / "other_int8.litertlm"), decisions={"task": "text"}))
            before = path.read_bytes()
            argv = ["convert.py", "org/model", "--out", work, "--max-minutes", "1", "--gpu-form", "retrofit"]
            child = Mock()
            child.wait.return_value = 2
            output = io.StringIO()
            with patch.object(sys, "argv", argv), patch.object(convert.subprocess, "Popen", return_value=child), \
                    contextlib.redirect_stdout(output), patch.object(output, "reconfigure", create=True), \
                    self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, 2)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(previous.exists())
            self.assertFalse(current.exists())
            self.assertFalse((form_dir / "gpu_form.json").exists())
            self.assertFalse((form_dir / "gpu_form_retrofit.json").exists())


if __name__ == "__main__":
    unittest.main()

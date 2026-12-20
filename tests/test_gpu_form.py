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

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_bundle
import convert
import gpu_form
import litert_lm_cli_verifier
from verify_quality import QUESTIONS, SUFFIX
from tools.gpu_graph import gpu_graph_retrofit as retrofit
from tools.gpu_graph.test_litertlm_section_swap import T, write_old
from test_card_check import conversion, cv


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

    def run_form(self):
        result = gpu_form.make_gpu_form(self.base, self.out)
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
        self.assertEqual(result["cpu_answers"]["plain_source"], "fresh")
        self.assertEqual([call.args[2] for call in run.call_args_list],
                         [q + SUFFIX for _, q, _ in QUESTIONS] * 2)
        self.assertTrue(all(call.args[3] == 512 and call.kwargs == {"backend": "cpu", "max_output_tokens": 512}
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
                make.assert_called_once_with(self.base, self.out)

    def test_stale_files_are_cleared_before_temp_directory_failure(self):
        self.form_dir.mkdir()
        names = [self.destination.name, "gpu_form.json", "gpu_form_retrofit.json"]
        stale = [directory / name for directory in (self.form_dir, self.out) for name in names]
        other = self.out / "another_int8_composites.litertlm"
        for path in [*stale, other]:
            path.write_bytes(b"previous")
        with patch.object(gpu_form.tempfile, "TemporaryDirectory", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            gpu_form.make_gpu_form(self.base, self.out)
        self.assertFalse(any(path.exists() for path in stale))
        self.assertEqual(other.read_bytes(), b"previous")

    @unittest.skipUnless((Path(sys.executable).parent / "litert-lm").exists() or shutil.which("litert-lm"),
                         "LiteRT-LM CLI required for synthetic bundle pack/unpack")
    def test_both_cpu_runs_use_512_tokens_and_blank_pairs_fail_after_retry(self):
        replies = [("answer", None)] * 7 + [(" \n", None)]
        with patch.object(gpu_form, "run_verifier", side_effect=replies * 2 + [(" \n", None)] * 2) as run:
            result = self.run_form()
        self.assertEqual(result["status"], "failed", result)
        self.assertEqual(result["cpu_answers"]["equal"], 7)
        self.assertEqual(result["cpu_answers"]["max_new_tokens"], 512)
        self.assertEqual(result["cpu_answers"]["retry_max_new_tokens"], 1712)
        self.assertEqual(result["cpu_answers"]["retried"], [QUESTIONS[-1][0]])
        self.assertFalse(self.destination.exists())
        self.assertEqual(run.call_count, 18)
        for call, budget in zip(run.call_args_list, [512] * 16 + [1712] * 2, strict=True):
            self.assertEqual(call.args[3], budget)
            self.assertEqual(call.kwargs, {"backend": "cpu", "max_output_tokens": budget})
        self.assertEqual([call.args[1] for call in run.call_args_list[:8]], [self.base] * 8)
        self.assertEqual({call.args[1].name for call in run.call_args_list[8:16]}, {"candidate.litertlm"})
        self.assertEqual(run.call_args_list[16].args[1], self.base)
        self.assertEqual(run.call_args_list[17].args[1].name, "candidate.litertlm")
        self.assertEqual([call.args[2] for call in run.call_args_list[16:]], [QUESTIONS[-1][1] + SUFFIX] * 2)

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


@pytest.fixture
def no_gate_file_reads(monkeypatch):
    original = Path.open

    def open_path(path, mode="r", *args, **kwargs):
        if path.name == "gate.json" and "r" in mode:
            pytest.fail("GPU form must not read gate.json")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)


@pytest.mark.parametrize("from_disk", [False, True])
@pytest.mark.parametrize("prompt", ["different", "missing", "valid"])
def test_retrofit_ignores_gate_answers(tmp_path, monkeypatch, no_gate_file_reads, from_disk, prompt):
    sibling = Path(sys.executable).parent / "litert-lm"
    cli = str(sibling) if sibling.is_file() else shutil.which("litert-lm")
    if not cli:
        pytest.skip("LiteRT-LM CLI required for synthetic bundle pack/unpack")
    version = subprocess.run([cli, "--version"], capture_output=True, text=True,
                             check=True, timeout=30).stdout.strip().split("version")[-1].strip()
    plain = tmp_path / "model_int8.litertlm"
    write_old(plain, [(T.TFLiteModel, "prefill_decode", attention_graph())])
    sha = gpu_form.sha256(plain)
    rows = [dict(label=label, question=q, prompt=q + SUFFIX, raw="answer", retried=False)
            for label, q, _ in QUESTIONS]
    if prompt == "missing":
        del rows[0]["prompt"]
    elif prompt == "different":
        rows[0]["prompt"] += " (different suffix)"
    gate = dict(backend="cpu", top_k=1, max_new_tokens=512, litert_lm=version,
                bundle_sha256=sha, questions=rows)
    report = dict(output_dir=str(tmp_path), bundle=str(plain), bundle_sha256=sha,
                  status="converted_pass", decisions={"task": "text"})
    if from_disk:
        (tmp_path / "gate.json").write_text(json.dumps(gate))
    else:
        report["gate"] = gate

    def generate(_verifier, bundle, prompt, max_tokens, *, backend, max_output_tokens):
        if bundle == plain and prompt == QUESTIONS[0][1] + SUFFIX:
            return "different", None
        return "answer", None

    verify = Mock(side_effect=generate)
    monkeypatch.setattr(gpu_form, "run_verifier", verify)
    args = SimpleNamespace(recipe="int8", task="text")
    convert.finish_gpu_form_report(args, report)
    result = report["gpu_form"]

    assert result["status"] == "failed", result
    assert result["cpu_answers"]["equal"] == 7
    assert result["cpu_answers"]["plain_source"] == "fresh"
    assert result["cpu_answers"]["retried"] == []
    assert [call.args[1] for call in verify.call_args_list[:8]] == [plain] * 8
    assert [call.args[2:] for call in verify.call_args_list] == [(q + SUFFIX, 512) for _, q, _ in QUESTIONS] * 2
    assert all(call.kwargs == {"backend": "cpu", "max_output_tokens": 512}
               for call in verify.call_args_list)
    assert not (tmp_path / "gpu_form" / "model_int8_composites.litertlm").exists()


@pytest.mark.parametrize("retry_plain, retry_candidate, matches", [
    ("finished", "finished", 8),
    (" \n", " \n", 6),
    ("finished", "different", 6),
])
def test_cpu_answer_retry(tmp_path, monkeypatch, retry_plain, retry_candidate, matches):
    plain = tmp_path / "plain.litertlm"
    candidate = tmp_path / "candidate.litertlm"
    retried = [QUESTIONS[i] for i in (0, 6)]
    retry_prompts = {q + SUFFIX for _, q, _ in retried}

    def generate(_verifier, bundle, prompt, max_tokens, *, backend, max_output_tokens):
        if prompt in retry_prompts:
            if max_tokens == 1712:
                return (retry_plain if bundle == plain else retry_candidate), None
            return "", None
        return "answer", None

    verify = Mock(side_effect=generate)
    monkeypatch.setattr(gpu_form, "run_verifier", verify)
    result = {"base_sha256": "sha", "cpu_answers": {}}
    if matches == 8:
        gpu_form.check_cpu_answers(result, plain, candidate, "v")
    else:
        with pytest.raises(ValueError, match=f"{matches}/8"):
            gpu_form.check_cpu_answers(result, plain, candidate, "v")

    assert result["cpu_answers"]["equal"] == matches
    expected = [(bundle, q + SUFFIX, 512) for bundle in (plain, candidate) for _, q, _ in QUESTIONS]
    expected += [(bundle, q + SUFFIX, 1712) for bundle in (plain, candidate) for _, q, _ in retried]
    assert sorted(call.args[1:] for call in verify.call_args_list) == sorted(expected)
    assert all(call.kwargs == {"backend": "cpu", "max_output_tokens": call.args[3]}
               for call in verify.call_args_list)
    assert result["cpu_answers"]["max_new_tokens"] == 512
    assert result["cpu_answers"]["retry_max_new_tokens"] == 1712
    assert result["cpu_answers"]["retried"] == [label for label, _, _ in retried]


def test_cpu_answer_candidate_only_blank_does_not_retry(tmp_path, monkeypatch):
    plain = tmp_path / "plain.litertlm"
    candidate = tmp_path / "candidate.litertlm"
    verify = Mock(side_effect=[("answer", None)] * 15 + [(" \n", None)])
    monkeypatch.setattr(gpu_form, "run_verifier", verify)
    result = {"base_sha256": "sha", "cpu_answers": {}}

    with pytest.raises(ValueError, match="7/8"):
        gpu_form.check_cpu_answers(result, plain, candidate, "v")

    assert result["cpu_answers"]["equal"] == 7
    assert result["cpu_answers"]["retried"] == []
    assert [call.args[1:] for call in verify.call_args_list] == [
        (bundle, q + SUFFIX, 512) for bundle in (plain, candidate) for _, q, _ in QUESTIONS]
    assert all(call.kwargs == {"backend": "cpu", "max_output_tokens": 512}
               for call in verify.call_args_list)


@pytest.mark.parametrize("from_disk", [False, True])
@pytest.mark.parametrize("budget, retried", [(256, False), (512, True), (512, "missing"), (512, None)])
def test_cpu_answers_ignore_cache_with_different_budget(fused, fused_cpu_candidate, no_gate_file_reads,
                                                        from_disk, budget, retried):
    rows = [dict(label=label, question=q, prompt=q + SUFFIX, raw="cached", retried=False)
            for label, q, _ in QUESTIONS]
    if retried == "missing":
        del rows[0]["retried"]
    else:
        rows[0]["retried"] = retried
    gate = dict(backend="cpu", top_k=1, max_new_tokens=budget, litert_lm="v",
                bundle_sha256=fused.report["bundle_sha256"], questions=rows)
    if from_disk:
        (fused.out / "gate.json").write_text(json.dumps(gate))
    else:
        fused.report["gate"] = gate
    result = gpu_form.make_fused_gpu_form(fused.base, fused.out, fused.report, fused.handoff, "python")

    assert result["status"] == "made", result
    assert result["cpu_answers"]["equal"] == 8
    assert result["cpu_answers"]["plain_source"] == "fresh"
    calls = fused.verify.call_args_list
    assert [call.args[1] for call in calls[:8]] == [fused.base] * 8
    assert [call.args[1].name for call in calls[8:]] == ["model.litertlm"] * 8
    assert [call.args[2:] for call in calls] == [(q + SUFFIX, 512) for _, q, _ in QUESTIONS] * 2
    assert all(call.kwargs == {"backend": "cpu", "max_output_tokens": 512}
               for call in calls)
    assert result["cpu_answers"]["retried"] == []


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
                make.assert_called_once_with(bundle, out)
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


def fused_graph(*, missing=None, extra_bmm=False, omit=None):
    fb, op = retrofit.fb, retrofit.OP
    model = fb.ModelT(version=3, buffers=[fb.BufferT()], subgraphs=[], operatorCodes=[], signatureDefs=[])
    required = ("odml.sdpa_transposed", "odml.qkv_norm_rope", "odml.swiglu", "odml.cache_update")
    for key in ("prefill_128", "prefill_1024", "decode", "decode_1"):
        if key == omit:
            continue
        graph = fb.SubGraphT(name=key, tensors=[], inputs=[], outputs=[], operators=[])
        names = list(required) * 2
        if key == "prefill_1024" and missing:
            names.remove(missing)
        if key == "decode_1" and extra_bmm:
            names.append("odml.runtime_bmm")
        for name in names:
            template = retrofit.make_op(model, op.STABLEHLO_COMPOSITE, [], [])
            graph.operators.append(retrofit.composite_op(model, template, name, 0, {}, [], []))
        model.signatureDefs.append(fb.SignatureDefT(signatureKey=key, subgraphIndex=len(model.subgraphs)))
        model.subgraphs.append(graph)
    return retrofit.pack_model(model)


@pytest.fixture
def fused(tmp_path, monkeypatch):
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    base = tmp_path / "model_int8.litertlm"
    metadata = LlmMetadata(max_num_tokens=1543, jinja_prompt_template="final template")
    metadata.start_token.token_ids.ids.append(7)
    metadata.stop_tokens.add().token_ids.ids.append(8)
    metadata.sampler_params.k = 23
    metadata.channels.add(channel_name="thought")
    write_old(base, [(T.LlmMetadataProto, None, metadata.SerializeToString())])
    checkpoint = tmp_path / "snapshots" / ("f" * 40)
    checkpoint.mkdir(parents=True)
    cfg = {"model_type": "qwen3", "num_hidden_layers": 2}
    (checkpoint / "config.json").write_text(json.dumps(cfg))
    report = dict(output_dir=str(tmp_path), bundle=str(base), recipe="int8", status="converted_pass",
                  bundle_sha256=gpu_form.sha256(base), decisions={"task": "text", "model_type": "qwen3"})
    handoff = dict(checkpoint=str(checkpoint), model_type="qwen3", layers=2, plain_sha256=report["bundle_sha256"],
                   recipe={"id": "int8", "value": "dynamic_wi8_afp32", "sha256": "a" * 64})
    folder = tmp_path / "gpu_form_fused"
    folder.mkdir()
    destination = folder / "model_int8_fused.litertlm"
    destination.write_bytes(b"stale")
    verify = Mock(return_value=("same\nreply", None))
    monkeypatch.setattr(gpu_form, "run_verifier", verify)
    return SimpleNamespace(base=base, out=tmp_path, metadata=metadata, cfg=cfg, checkpoint=checkpoint,
                           report=report, handoff=handoff, folder=folder, destination=destination, verify=verify)


@pytest.fixture
def fused_cpu_candidate(fused, monkeypatch):
    def export(python, options, work, *, int4, timeout):
        write_old(work / "model.litertlm", [
            (T.LlmMetadataProto, None, fused.metadata.SerializeToString()),
            (T.TFLiteModel, "tf_lite_prefill_decode", fused_graph()),
        ])
        return {"quantization_recipe_sha256": fused.handoff["recipe"]["sha256"]}

    monkeypatch.setattr(gpu_form, "runtime_api_version", lambda: "v")
    monkeypatch.setattr(gpu_form, "run_fused_export", export)


@pytest.mark.parametrize(("case", "reason", "matches"), [
    ("ok", None, 8),
    ("metadata", "metadata", 0),
    ("composite", "prefill_1024", 0),
    ("runtime_bmm", "decode_1", 0),
    ("signature", "prefill_1024", 0),
    ("blank", "7/8", 7),
    ("unequal", "7/8", 7),
    ("timeout", "timed out", 0),
    ("failed", "export failed", 0),
])
def test_fused_gates_and_publication(fused, monkeypatch, case, reason, matches):
    def export(python, options, work, *, int4, timeout):
        assert python == "/configured/fused-python"
        assert not int4
        assert options["model"] == str(fused.checkpoint)
        assert options["prefill_lengths"] == [128, 1024]
        assert options["cache_length"] == 32768
        for flag in ("enable_gpu_dynamic_cache", "apply_gpu_composites", "use_bool_mask", "fuse_qkv",
                     "fuse_gate_up", "use_swiglu_composite", "use_rope_composite", "use_sdpa_composite",
                     "use_qkv_norm_rope_composite", "bundle_litert_lm"):
            assert options[flag] is True
        assert options["quantization_recipe"] == "dynamic_wi8_afp32"
        assert options["llm_metadata_max_num_tokens_override"] == 1543
        override = Path(options["litert_lm_llm_metadata_override"])
        assert override.suffix == ".pb" and override.parent == work
        metadata = fused.metadata.FromString(override.read_bytes())
        assert metadata == fused.metadata
        if case == "metadata":
            metadata.stop_tokens[0].token_ids.ids[0] = 9
        elif case == "timeout":
            raise subprocess.TimeoutExpired([python], 1800)
        elif case == "failed":
            raise ValueError("export failed")
        graph = fused_graph(missing="odml.sdpa_transposed" if case == "composite" else None,
                            extra_bmm=case == "runtime_bmm",
                            omit="prefill_1024" if case == "signature" else None)
        write_old(Path(options["output_dir"]) / "model.litertlm", [
            (T.LlmMetadataProto, None, metadata.SerializeToString()),
            (T.TFLiteModel, "unrelated", b"not a FlatBuffer"),
            (T.TFLiteModel, "tf_lite_prefill_decode", graph),
        ])
        return {"commit": "f" * 40, "version": "0.12.0",
                "quantization_recipe_sha256": fused.handoff["recipe"]["sha256"]}

    monkeypatch.setattr(gpu_form, "run_fused_export", export)
    if case in ("blank", "unequal"):
        first = " \n" if case == "blank" else "same\nreply"
        second = " \n" if case == "blank" else "same\nreply "
        fused.verify.side_effect = [(first, None)] + [("same\nreply", None)] * 7 + [
            (second, None)] + [("same\nreply", None)] * 7 + (
                [(" \n", None)] * 2 if case == "blank" else [])

    result = gpu_form.make_fused_gpu_form(fused.base, fused.out, fused.report, fused.handoff,
                                         "/configured/fused-python")

    assert json.loads((fused.folder / "gpu_form.json").read_text()) == result
    assert result["cpu_answers"]["equal"] == matches
    assert result["base_sha256"] == fused.report["bundle_sha256"]
    if case == "blank":
        assert result["cpu_answers"]["retried"] == [QUESTIONS[0][0]]
        assert result["cpu_answers"]["retry_max_new_tokens"] == 1712
        assert fused.verify.call_count == 18
    if reason:
        assert result["status"] == "failed" and reason in result["reason"]
        assert result["file"] is None and not fused.destination.exists()
        if not matches:
            fused.verify.assert_not_called()
    else:
        assert result["status"] == "made"
        assert result["file"] == fused.destination.name and result["dir"] == fused.folder.name
        assert result["sha256"] == gpu_form.sha256(fused.destination)
        assert result["tool"]["commit"] == "f" * 40
        assert result["composites"]["prefill_128"]["odml.sdpa_transposed"] == 2
        assert result["composites"]["prefill_1024"]["odml.qkv_norm_rope"] == 2
        assert [call.args[2] for call in fused.verify.call_args_list] == [q + SUFFIX for _, q, _ in QUESTIONS] * 2
        assert all(call.args[3] == 512 and call.kwargs == {"backend": "cpu", "max_output_tokens": 512}
                   for call in fused.verify.call_args_list)


@pytest.mark.parametrize(("flags", "model_type", "reason"), [
    (["--check"], "qwen3", "--check"),
    (["--no-gate"], "qwen3", "--no-gate"),
    (["--smoke"], "qwen3", "--smoke"),
    (["--curated"], "qwen3", "--curated"),
    (["--task", "vlm"], "qwen3", "task vlm"),
    (["--recipe", "int8-wo"], "qwen3", "recipe int8-wo"),
    ([], "qwen3_5", "qwen3_5"),
    ([], "Qwen3", "Qwen3"),
    ([], "qwen3", "GPU_FORM_FUSED_PY"),
])
def test_fused_skips_and_removes_stale_file(fused, monkeypatch, flags, model_type, reason):
    parser = SimpleNamespace(model="org/model", task="text", recipe="int8", gpu_form="retrofit+fused", max_minutes=None)
    for i, flag in enumerate(flags):
        if flag in ("--task", "--recipe"):
            setattr(parser, flag[2:], flags[i + 1])
        elif flag.startswith("--"):
            setattr(parser, flag[2:].replace("-", "_"), True)
    fused.report["decisions"].update(task=parser.task, model_type=model_type)
    (fused.folder / "gpu_form.json").write_text('{"status":"made"}')
    monkeypatch.delenv("GPU_FORM_FUSED_PY", raising=False)
    export = Mock()
    monkeypatch.setattr(gpu_form, "make_fused_gpu_form", export)
    monkeypatch.setattr(gpu_form, "make_gpu_form", Mock(return_value={"status": "made"}))

    def wait(timeout):
        assert not fused.folder.exists()
        convert.write_report(fused.report)
        return 0

    monkeypatch.setattr(convert.subprocess, "Popen", Mock(return_value=SimpleNamespace(wait=wait)))
    assert convert.run_capped(parser, fused.out, bundle_stem=fused.base.stem) == 0

    result = json.loads((fused.out / "convert_report.json").read_text())["gpu_form_fused"]
    assert result["status"] in ("skipped", "not_applicable") and reason in result["reason"]
    assert not fused.destination.exists()
    export.assert_not_called()


@pytest.mark.parametrize("kind", ["int4", "finer-int8", "adapter"])
def test_fused_child_hands_off_verified_source_and_winning_recipe(conversion, cv, tmp_path, monkeypatch, kind):
    work = tmp_path / "private"
    work.mkdir()
    monkeypatch.setenv(cv.CAPPED_CHILD_ENV, "b" * 32)
    monkeypatch.setenv("HF_TO_LITERTLM_FUSED_WORK", str(work))
    monkeypatch.setenv("GPU_FORM_FUSED_PY", "/configured/fused-python")
    conversion.cfg.update(model_type="qwen3", num_hidden_layers=2)
    (tmp_path / "config.json").write_text(json.dumps(conversion.cfg))
    source = tmp_path
    flags = ["--gpu-form", "retrofit+fused"]
    recipe = "int8"
    if kind == "int4":
        recipe = "int4"
        flags += ["--recipe", recipe]
        monkeypatch.setattr(cv, "install_int4_scale_floor", Mock())
        monkeypatch.setattr(cv, "recipe_sha256", lambda path: gpu_form.sha256(Path(path)))
    elif kind == "finer-int8":
        conversion.gates.extend([5, 8])
        monkeypatch.setattr(cv, "measure_finer_int8", lambda args, report, *a: (
            report["finer_int8"].update(picked=["layer"]) or {"layer": ["down_proj"]}))
    else:
        base = dict(conversion.cfg)
        conversion.cfg["model_type"] = "not-the-base"
        conversion.info.siblings = [SimpleNamespace(rfilename=file)
                                    for file in ("adapter_config.json", "adapter_model.safetensors")]

        def vet(report, *_args, **_kwargs):
            report["decisions"].update(model_type="qwen3", adapter_base="org/base")
            return "org/base", conversion.info, base, None

        def merge(report, model, base_id, out, sha, base_sha):
            assert (base_id, base_sha) == ("org/base", conversion.info.sha)
            dest = out / "merged"
            dest.mkdir()
            (dest / "config.json").write_text(json.dumps(base))
            return dest

        monkeypatch.setattr(cv, "vet_adapter_base", vet)
        monkeypatch.setattr(cv, "download_and_merge_adapter", merge)

    report = json.loads(conversion.run(*flags))
    handoff = json.loads((work / "handoff.json").read_text())

    assert report["status"] == "converted_pass"
    assert Path(report["lock"]).is_file()
    assert "gpu_form" not in report and "gpu_form_fused" not in report
    assert handoff["plain_sha256"] == report["bundle_sha256"] == gpu_form.sha256(Path(report["bundle"]))
    assert handoff["model_type"] == "qwen3" and handoff["layers"] == 2
    checkpoint = Path(handoff["checkpoint"])
    assert checkpoint == source if kind != "adapter" else checkpoint.is_relative_to(work)
    assert (checkpoint / "config.json").is_file()
    assert handoff["recipe"]["id"] == recipe
    value = handoff["recipe"]["value"]
    if kind == "adapter":
        assert value == cv.RECIPES["int8"]
    else:
        assert Path(value).is_relative_to(work)
        assert handoff["recipe"]["sha256"] == gpu_form.sha256(Path(value))
        if kind == "int4":
            assert Path(value).read_bytes() == Path(cv.RECIPES["int4"]).read_bytes()
            lock = json.loads(Path(report["lock"]).read_text())
            assert handoff["recipe"]["sha256"] == lock["recipe"]["quantization_recipe_sha256"]
        else:
            assert json.loads(Path(value).read_text()) == {"layer": ["down_proj"]}
            assert Path(report["bundle"]).read_bytes() == b"rebuilt"


@pytest.mark.parametrize(("minutes", "error"), [(None, None), (2, "failure"), (None, "timeout")])
def test_combined_parent_preserves_pass_and_records_both_siblings(fused, monkeypatch, minutes, error):
    args = SimpleNamespace(model="org/model", recipe="int8", task="text", gpu_form="retrofit+fused",
                           max_minutes=minutes)
    monkeypatch.setenv("GPU_FORM_FUSED_PY", "/configured/fused-python")
    order = []
    retrofit_result = dict(status="made", dir="gpu_form", file="model_int8_composites.litertlm", sha256="retrofit",
                           base_sha256=fused.report["bundle_sha256"])
    fused_result = dict(status="made", dir="gpu_form_fused", file=fused.destination.name, sha256="fused",
                        base_sha256=fused.report["bundle_sha256"])

    def start(*_args, env, **_kwargs):
        work = Path(env["HF_TO_LITERTLM_FUSED_WORK"])
        assert work.stat().st_mode & 0o077 == 0

        def wait(timeout):
            assert timeout == (minutes * 60 if minutes else None)
            convert.write_report(fused.report)
            (work / "handoff.json").write_text(json.dumps(fused.handoff))
            order.append("plain")
            return 0

        order.append(work)
        return SimpleNamespace(wait=wait)

    def retrofit_sibling(*_args):
        assert order[1:] == ["plain"]
        order.append("retrofit")
        return retrofit_result

    def fused_sibling(bundle, out, report, handoff, python):
        assert order[1:] == ["plain", "retrofit"]
        assert not fused.destination.exists()
        assert (bundle, out, handoff, python) == (fused.base, fused.out, fused.handoff, "/configured/fused-python")
        assert report["gpu_form"] == retrofit_result
        if error == "timeout":
            raise subprocess.TimeoutExpired([python], 900)
        if error:
            raise RuntimeError("fused export failure")
        return fused_result

    monkeypatch.setattr(convert.subprocess, "Popen", start)
    monkeypatch.setattr(gpu_form, "make_gpu_form", retrofit_sibling)
    monkeypatch.setattr(gpu_form, "make_fused_gpu_form", fused_sibling)
    assert convert.run_capped(args, fused.out, bundle_stem=fused.base.stem) == 0
    assert not order[0].exists()
    report = json.loads((fused.out / "convert_report.json").read_text())
    assert report["status"] == "converted_pass" and report["gpu_form"] == retrofit_result
    if error:
        assert report["gpu_form_fused"]["status"] == "failed"
        assert ("timed out" if error == "timeout" else "failure") in report["gpu_form_fused"]["reason"]
        assert not fused.destination.exists()
    else:
        assert report["gpu_form_fused"] == fused_result


def test_fused_export_timeout_kills_its_process_group(tmp_path, monkeypatch):
    child = Mock(pid=321)
    child.wait.side_effect = [subprocess.TimeoutExpired("export", 900), -9]
    popen = Mock(return_value=child)
    kill = Mock()
    monkeypatch.setattr(gpu_form.subprocess, "Popen", popen)
    monkeypatch.setattr(gpu_form.os, "killpg", kill)
    with pytest.raises(subprocess.TimeoutExpired):
        gpu_form.run_fused_export("/explicit/python", {"quantization_recipe": "int4.json"}, tmp_path, int4=True)
    assert popen.call_args.args[0][0] == "/explicit/python"
    assert popen.call_args.kwargs["start_new_session"]
    assert child.wait.call_args_list[0].kwargs == {"timeout": 900}
    assert child.wait.call_count == 2
    kill.assert_called_once_with(321, gpu_form.signal.SIGKILL)
    assert json.loads((tmp_path / "export.json").read_text())["int4"] is True


@pytest.mark.parametrize(("params", "expected"), [
    ({"params": 0.6e9}, 1800),
    ({"params": 1.7e9}, 3060),
    ({"params": 4e9}, 7200),
    ({"params": 10e9}, 14400),
    ({}, 1800),
    ({"params": 0}, 1800),
    ({"params": "large"}, 1800),
    ({"params": -1}, 1800),
    ({"params": None}, 1800),
    ({"params": float("nan")}, 1800),
    ({"params": float("inf")}, 1800),
])
def test_fused_export_scaled_timeout(fused, monkeypatch, params, expected):
    fused.report["decisions"].update(params)
    child = Mock(pid=321)
    child.wait.side_effect = [subprocess.TimeoutExpired("export", expected), -9]
    monkeypatch.setattr(gpu_form.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(gpu_form.os, "killpg", Mock())

    result = gpu_form.make_fused_gpu_form(fused.base, fused.out, fused.report, fused.handoff, "python")

    assert child.wait.call_args_list[0].kwargs == {"timeout": expected}
    assert result["status"] == "failed" and "timed out" in result["reason"]
    assert result["tool"]["timeout_seconds"] == expected
    assert json.loads((fused.folder / "gpu_form.json").read_text()) == result


def test_fused_export_report_cannot_replace_applied_timeout(fused, monkeypatch):
    fused.report["decisions"]["params"] = 4e9

    def export(python, options, work, *, int4, timeout):
        assert timeout == 7200
        (work / "exporter.json").write_text(json.dumps({"timeout_seconds": 99}))
        return {"timeout_seconds": 99}

    monkeypatch.setattr(gpu_form, "run_fused_export", export)

    result = gpu_form.make_fused_gpu_form(fused.base, fused.out, fused.report, fused.handoff, "python")

    assert result["tool"]["timeout_seconds"] == 7200
    assert json.loads((fused.folder / "gpu_form.json").read_text())["tool"]["timeout_seconds"] == 7200


def test_fused_timeout_bool_and_boundaries():
    assert gpu_form.fused_timeout_seconds(True) == 1800
    assert gpu_form.fused_timeout_seconds(1e9) == 1800
    assert gpu_form.fused_timeout_seconds(8e9) == 14400


def test_fused_ignores_valid_gate_answers(fused, fused_cpu_candidate, no_gate_file_reads):
    version = "v"
    sha = fused.report["bundle_sha256"]
    rows = [dict(label=label, question=q, prompt=q + SUFFIX, raw="answer", retried=False)
            for label, q, _ in QUESTIONS]
    gate = dict(questions=rows, backend="cpu", top_k=1, max_new_tokens=512,
                bundle_sha256=sha, litert_lm=version)
    fused.report["gate"] = gate
    (fused.out / "gate.json").write_text(json.dumps(gate))

    result = gpu_form.make_fused_gpu_form(fused.base, fused.out, fused.report, fused.handoff, "python")

    assert result["status"] == "made", result
    assert result["cpu_answers"]["plain_source"] == "fresh"
    assert result["cpu_answers"]["equal"] == 8
    calls = fused.verify.call_args_list
    assert [call.args[1] for call in calls[:8]] == [fused.base] * 8
    assert [call.args[1].name for call in calls[8:]] == ["model.litertlm"] * 8
    assert [call.args[2:] for call in calls] == [(q + SUFFIX, 512) for _, q, _ in QUESTIONS] * 2
    assert all(call.kwargs == {"backend": "cpu", "max_output_tokens": 512} for call in calls)


def test_combined_early_exit_retires_stale_gpu_entries(fused, monkeypatch):
    args = SimpleNamespace(model="org/model", recipe="int8", gpu_form="retrofit+fused", max_minutes=1)
    retrofit_dir = fused.out / "gpu_form"
    retrofit_dir.mkdir()
    retrofit_file = retrofit_dir / "model_int8_composites.litertlm"
    retrofit_file.touch()
    previous = dict(fused.report, gpu_form=dict(status="made", file=retrofit_file.name, dir=retrofit_dir.name),
                    gpu_form_fused=dict(status="made", file=fused.destination.name, dir=fused.folder.name))
    convert.write_report(previous)
    child = Mock()
    child.wait.return_value = 2
    monkeypatch.setattr(convert.subprocess, "Popen", Mock(return_value=child))

    assert convert.run_capped(args, fused.out, bundle_stem=fused.base.stem) == 2

    assert not retrofit_file.exists() and not fused.destination.exists()
    report = json.loads((fused.out / "convert_report.json").read_text())
    for key in ("gpu_form", "gpu_form_fused"):
        assert report[key]["status"] != "made"
        assert "did not publish a report" in report[key]["reason"]
        assert not report[key].get("file")
    assert {k: v for k, v in report.items() if k not in ("gpu_form", "gpu_form_fused")} == fused.report


def test_combined_finer_publication_timeout_records_fused_skip(fused, monkeypatch):
    args = SimpleNamespace(model="org/model", recipe="int8", gpu_form="retrofit+fused", max_minutes=1)
    previous = dict(fused.report, gpu_form_fused=dict(status="made", file=fused.destination.name))
    convert.write_report(previous)

    def start(*_args, env, **_kwargs):
        private = fused.out / f".finer-{env[convert.CAPPED_CHILD_ENV]}-retry"
        private.mkdir()
        (private / "convert_report.json").write_text(json.dumps(previous))
        (private / "publish.json").touch()
        child = Mock()
        child.wait.side_effect = [subprocess.TimeoutExpired("convert", 60), -9]
        return child

    monkeypatch.setattr(convert.subprocess, "Popen", start)
    monkeypatch.setattr(convert.os, "killpg", Mock())

    assert convert.run_capped(args, fused.out, bundle_stem=fused.base.stem) == 3

    assert not fused.destination.exists()
    result = json.loads((fused.out / "convert_report.json").read_text())["gpu_form_fused"]
    assert result["status"] != "made" and not result.get("file")
    assert "timeout" in result["reason"] and "finer int8" in result["reason"]


@pytest.mark.parametrize("mismatch", [False, True])
def test_fused_named_recipe_digest_from_exporter(fused, monkeypatch, mismatch):
    from litert_quantizer import recipe as recipe_lib
    from litert_torch.generative.export_hf import export as export_module
    import quant_recipes

    name = fused.handoff["recipe"]["value"]
    monkeypatch.setattr(recipe_lib, name, lambda: {"bits": 8})
    plain_digest = convert.recipe_sha256(name)
    fused.handoff["recipe"]["sha256"] = plain_digest
    if mismatch:
        monkeypatch.setattr(recipe_lib, name, lambda: {"bits": 4})
    exporter_digest = convert.recipe_sha256(name)
    monkeypatch.setattr(quant_recipes, "legacy_quantization", contextlib.nullcontext)
    dist = Mock(version="0.12.0")
    dist.read_text.return_value = json.dumps({"vcs_info": {"commit_id": "a" * 40}})
    monkeypatch.setattr(gpu_form.package_metadata, "distribution", Mock(return_value=dist))
    monkeypatch.setattr(gpu_form, "runtime_api_version", lambda: "0.20.1")

    def export(**options):
        write_old(Path(options["output_dir"]) / "model.litertlm", [
            (T.LlmMetadataProto, None, fused.metadata.SerializeToString()),
            (T.TFLiteModel, "tf_lite_prefill_decode", fused_graph()),
        ])

    monkeypatch.setattr(export_module, "export", export)

    def run_export(python, options, work, *, int4, timeout):
        request = work / "export.json"
        request.write_text(json.dumps({"options": options, "int4": int4}))
        gpu_form.export_fused_child(request)
        return json.loads((work / "exporter.json").read_text())

    monkeypatch.setattr(gpu_form, "run_fused_export", run_export)
    result = gpu_form.make_fused_gpu_form(fused.base, fused.out, fused.report, fused.handoff, "python")

    assert result["recipe"]["sha256"] == plain_digest
    if mismatch:
        assert result["status"] == "failed" and "recipe SHA-256" in result["reason"]
        assert not fused.destination.exists()
        fused.verify.assert_not_called()
    else:
        assert result["status"] == "made" and fused.destination.exists()
    assert result["tool"]["quantization_recipe_sha256"] == exporter_digest


@pytest.mark.parametrize("case", ["failure", "vlm", "plain_timeout", "unreadable_report", "unreadable_timeout",
                                  "plain_failure", "report_write_failure", "skipped"])
def test_combined_rerun_retires_previous_fused_form(fused, monkeypatch, case):
    args = SimpleNamespace(model="org/model", recipe="int8", task="text", gpu_form="retrofit+fused", max_minutes=1)
    path = fused.out / "convert_report.json"
    monkeypatch.setenv("GPU_FORM_FUSED_PY", "/configured/fused-python")
    monkeypatch.setattr(convert.os, "killpg", Mock())
    monkeypatch.setattr(gpu_form, "make_gpu_form", Mock(return_value={"status": "made"}))
    second = False
    fused_writes = []
    write_report = convert.write_report

    def write(report):
        if "gpu_form_fused" in report:
            fused_writes.append(report["gpu_form_fused"])
            if second and case == "report_write_failure":
                raise OSError("cannot publish fused report")
        write_report(report)

    monkeypatch.setattr(convert, "write_report", write)

    def export(python, options, work, *, int4, timeout):
        if second:
            assert case in ("failure", "report_write_failure")
            if case == "failure":
                raise ValueError("fused export failure")
        write_old(work / "model.litertlm", [
            (T.LlmMetadataProto, None, fused.metadata.SerializeToString()),
            (T.TFLiteModel, "tf_lite_prefill_decode", fused_graph()),
        ])
        return {"quantization_recipe_sha256": fused.handoff["recipe"]["sha256"]}

    def start(*_args, env, **_kwargs):
        if second:
            assert not fused.folder.exists()
            assert not legacy.exists()
            if case != "unreadable_timeout":
                assert "gpu_form_fused" not in json.loads(path.read_text())
        child = Mock()
        if second and case in ("plain_timeout", "unreadable_timeout"):
            child.wait.side_effect = [subprocess.TimeoutExpired("convert", 60), -9]
            return child
        if second and case == "plain_failure":
            child.wait.return_value = 2
            return child
        if second and case == "unreadable_report":
            path.write_text("broken JSON")
        else:
            report = dict(fused.report)
            if second and case == "vlm":
                report.update(bundle=str(fused.out / "model_vlm.litertlm"), decisions={"task": "vlm"})
            convert.write_report(report)
            (Path(env[convert.FUSED_WORK_ENV]) / "handoff.json").write_text(json.dumps(fused.handoff))
        child.wait.return_value = 0
        return child

    monkeypatch.setattr(gpu_form, "run_fused_export", export)
    monkeypatch.setattr(convert.subprocess, "Popen", start)
    assert convert.run_capped(args, fused.out, bundle_stem=fused.base.stem) == 0
    made = json.loads(path.read_text())["gpu_form_fused"]
    assert made["status"] == "made" and made["sha256"] == gpu_form.sha256(fused.destination)
    assert json.loads((fused.folder / "gpu_form.json").read_text()) == made
    assert fused_writes == [made]

    second = True
    (fused.folder / "old_stem_fused.litertlm").touch()
    legacy = fused.out / "old_int4_fused.litertlm"
    legacy.touch()
    if case == "unreadable_timeout":
        path.write_text("broken JSON")
    if case == "skipped":
        monkeypatch.delenv("GPU_FORM_FUSED_PY")
    expected_code = 3 if case in ("plain_timeout", "unreadable_timeout") else 2 if case == "plain_failure" else 0
    assert convert.run_capped(args, fused.out, bundle_stem=fused.base.stem) == expected_code

    assert not list(fused.folder.rglob("*.litertlm")) and not legacy.exists()
    assert len(fused_writes) == 2
    report = json.loads(path.read_text())
    if case == "report_write_failure":
        assert "gpu_form_fused" not in report and not fused.folder.exists()
        return
    result = report["gpu_form_fused"]
    assert result["status"] != "made" and not result.get("file") and not result.get("sha256")
    reason = {"failure": "fused export failure", "vlm": "task vlm", "plain_timeout": "timeout",
              "unreadable_report": "report", "unreadable_timeout": "timeout",
              "plain_failure": "did not publish a report", "skipped": "GPU_FORM_FUSED_PY"}[case]
    assert reason in result["reason"]


def test_fused_int4_handoff_rejects_recipe_changed_since_plain_lock(fused):
    work = fused.out / "handoff"
    work.mkdir()
    recipe = fused.out / "int4.json"
    recipe.write_text('{"bits": 4}')
    lock = {"recipe": {"quantization_recipe_sha256": gpu_form.sha256(recipe)}}
    recipe.write_text('{"bits": 8}')
    report = dict(fused.report, recipe="int4")
    with pytest.raises(ValueError, match="recipe SHA-256"):
        convert.write_fused_handoff(work, report, fused.checkpoint, fused.cfg, str(recipe), lock)
    assert not (work / "handoff.json").exists()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("error_type", [PermissionError, OSError])
@pytest.mark.parametrize("plain_code", [0, 2])
def test_combined_cleanup_failure_preserves_plain_exit(fused, monkeypatch, legacy, error_type, plain_code):
    args = SimpleNamespace(model="org/model", recipe="int8", task="text", gpu_form="retrofit+fused",
                           max_minutes=1)
    stale = fused.destination
    if legacy:
        stale = fused.out / "old_int4_fused.litertlm"
        stale.write_bytes(b"stale")
        unlink = Path.unlink

        def fail_unlink(path, *args, **kwargs):
            if path == stale:
                raise error_type("cannot remove legacy file")
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_unlink)
    else:
        rmtree = shutil.rmtree

        def fail_rmtree(path, *args, **kwargs):
            if Path(path) == fused.folder:
                raise error_type("cannot remove fused directory")
            return rmtree(path, *args, **kwargs)

        monkeypatch.setattr(shutil, "rmtree", fail_rmtree)
    convert.write_report(dict(fused.report, gpu_form_fused={"status": "made", "file": stale.name}))
    monkeypatch.setenv("GPU_FORM_FUSED_PY", "/configured/fused-python")
    export = Mock()
    monkeypatch.setattr(gpu_form, "make_fused_gpu_form", export)
    monkeypatch.setattr(gpu_form, "make_gpu_form", Mock(return_value={"status": "made"}))

    def start(*_args, env, **_kwargs):
        assert convert.FUSED_WORK_ENV not in env
        assert "gpu_form_fused" not in json.loads((fused.out / "convert_report.json").read_text())
        report = dict(fused.report, status="converted_pass" if plain_code == 0 else "refused")
        convert.write_report(report)
        return Mock(wait=Mock(return_value=plain_code))

    child = Mock(side_effect=start)
    monkeypatch.setattr(convert.subprocess, "Popen", child)
    assert convert.run_capped(args, fused.out, bundle_stem=fused.base.stem) == plain_code

    child.assert_called_once()
    export.assert_not_called()
    assert stale.read_bytes() == b"stale"
    report = json.loads((fused.out / "convert_report.json").read_text())
    result = report["gpu_form_fused"]
    assert result["status"] != "made" and not result.get("file") and not result.get("sha256")
    assert str(stale) in result["reason"] and "cannot remove" in result["reason"]
    assert report["status"] == ("converted_pass" if plain_code == 0 else "refused")


def test_combined_report_retirement_failure_preserves_plain_exit(fused, monkeypatch):
    args = SimpleNamespace(model="org/model", recipe="int8", task="text", gpu_form="retrofit+fused",
                           max_minutes=1)
    path = fused.out / "convert_report.json"
    convert.write_report(dict(fused.report, gpu_form_fused={"status": "made", "file": fused.destination.name}))
    monkeypatch.setattr(convert, "write_json", Mock(side_effect=OSError("cannot retire stale report")))
    unlink = Path.unlink

    def fail_unlink(target, *args, **kwargs):
        if target == path:
            raise PermissionError("cannot unlink stale report")
        return unlink(target, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    monkeypatch.setenv("GPU_FORM_FUSED_PY", "/configured/fused-python")
    export = Mock()
    monkeypatch.setattr(gpu_form, "make_fused_gpu_form", export)
    monkeypatch.setattr(gpu_form, "make_gpu_form", Mock(return_value={"status": "made"}))

    def start(*_args, env, **_kwargs):
        assert convert.FUSED_WORK_ENV not in env
        convert.write_report(fused.report)
        return Mock(wait=Mock(return_value=0))

    child = Mock(side_effect=start)
    monkeypatch.setattr(convert.subprocess, "Popen", child)
    assert convert.run_capped(args, fused.out, bundle_stem=fused.base.stem) == 0

    child.assert_called_once()
    export.assert_not_called()
    assert not fused.folder.exists()
    result = json.loads(path.read_text())["gpu_form_fused"]
    assert result["status"] != "made" and "cannot unlink stale report" in result["reason"]


@pytest.mark.parametrize("changed", [False, True])
def test_fused_int4_adapter_handoff_checks_plain_recipe(conversion, cv, tmp_path, monkeypatch, changed):
    work = tmp_path / "private"
    work.mkdir()
    recipe = tmp_path / "int4.json"
    recipe.write_text('{"bits": 4}')
    digest = gpu_form.sha256(recipe)
    monkeypatch.setitem(cv.RECIPES, "int4", str(recipe))
    monkeypatch.setattr(cv, "recipe_sha256", lambda path: gpu_form.sha256(Path(path)))
    monkeypatch.setattr(cv, "install_int4_scale_floor", Mock())
    monkeypatch.setenv(cv.CAPPED_CHILD_ENV, "b" * 32)
    monkeypatch.setenv(cv.FUSED_WORK_ENV, str(work))
    monkeypatch.setenv("GPU_FORM_FUSED_PY", "/configured/fused-python")
    base = {"model_type": "qwen3", "num_hidden_layers": 2}
    conversion.info.siblings = [SimpleNamespace(rfilename=file)
                                for file in ("adapter_config.json", "adapter_model.safetensors")]

    def vet(report, *_args, **_kwargs):
        report["decisions"].update(model_type="qwen3", adapter_base="org/base")
        return "org/base", conversion.info, base, None

    def merge(report, model, base_id, out, sha, base_sha):
        dest = out / "merged"
        dest.mkdir()
        (dest / "config.json").write_text(json.dumps(base))
        return dest

    monkeypatch.setattr(cv, "vet_adapter_base", vet)
    monkeypatch.setattr(cv, "download_and_merge_adapter", merge)
    export = cv.export_bundle

    def export_then_change(**kwargs):
        result = export(**kwargs)
        if changed:
            recipe.write_text('{"bits": 8}')
        return result

    monkeypatch.setattr(cv, "export_bundle", export_then_change)
    report = json.loads(conversion.run("--gpu-form", "retrofit+fused", "--recipe", "int4"))
    handoff = json.loads((work / "handoff.json").read_text())
    assert report["status"] == "converted_pass"
    assert Path(report["lock"]).is_file()
    if changed:
        assert "recipe SHA-256" in handoff["error"]
        assert "recipe" not in handoff
    else:
        assert handoff["recipe"]["sha256"] == digest
        assert gpu_form.sha256(Path(handoff["recipe"]["value"])) == digest


def test_fused_named_recipe_requires_digests(fused, monkeypatch):
    fused.handoff["recipe"].pop("sha256")

    def export(python, options, work, *, int4, timeout):
        write_old(work / "model.litertlm", [
            (T.LlmMetadataProto, None, fused.metadata.SerializeToString()),
            (T.TFLiteModel, "tf_lite_prefill_decode", fused_graph()),
        ])
        return {}

    monkeypatch.setattr(gpu_form, "run_fused_export", export)
    result = gpu_form.make_fused_gpu_form(fused.base, fused.out, fused.report, fused.handoff, "python")
    assert result["status"] == "failed" and "recipe SHA-256" in result["reason"]
    assert not fused.destination.exists()
    fused.verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()


def test_fused_int4_scale_floor_passes_newer_quantizer_keywords(monkeypatch):
    np = pytest.importorskip("numpy")
    calls = []

    def zp_scale(min_value, max_value, num_bits, symmetric, granularity, clipping_values=None, signed=True,
                 centered=False):
        calls.append(centered)
        return np.zeros(2, np.int32), np.array([0.0, 1.0], np.float32)

    uq = SimpleNamespace(tensor_zp_scale_from_min_max=zp_scale, is_blockwise=lambda granularity: True)
    algorithms = SimpleNamespace(uniform_quantize=SimpleNamespace(uniform_quantize_tensor=uq))
    monkeypatch.setitem(sys.modules, "litert_quantizer", SimpleNamespace(algorithms=algorithms))
    monkeypatch.setitem(sys.modules, "litert_quantizer.algorithms", algorithms)
    monkeypatch.setitem(sys.modules, "litert_quantizer.algorithms.uniform_quantize", algorithms.uniform_quantize)
    monkeypatch.setitem(sys.modules, "litert_quantizer.algorithms.uniform_quantize.uniform_quantize_tensor", uq)
    report = {"decisions": {}}

    gpu_form.install_int4_scale_floor(report)
    _, scale = uq.tensor_zp_scale_from_min_max(None, None, 4, True, "block", centered=True)

    assert calls == [True]
    assert scale.tolist() == [2.0 ** -14, 1.0]
    assert report["decisions"]["int4_scale_floor"]["scales"] == 1

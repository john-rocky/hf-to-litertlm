"""Offline checks for the second review of the text-only int8 retry."""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_finer_int8 import MODEL, SHA, QUESTIONS, SUFFIX, PROMPT, cv, sensitivity
import test_int8_review as fixtures
import int8_picked
import source_reference


class RetryTest(unittest.TestCase):
    setUp = fixtures.RetryTest.setUp
    convert = fixtures.RetryTest.convert
    export = fixtures.RetryTest.export
    download = fixtures.RetryTest.download
    source = fixtures.RetryTest.source
    child = fixtures.RetryTest.child
    check_stock = fixtures.RetryTest.check_stock

    def assert_public_stock(self):
        # Inspect live files before any finally/TemporaryDirectory cleanup can run.
        report = int8_picked.read_json(self.out / "convert_report.json")
        self.check_stock(report)
        self.assertEqual(report["bundle_bytes"], len(b"stock"))
        self.assertEqual(report["gate"]["score"], 4)
        self.assertNotIn("finer_int8", report)

    def test_private_export(self):
        def export(**kwargs):
            self.export(**kwargs)
            if len(self.exports) == 2:
                self.assert_public_stock()
                self.assertEqual(Path(kwargs["output_dir"]).parent, self.out)
        with patch.object(cv, "export_bundle", export):
            self.convert()

    def test_private_gate_report(self):
        def echo(bundle, **kwargs):
            if len(self.gates) == 2:
                self.assert_public_stock()
            return self.echo.return_value
        self.echo.side_effect = echo
        self.convert()

    def gated(self, score, loop=False):
        path = self.out / "float.json"
        answers = ["42", "Tokyo", "cold", "7", "merci", "56", "0.9", "blue"]
        cv.write_json(path, dict(dtype="float32", prompts=[
            dict(messages=source_reference.user_message(q + SUFFIX, "string"), decoded_text=a)
            for (_, q, _), a in zip(QUESTIONS, answers, strict=True)]))
        def source(*args, **kwargs):
            result = self.source(*args, **kwargs)
            result["file"] = str(path)
            return result

        def child(cmd, **kwargs):
            proc = self.child(cmd, **kwargs)
            if cmd[1] == str(cv.VERIFY):
                stock = len(self.gates) == 1
                path = Path(cmd[cmd.index("--json") + 1])
                gate = int8_picked.read_json(path)
                gate.update(score=8 if stock else score, degenerate=stock or loop, passed=not (stock or loop))
                for i, row in enumerate(gate["questions"]):
                    row.update(ok=i < gate["score"], degenerate=gate["degenerate"] and i == 0)
                cv.write_json(path, gate)
                proc.returncode = int(not gate["passed"])
            return proc
        with patch.object(cv.subprocess, "run", child), patch.object(cv, "source_reference", source):
            report = self.convert(code=1 if loop else 0)
        self.assertEqual(len(self.gates), 2)
        if not loop:
            return report
        self.check_stock(report)
        self.assertIn(report["failure"]["line"], self.stderr.getvalue())
        return report["finer_int8"]["failure"]["line"]

    def test_clean_six_loses_two_shared_answers(self):
        report = self.gated(6)
        self.assertEqual(report["status"], "converted_pass")
        self.assertEqual(Path(report["bundle"]).read_bytes(), b"rebuilt")
        self.assertEqual(report["gate"]["score"], 6)
        labels = [label for label, _, _ in QUESTIONS[-2:]]
        self.assertEqual(report["finer_int8"]["lost_shared"], labels)
        lines = [line for line in self.stderr.getvalue().splitlines() if any(label in line for label in labels)]
        self.assertEqual(len(lines), 1)
        self.assertIn(", ".join(labels), lines[0])

    def test_degenerate_rebuild_keeps_stock(self):
        self.assertIn("degenerate", self.gated(8, loop=True))

    def no_retry(self, config, task):
        def export(**kwargs):
            self.export(**kwargs)
            return SimpleNamespace(task=task)
        with (patch.object(cv, "hub_text", return_value=json.dumps(config)),
              patch.object(cv, "export_bundle", export)):
            report = self.convert(code=1)
        self.assertEqual(len(self.exports), 1)
        self.assertNotIn("finer_int8", report)
        self.check_stock(report)

    def test_gemma3_image(self):
        from litert_torch.generative.export_hf.export import export
        config = dict(model_type="gemma3", architectures=["Gemma3ForConditionalGeneration"],
                      text_config=dict(model_type="gemma3_text"), vision_config=dict(model_type="siglip_vision_model"))
        cv.write_json(self.out / "config.json", config)
        plan = export(model=str(self.out), dry_run=True)
        self.assertEqual(plan.task, "image_text_to_text")
        self.no_retry(config, plan.task)

    def test_nontext_export_plan(self):
        self.no_retry(dict(model_type="llama"), "image_text_to_text")

    def test_audio_config(self):
        self.no_retry(dict(model_type="llama", audio_config={}), "text_generation")

    def test_no_plan_resolution_for_ineligible_exports(self):
        def child(cmd, **kwargs):
            if cmd[1] == "gate.py":
                return subprocess.CompletedProcess(cmd, 1)
            return self.child(cmd, **kwargs)

        for config, flags in ((dict(model_type="lfm2"), ["--gate-script", "gate.py"]),
                              (dict(model_type="llama", vision_config={}), [])):
            with (self.subTest(config=config), patch.object(cv, "hub_text", return_value=json.dumps(config)),
                  patch.object(cv, "ensure_executor_metadata"), patch.object(cv.subprocess, "run", child),
                  patch("litert_torch.generative.export_hf.export._resolve_plan") as resolve):
                self.exports.clear()
                report = self.convert(*flags, code=1)
                self.assertFalse(report["gate"]["passed"])
                self.assertEqual(self.exports, [cv.RECIPES["int8"]])
                self.assertNotIn("finer_int8", report)
                self.assertEqual(self.timeouts, [])
                resolve.assert_not_called()

    def test_reuses_saved_echo_after_passing_gate(self):
        path = self.out / "source.json"
        def source(args, report, *more, echo_context, **kwargs):
            self.assertTrue(echo_context)
            cv.write_json(path, dict(model=MODEL, revision=SHA, dtype="float32",
                                     prompts=[dict(messages=source_reference.user_message(PROMPT, "string"),
                                                   max_tokens=echo_context, decoded_text="fruit")]))
            result = self.source(args, report)
            result["file"] = str(path)
            return result
        def echo(bundle, *, source_echo, gate_passed):
            self.assertEqual(source_echo(PROMPT), "fruit")
            return dict(self.echo.return_value, **{"pass": gate_passed})
        self.echo.side_effect = echo
        with (patch.object(cv, "source_reference", side_effect=source) as load,
              patch.object(cv, "run_reference", side_effect=AssertionError("second source load"))):
            self.convert()
        self.assertEqual(load.call_count, 1)


class CensusTest(unittest.TestCase):
    def test_softcapped_head_stays_int8(self):
        model = fixtures.tiny()
        emu = sensitivity.Emulation(model)
        weights = []
        for i, (name, layer) in enumerate(emu.metadata.items()):
            scope = "softcap_input;" if name == emu.head else name + ";"
            if name != emu.head:
                layer["regex"] = "^" + scope
            weights.append(dict(kind="FULLY_CONNECTED", subgraph=1, op=i, scope=scope, shape=tuple(layer["shape"])))
        int8_picked.bind_stock_subgraphs(weights, set(), emu.metadata)
        study = sensitivity.Study(sensitivity.Progress(None, {}), model, None, emulation=emu)
        arm = dict(metrics={"choose": {"kl": 1}})
        with patch.object(study, "measure", return_value=arm) as measure:
            ranked = study.scan(arm)
        self.assertEqual(set(ranked), set(emu.layers) - {emu.head})
        self.assertIn(emu.head, study.names)
        for call in measure.call_args_list:
            if call.args[0].startswith("only_float/"):
                self.assertIn(emu.head, call.args[1])


if __name__ == "__main__":
    unittest.main()

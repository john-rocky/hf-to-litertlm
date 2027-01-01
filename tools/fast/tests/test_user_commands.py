"""Check suggested commands and forms that need particular layers."""
import argparse
import json
import shlex
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from fast import forms, model, pick, plans
from fast.errors import Refused
from fast.hf_config import to_config
from tests.original_settings import BASE, OWN
from tests.test_nemotron_experts import EXPERTS, settings


class Commands(unittest.TestCase):
    def setUp(self):
        self.llama = to_config(BASE | dict(model_type="llama", architectures=["LlamaForCausalLM"]), 256)

    def test_gate_needs_a_shared_part(self):
        for gate in ("gate.one_row", "gate.four_rows"):
            with self.subTest(gate=gate), self.assertRaisesRegex(forms.LedgerError, "shared"):
                forms.choose(self.llama, "", 4, switches=[gate])

    def test_missing_recurrent_layers(self):
        for name in ("linear_attention.block", "mamba.step"):
            for place in ("", "prompt:", "decode:"):
                with self.subTest(name=name, place=place), self.assertRaisesRegex(forms.LedgerError, name):
                    form, _ = forms.choose(self.llama, "", 4, switches=[place + name])
                    forms.model_layout(self.llama, form)

    def test_rebuilding_cannot_add_a_shared_part(self):
        c = to_config(BASE | OWN["mixtral"] | dict(model_type="mixtral", architectures=["MixtralForCausalLM"]), 256)
        with self.assertRaisesRegex(forms.LedgerError, "one to four"):
            forms.pack_dense(c, copying=True)

    def test_build_with_dense_part(self):
        c = to_config(settings("ME") | EXPERTS, 256)
        with self.assertRaises(forms.LedgerError) as refusal:
            forms.pack_dense(c, copying=True)
        words = shlex.split(str(refusal.exception).split("Run uv run fast.py ")[1].rstrip("."))
        parser = argparse.ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        args = parser.parse_args(words)
        self.assertIn(args.bits, (4, 8))
        self.assertEqual(args.form, ["experts.with_dense"])

    def test_copied_experts_without_a_known_table_layout(self):
        c = to_config(BASE | OWN["minicpm5_moe"] | dict(model_type="minicpm5_moe", architectures=["MiniCPM5MoeForCausalLM"]), 256)
        with self.assertRaisesRegex(forms.LedgerError, "model MODEL NEW .*--bits"):
            forms.pack_dense(replace(c, mixture=None), copying=True)

    def test_no_winner_still_writes_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            args = SimpleNamespace(json=str(path))
            self.assertEqual(pick.finish(args, None, []), 0)
            report = json.loads(path.read_text())
            self.assertFalse(report["changed"])
            self.assertEqual(report["exit"], 0)
            self.assertTrue(report["why_not"])
            self.assertNotIn("output", report)

    def test_rebuild_advice_for_limited_picture_forms(self):
        for name in ("picture_table.cpu", "picture_tiles.tiny", "picture_tiles.small", "picture_numbers.half_accum"):
            with self.subTest(name=name), self.assertRaisesRegex(Refused, "Pixtral.*Qwen"):
                plans.plan_for("old.litertlm", [name])

    def test_bailing_copy_does_not_send_the_reader_to_a_trained_draft(self):
        from fast.check_draft_source import check_ports
        from fast.container import Container
        from tests.test_original import run_model, write_original

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.litertlm"
            source = write_original(Path(folder), "bailing_hybrid")
            code, said = run_model(source, path, "--bits", 4, "--threads", 1, "--context", 128, "--prompt-lengths", 16)
            self.assertEqual(code, 0, said)
            for name in ("copy", "dflash"):
                with self.subTest(name=name), self.assertRaisesRegex(Refused, "Bailing.*without drafts"):
                    check_ports(Container(path), name)

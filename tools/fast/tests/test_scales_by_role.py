"""Write and read small models with exceptions to the default scale size."""
import json
import re
import shlex
from unittest import mock

import numpy as np

from test_command_forms import cli
from test_expert_weights import checkpoint as expert_checkpoint
from test_layers_from import small
from test_nemotron import checkpoint as nemotron_checkpoint
from test_original import Folder, tensors, write_original

from fast import layers_from, model, model_rounding, text_inputs
from fast.container import Container
from fast.find_model import Source
from fast.read_lm import read


class ScalesByRole(Folder):
    def setUp(self):
        super().setUp()
        self.flags = "--no-test", "--no-gpu", "--threads", 1
        self.enterContext(mock.patch.multiple(model, LENGTHS=(16,), check_template=lambda *args, **more: ("checked", True, None)))
        self.enterContext(mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4))
        self.enterContext(mock.patch.object(text_inputs, "read_talks", return_value=[["a question", "an answer"]] * 8))

        def tokens(folder, config, template, talks):
            return [[ord(ch) % 128 for ch in talk] for talk in talks]

        for module in (model_rounding, layers_from):
            self.enterContext(mock.patch.object(module, "tokens_of", tokens))

    def write(self, rounding, scales, *options, context=128):
        path = self.folder / f"{rounding}-{len(list(self.folder.glob('*.litertlm')))}.litertlm"
        return path, cli("model", self.folder, path, "--bits", 4, "--context", context, "--rounding", rounding,
                         "--scales", scales, *self.flags, *options)

    def scales(self, path, expected):
        matrices = read(path).matrices
        for role, (block, count) in expected.items():
            with self.subTest(matrix=role):
                matrix = matrices[role]
                # LiteRT stores a single block per row as a row scale.
                stored = block if count > 1 else 0
                self.assertEqual((matrix.bits, matrix.block, matrix.scale_bits), (4, stored, 16 if stored else 32))
                self.assertEqual(len(matrix.scales(0, matrix.shape[0])), matrix.shape[0] * count * matrix.scale_bits // 8)

    def test_joined_attention_and_feed_forward(self):
        random = np.random.default_rng(42)
        weights = {name: random.normal(1 if x.ndim == 1 else 0, .1, (128,) * x.ndim).astype("<f4")
                   for name, x in tensors("llama").items() if not name.startswith(("model.layers.1.", "model.layers.2.", "model.layers.3."))}
        write_original(self.folder, "llama", weights, num_hidden_layers=1, hidden_size=128, intermediate_size=128,
                       num_attention_heads=1, num_key_value_heads=1)
        path, told = self.write("plain", "128,k:32,v:32,up:32,down:64", "--table", 4, "--output-scales", 64, context=132)
        self.scales(path, dict.fromkeys(("0.q", "0.k", "0.v", "0.gate", "0.up"), (32, 4)) |
                    {"0.o": (128, 1), "0.down": (64, 2), "head": (64, 2), "embed": (64, 2)})
        self.assertRegex(told, r"rounding[^\n]*q, k, v, gate, up")
        path, told = self.write("text", "row,down:32,v:64", context=132)
        self.scales(path, dict.fromkeys(("0.q", "0.k", "0.v"), (64, 2)) |
                    {"0.o": (0, 1), "0.gate": (0, 1), "0.up": (0, 1), "0.down": (32, 4)})
        self.assertRegex(told, r"rounding[^\n]*q, k, v: 64")

    def test_expert_banks(self):
        expert_checkpoint(self.folder, f=64)
        for rounding, option, block in (("plain", "32,expert_up:64", 64), ("text", "fit,expert_down:32", 32)):
            with self.subTest(rounding=rounding):
                path, told = self.write(rounding, option)
                self.scales(path, {"0.gate": (32, 2), "0.up": (32, 2), "0.down": (32, 3)})
                matrices = read(path).matrices
                for role in ("gate", "up", "down"):
                    matrix = matrices[f"0.expert_{role}_scales"]
                    count = 64 // block
                    self.assertEqual((matrix.bits, matrix.shape[1]), (16, count))
                    self.assertEqual(len(matrix.codes(0, matrix.shape[0])), 2 * count * matrix.shape[0])
                self.assertRegex(told, r"rounding[^\n]*expert_gate, expert_up, expert_down")

    def test_recurrent(self):
        write_original(self.folder, "qwen3_5_text")
        for rounding, option, block in (("plain", "64,z:32", 32), ("text", "32,z:row", 0)):
            with self.subTest(rounding=rounding):
                path, told = self.write(rounding, option)
                self.scales(path, dict.fromkeys(("0.channels", "0.z"), (block, 64 // (block or 64))))
                self.assertRegex(told, r"rounding[^\n]*channels, z")

    def test_feed_forward_without_a_gate(self):
        nemotron_checkpoint(self.folder, "M-*")
        for rounding, option, block in (("plain", "64,up:32,dt:32", 32), ("text", "32,up:row,dt:row", 0)):
            with self.subTest(rounding=rounding):
                path, told = self.write(rounding, option)
                self.scales(path, dict.fromkeys(("0.channels", "0.z", "0.dt", "1.up"), (block, 64 // (block or 64))) |
                            {"1.down": (32, 3)})
                self.assertRegex(told, r"rounding[^\n]*channels, z, dt")
                self.assertNotIn("1.gate", read(path).matrices)

    def test_refusals_precede_checkpoint_reads(self):
        small(self.folder)
        output, report = self.folder / "wrong.litertlm", self.folder / "wrong.json"
        cases = (
            (4, "plain", "32,missing:32", r"'missing' is unknown.*down, gate, k, o, q, up, v"),
            (4, "plain", "32,head:32", r"--output-scales.*head"),
            (4, "plain", "32,embed:32", r"--output-scales.*embed"),
            (4, "plain", "32,q:32,k:64", r"q, k, v share one matrix"),
            (4, "plain", "32,gate:32,up:64", r"gate, up share one matrix"),
            (4, "plain", "32,o:32,o:32", r"'o' only once"),
            (4, "plain", "32,down:64", r"down:64 does not divide.*96"),
            (4, "plain", "spread,down:32", r"first word of --scales.*'spread'"),
            (4, "plain", "256", r"first word of --scales.*'256'"),
            (4, "plain", "32,down:16", r"Use 128, 64, 32 or row.*'down:16'"),
            (4, "plain", "32,down", r"Give each --scales exception as ROLE:N"),
            (8, "plain", "32,o:32", r"exceptions require --bits 4"),
            (4, "plain", "32,o:row", r"o:row requires --rounding text"),
            (4, "plain", "row,o:32", r"--scales row requires --rounding text"),
        )
        with mock.patch.object(Source, "get_weights", side_effect=AssertionError("weights fetched")), \
                mock.patch.object(model.read_hf, "read_model", side_effect=AssertionError("checkpoint read")):
            for bits, rounding, option, message in cases:
                with self.subTest(option=option):
                    told = cli("model", self.folder, output, "--bits", bits, "--rounding", rounding,
                               "--scales", option, "--json", report, *self.flags, code=2)
                    refusal = json.loads(report.read_text())
                    self.assertEqual(refusal["exit"], 2)
                    self.assertEqual(told.splitlines()[-1], refusal["why_not"])
                    self.assertRegex(refusal["why_not"], message + r".*\.$")
                    self.assertFalse(output.exists())
                    report.unlink()

    def test_mixed_matches_spelled_out(self):
        small(self.folder)
        a, _ = self.write("text", "mixed")
        b, _ = self.write("text", "row,gate:32,up:32")
        old, new = Container(a), Container(b)
        self.assertEqual(old.system["made_with"].replace("--scales mixed", "--scales row,gate:32,up:32"), new.system["made_with"])
        self.assertEqual(old.system | {"made_with": new.system["made_with"]}, new.system)
        self.assertEqual([(s.kind, s.items, bytes(old.data(s))) for s in old.sections],
                         [(s.kind, s.items, bytes(new.data(s))) for s in new.sections])

    def test_replay_and_reuse_with_spread(self):
        small(self.folder)
        option, report = "row,down:32", self.folder / "report.json"
        a, _ = self.write("text", option, "--spread", "--output-scales", 64, "--json", report)
        self.assertEqual(json.loads(report.read_text())["scales"], option)
        self.scales(a, {"0.q": (0, 1), "0.down": (32, 3), "head": (64, 1), "embed": (64, 1)})
        note = Container(a).system["made_with"]
        command, *words = shlex.split(re.sub(r" \([^)]*\)", "", note))
        self.assertEqual(words[words.index("--scales") + 1], option)
        b = self.folder / "replayed.litertlm"
        cli(command, self.folder, b, *words, *self.flags)
        self.assertTrue(a.read_bytes() == b.read_bytes())
        c, told = self.write("text", option, "--spread", "--output-scales", 64, "--layers-from", a)
        self.assertIn("matrices taken from", told)
        self.assertTrue(a.read_bytes() == c.read_bytes())

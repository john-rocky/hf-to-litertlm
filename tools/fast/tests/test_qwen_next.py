"""Exercise both checkpoint layouts and compare every position with the author's equations."""
import json
import subprocess
import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import decoder, delta_block, model, read_hf, read_lm
from fast.check_agreement import next_scores
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.errors import Differs, Refused
from fast.prove_new import ExpertWeights, prove_graph
from tests import qwen_next_plain, router_files
from tests.test_expert_weights import ROOT
from tests.test_original import BASE, FEED, OWN, Folder, run_model, tensors

KIND = "qwen3_next"
SETTINGS = BASE | OWN[KIND] | dict(model_type=KIND, architectures=["Qwen3NextForCausalLM"], vocab_size=259)


def cli(*args):
    return subprocess.run([sys.executable, "-s", "-B", "fast.py", *map(str, args)], cwd=ROOT, text=True, capture_output=True, timeout=360)


def fixture(folder, mixed=False):
    settings = dict(SETTINGS)
    data = tensors(KIND)
    rng = np.random.default_rng(42)
    for name in data:
        if name.endswith("norm.weight") and "linear_attn" not in name:
            data[name] -= 1
        if name.endswith("dt_bias"):
            data[name] -= 4
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        data[name] = rng.normal(0, .1, (259, 64)).astype("f4")
    if mixed:
        settings.update(decoder_sparse_step=2, mlp_only_layers=[3], norm_topk_prob=False)
        for i in [0, 2, 3]:
            p = f"model.layers.{i}."
            data = {k: v for k, v in data.items() if not k.startswith(p + "mlp.")}
            data.update({p + k: rng.normal(0, .1, s).astype("f4") for k, s in FEED.items()})
    router_files.checkpoint(folder, settings, data)
    return settings, data


class Next(Folder):
    def test_settings(self):
        fixture(self.folder)
        config = read_hf.read_settings(self.folder)[2]
        self.assertEqual(config.turned, 16)
        self.assertEqual(config.mixture.shares, "chosen")
        for key, value in (("partial_rotary_factor", .125), ("decoder_sparse_step", 0), ("mlp_only_layers", [4]),
                           ("norm_topk_prob", 1), ("num_experts_per_tok", 9), ("rms_norm_eps", 1e-5)):
            with self.subTest(key=key), self.assertRaises(Refused):
                (self.folder / "config.json").write_text(json.dumps(SETTINGS | {key: value}))
                read_hf.read_settings(self.folder)

    def test_positions(self):
        tokens = np.random.default_rng(7).integers(3, 259, 40).tolist()
        for mixed in (False, True):
            settings, data = fixture(self.folder, mixed)
            expected = qwen_next_plain.scores(settings, data, tokens)
            original = read_hf.read_model(self.folder, 256)
            self.assertEqual(original.config.expert_layers, (1,) if mixed else (0, 1, 2, 3))
            actual = next_scores(original, tokens, 1)
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)
            with patch.object(router_files, "TOKENS", np.array(tokens)):
                run = router_files.float_graph(original)
                for lengths in ([16, 20, 1, 0, 0, 0], [0] * len(tokens)):
                    for i, row in run(lengths).items():
                        np.testing.assert_allclose(row, expected[i], rtol=0, atol=2e-5)

    def test_faults_in_graph(self):
        fixture(self.folder)
        original = read_hf.read_model(self.folder, 256)
        c = original.config

        def check(written):
            sizes = {k: w.shape for k, w in (original.weights | original.vectors).items()}
            graph = decoder.write_graph(written, "max", (16, 4))
            prove_graph(graph, c, ExpertWeights(sizes, {}))

        check(c)
        for bad in (replace(c, turned=8), replace(c, gated_shared=()), replace(c, mixture=replace(c.mixture, chosen=3))):
            with self.subTest(config=bad), self.assertRaises((Refused, Differs)):
                check(bad)
        update = delta_block.update

        def late(g, q, k, v, take, decay, state):
            result, new = update(g, q, k, v, take, decay, state)
            return result, g.add(state, g.number(0)) if g.shapes[q][1] == 1 else new

        with patch.object(delta_block, "update", late), self.assertRaises((Refused, Differs)):
            check(c)

    def test_commands_and_weights(self):
        settings, data = fixture(self.folder)
        # Keep the residual larger than the random branches for the rounding agreement test.
        data["model.embed_tokens.weight"] *= 10
        router_files.checkpoint(self.folder, settings, data)
        path = self.folder / "model.litertlm"
        cpu = "--threads", 1, "--no-gpu"
        result = cli("model", self.folder, path, "--bits", 4, "--context", 256, *cpu)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for name in ("weights", "kernels", "logits", "control", "limits", "prompts", "agreement", "sums", "answers"):
            self.assertIn(name, result.stdout)
        self.assertIn("8 experts", cli("look", path).stdout)
        other = self.folder / "other.litertlm"
        result = cli("file", path, other, "--form", "attention.two_products", "--form", "linear_attention.block", "--no-test", *cpu)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(compare_with_original(File(other), self.folder, 1).passed)
        self.assertEqual(read_lm.read(other).config.turned, 16)
        p = "model.layers.0.mlp."
        router_files.checkpoint(self.folder, settings | dict(num_experts_per_tok=3), data)
        self.assertFalse(compare_with_original(File(path), self.folder, 1).passed)
        gate = p + "shared_expert_gate.weight"
        router_files.checkpoint(self.folder, settings, {k: v for k, v in data.items() if k != gate})
        self.assertRaisesRegex(Refused, "shared_expert_gate", read_hf.read_model, self.folder)
        for part in ("gate", "up", "down"):
            a, b = [p + f"experts.{e}.{part}_proj.weight" for e in (1, 7)]
            data[a], data[b] = data[b], data[a]
        router_files.checkpoint(self.folder, settings, data)
        line = compare_with_original(File(path), self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("expert 1", str(line))

    def test_text(self):
        pieces = np.random.default_rng(16).integers(3, 259, (8, 64))
        pieces[:, 0] = 1
        for bits in (4, 8):
            fixture(self.folder, mixed=bits == 4)
            path = self.folder / f"text{bits}.litertlm"
            with self.subTest(bits=bits), patch.object(model, "text_pieces", return_value=pieces.tolist()):
                rc, log = run_model(self.folder, path, "--context", 128, "--bits", bits, "--threads", 1, "--rounding", "text")
                self.assertEqual(rc, 0, log)
                line = compare_with_original(File(path), self.folder, 1)
                self.assertTrue(line.passed, line)

    def test_large_router(self):
        settings, data = fixture(self.folder, mixed=True)
        settings.update(num_experts=512, num_experts_per_tok=10, norm_topk_prob=True)
        p = "model.layers.1.mlp."
        data = {k: v for k, v in data.items() if not k.startswith(p + "experts.")}
        rng = np.random.default_rng(42)
        for key, shape in (("gate.weight", (512, 64)), ("experts.gate_up_proj", (512, 64, 64)),
                           ("experts.down_proj", (512, 64, 32))):
            data[p + key] = rng.normal(0, .04, shape).astype("f4")
        data["mtp.norm.weight"] = np.ones(64, "f4")
        router_files.checkpoint(self.folder, settings, data)
        path = self.folder / "large.litertlm"
        rc, log = run_model(self.folder, path, "--context", 128, "--bits", 8, "--threads", 1)
        self.assertEqual(rc, 0, log)
        check = compare_with_original(File(path), self.folder, 1)
        self.assertTrue(check.passed, check)
        self.assertEqual(read_lm.read(path).config.gated_shared, (1,))
        mixture = tables_by_layer(File(path).decoder, "decode", rebuild=True)[1]["up"].mixture
        self.assertEqual((mixture.experts, mixture.chosen), (512, 10))

    def test_expert_schedule(self):
        for experts, chosen, theta in ((64, 8, 1e7), (512, 10, 5e6)):
            settings = SETTINGS | dict(num_experts=experts, num_experts_per_tok=chosen, rope_theta=theta, head_dim=256)
            with self.subTest(experts=experts):
                (self.folder / "config.json").write_text(json.dumps(settings))
                c = read_hf.read_settings(self.folder)[2]
                self.assertEqual((c.turned, c.theta), (64, theta))
                self.assertEqual((c.mixture.experts, c.mixture.chosen), (experts, chosen))
                self.assertEqual(c.expert_layers, c.gated_shared)
                self.assertEqual(c.conv_layers, (0, 1, 2))

"""Proofs with local float checkpoints, the written INT4 files and deliberate mistakes."""
import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, forms, read_hf, text_inputs
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.errors import Refused
from fast.hf_config import to_config
from tests.plain_router import historical, individual, logits, sample
from tests.router_files import checkpoint, float_graph
from tests.test_expert_weights import cli
from tests.test_original import Folder, run_model


class Proof:
    def make(self, **changes):
        self.settings, self.weights = sample(self.kind, **changes)
        truth = logits(self.settings, self.weights)
        individual(self.weights, 1)
        if self.kind == "mixtral":
            historical(self.weights, 2)
        self.save()
        return truth

    def save(self):
        checkpoint(self.folder, self.settings, self.weights)

    def build(self, *args, name="new"):
        new = self.folder / (name + ".litertlm")
        status, log = run_model(self.folder, new, "--context", 256, "--bits", 4, "--threads", 1, *args)
        self.assertEqual(status, 0, log)
        self.assertIn("every byte as computed", log)
        return new

    def command(self, *args):
        result = cli(*args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def compare(self, **changes):
        truth = self.make(**changes)
        original = read_hf.read_model(self.folder, 256)
        with patch.object(read_hf, "read_model", side_effect=AssertionError):
            self.assertEqual(check_checkpoint.original(self.folder, 256).config, original.config)
        run = float_graph(original)
        for spans in ([0] * 25, [20], [16, 4], [1] * 20):
            found = run(spans if spans[0] == 0 else spans + [0] * 5)
            self.assertTrue(set(range(19, 25)) <= found.keys())
            gap = max(np.max(abs(row - truth[i])) for i, row in found.items())
            self.assertLess(gap, 1e-4 * abs(truth).max())

    def test_float_prompt_and_decode(self):
        self.compare()

    def test_full_cpu_and_commands(self):
        self.make()
        new = self.build()
        result = self.command("test", self.folder, new, "--threads", 1, "--no-gpu", "--json")
        report = json.loads(result)
        self.assertTrue(report["passed"])
        self.assertTrue({"weights", "logits", "kernels", "control", "limits", "prompts", "sums", "agreement", "answers"}
                        <= {item["name"] for item in report["checks"]})
        self.assertIn("experts", self.command("look", new))
        other = self.folder / "other.litertlm"
        self.command("file", new, other, "--form", "attention.two_products", "--threads", 1, "--no-gpu", "--no-test")
        self.assertTrue(compare_with_original(File(other), self.folder, 1).passed)
        # Replacement keeps the main graph. Change just the vocabulary.
        tokenizer = self.folder / "tokenizer.json"
        data = json.loads(tokenizer.read_text())
        vocab = data["model"]["vocab"]
        vocab["x"], vocab["y"] = vocab["y"], vocab["x"]
        tokenizer.write_text(json.dumps(data))
        second = self.build(name="second")
        out = self.folder / "out.litertlm"
        self.command("replace", new, second, out)
        self.assertTrue(compare_with_original(File(out), self.folder, 1).passed)

    def test_weights_detect_swaps_even_for_an_unchosen_expert(self):
        self.make()
        new = File(self.build())
        p = "model.layers.1.mlp."
        w = self.weights
        last = len(w[p + "gate.weight"]) - 1

        def wrong(words):
            self.save()
            result = compare_with_original(new, self.folder, 1)
            self.assertFalse(result.passed)
            self.assertIn(words, " ".join(result.details["faults"]))

        def exchange(a, b):
            w[p + a], w[p + b] = w[p + b], w[p + a]

        gate, up = (f"experts.{last}.{part}_proj.weight" for part in ("gate", "up"))
        exchange(gate, up)
        wrong(f"expert {last} gate")
        exchange(gate, up)
        for part in ("gate", "up", "down"):
            exchange(f"experts.0.{part}_proj.weight", f"experts.1.{part}_proj.weight")
        wrong("expert 0")
        for part in ("gate", "up", "down"):
            exchange(f"experts.0.{part}_proj.weight", f"experts.1.{part}_proj.weight")
        w[p + "gate.weight"] = np.roll(w[p + "gate.weight"], 1, axis=0)
        wrong("expert_router")

    def test_choice_checks_normalization(self):
        for normalized in (True, False):
            with self.subTest(normalized=normalized):
                self.make(norm_topk_prob=normalized)
                new = File(self.build(name=str(normalized)))
                self.settings["norm_topk_prob"] = not normalized
                self.save()
                result = compare_with_original(new, self.folder, 1)
                self.assertFalse(result.passed)
                self.assertIn("shares", result.sentence)

    def test_checkpoint_checks_schedule(self):
        self.make()
        new = File(self.build())
        if "decoder_sparse_step" in self.settings:
            self.settings["decoder_sparse_step"] = 1
        else:
            p = "model.layers.0.mlp."
            del self.weights[p + "gate.weight"]
            gate, up = np.split(self.weights.pop(p + "experts.gate_up_proj")[0], 2)
            self.weights[p + "gate_proj.weight"] = gate
            self.weights[p + "up_proj.weight"] = up
            self.weights[p + "down_proj.weight"] = self.weights.pop(p + "experts.down_proj")[0]
        self.save()
        line = compare_with_original(new, self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("layer schedule", line.sentence)

    def test_mixed_layout_and_surplus_weights(self):
        self.make()
        for key in ("model.layers.1.mlp.experts.down_proj", "model.layers.2.spare.weight"):
            self.weights[key] = self.weights["model.norm.weight"]
            self.save()
            self.assertRaises(Refused, read_hf.read_model, self.folder)
            self.assertRaises(Refused, check_checkpoint.original, self.folder, 256)
            del self.weights[key]

    def test_text_and_rank(self):
        self.make(num_experts=20, num_experts_per_tok=8)
        with patch.multiple(text_inputs, LONG=64, PIECES=12, FEWEST=4):
            new = self.build("--rounding", "text", "--scales", "row", "--form", "experts.by_rank", "--output-bits", 8)
        line = compare_with_original(File(new), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        self.assertIn("experts.by_rank", self.command("look", new))


class Qwen3(Proof, Folder):
    kind = "qwen3_moe"

    def test_no_shared_expert(self):
        self.compare(shared_expert_intermediate_size=0)
        for part in ("shared_expert.gate_proj", "shared_expert_gate", "shared_experts.down_proj"):
            key = f"model.layers.1.mlp.{part}.weight"
            self.weights[key] = self.weights["model.layers.1.mlp.gate.weight"]
            self.save()
            for read in (read_hf.read_model, check_checkpoint.original):
                self.assertRaisesRegex(Refused, part, read, self.folder, 256)
            del self.weights[key]

    def test_five_and_eight(self):
        for n in (5, 8):
            for normalized in (False, True):
                with self.subTest(experts=n, normalized=normalized):
                    self.compare(num_experts=n, num_experts_per_tok=2, norm_topk_prob=normalized)
        with self.assertRaisesRegex(Refused, "only 5 experts"):
            to_config(self.settings | dict(num_experts=5, num_experts_per_tok=6))

    def test_padded_file(self):
        from fast import draft_experts, read_lm
        from fast.check_expert_weights import tables_by_layer

        self.make(num_experts=5, num_experts_per_tok=2, norm_topk_prob=True)
        new = self.build("--scales", "fit")
        old = read_lm.read(new)
        self.assertEqual(old.section.items["model_experts"], "5")
        part = old.experts.parts["decode"][1]
        self.assertEqual(part.moe.attributes["num_experts"], 8)
        self.assertEqual(part.weights["router"].shape, (8, 64))
        m = draft_experts.mixture(part, old.experts.routing)
        self.assertEqual((m.experts, m.chosen, m.shares), (5, 2, "chosen"))
        for table in tables_by_layer(File(new).decoder, "decode")[1].values():
            self.assertFalse(table.codes[:, 5:].any())
            self.assertTrue((table.scales[:, 5:] == 1).all())
        result = self.command("test", self.folder, new, "--threads", 1, "--no-gpu", "--json")
        self.assertTrue(json.loads(result)["passed"])
        other = self.folder / "other.litertlm"
        self.command("file", new, other, "--form", "attention.two_products", "--threads", 1, "--no-gpu", "--no-test")
        self.assertIn("5 experts, 2 per token", self.command("look", other))
        self.assertTrue(compare_with_original(File(other), self.folder, 1).passed)

    def test_padded_text(self):
        self.make(num_experts=5, num_experts_per_tok=2, norm_topk_prob=False)
        with patch.multiple(text_inputs, LONG=64, PIECES=12, FEWEST=4):
            new = self.build("--rounding", "text", "--scales", "fit", "--output-bits", 8)
        line = compare_with_original(File(new), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)

    def test_alias_and_schedule(self):
        self.compare(norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[0, 2], use_sliding_window=False)
        s = self.settings
        s["num_local_experts"] = s.pop("num_experts")
        s["mlp_layer_types"] = ["dense", "sparse"] * 2
        self.save()
        self.assertEqual(read_hf.read_model(self.folder).config.expert_layers, (1, 3))
        self.assertEqual(check_checkpoint.original(self.folder, 256).config.expert_layers, (1, 3))
        self.assertEqual(to_config(s | dict(mlp_layer_types=None, mlp_only_layers=[1, 3], decoder_sparse_step=2)).expert_layers, ())
        del s["decoder_sparse_step"], s["mlp_only_layers"]
        self.save()
        self.assertRaisesRegex(Refused, "mlp_layer_types", check_checkpoint.original, self.folder, 256)
        self.assertRaisesRegex(Refused, "mlp_layer_types", read_hf.read_model, self.folder, 256)

    def test_all_sparse(self):
        self.compare(decoder_sparse_step=1, mlp_only_layers=[], intermediate_size=77)
        self.assertTrue(compare_with_original(File(self.build("--scales", 64)), self.folder, 1).passed)

    def test_refusals(self):
        s, _ = sample(self.kind)
        for key, value in (("mlp_only_layers", [4]), ("decoder_sparse_step", 0), ("num_local_experts", 16),
                           ("norm_topk_prob", 1), ("num_experts_per_tok", 13), ("mlp_layer_types", ["dense"]),
                           ("layer_types", ["full_attention"] * 4), ("attention_bias", True),
                           ("rms_norm_eps", 0), ("num_key_value_heads", 3), ("head_dim", 15)):
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                to_config(s | {key: value})
        for option in ("gate.four_rows", "router.with_gate"):
            self.assertRaises(forms.LedgerError, forms.choose, to_config(s), self.kind, 4, switches=[option])


class Mixtral(Proof, Folder):
    kind = "mixtral"

    def test_choice_checks_normalization(self):
        # Simulate a writer that forgets to normalize. The checkpoint is unchanged.
        self.make()

        def wrong(*args, **settings):
            c = to_config(*args, **settings)
            return replace(c, mixture=replace(c.mixture, shares="all"))

        with patch.object(read_hf, "to_config", wrong):
            new = self.build()
        line = compare_with_original(File(new), self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("shares", line.sentence)

    def test_old_and_new_names_in_one_layer(self):
        self.make()
        p = "model.layers.2."
        self.weights[p + "mlp.gate.weight"] = self.weights.pop(p + "block_sparse_moe.gate.weight")
        self.save()
        self.assertRaisesRegex(Refused, "mixes", read_hf.read_model, self.folder)
        self.assertRaises(Refused, check_checkpoint.original, self.folder, 256)

    def test_aliases_and_refusals(self):
        self.compare(sliding_window=None)
        s = self.settings
        s["num_experts"] = s.pop("num_local_experts")
        s["moe_intermediate_size"] = s.pop("intermediate_size")
        self.save()
        self.assertEqual(check_checkpoint.original(self.folder, 256).config, read_hf.read_model(self.folder, 256).config)
        self.assertEqual(to_config(dict(s, num_key_value_heads=None, head_dim=None)).kv_heads, 4)
        for key, value in (("intermediate_size", 96), ("norm_topk_prob", False), ("mlp_layer_types", ["dense"] * 4)):
            self.assertRaisesRegex(Refused, key, to_config, s | {key: value})


class Olmoe(Proof, Folder):
    kind = "olmoe"

    def test_whole_norm_and_optional_normalization(self):
        self.compare(norm_topk_prob=True)
        s = self.settings
        s["num_local_experts"] = s.pop("num_experts")
        self.save()
        self.assertEqual(check_checkpoint.original(self.folder, 256).config, read_hf.read_model(self.folder, 256).config)
        self.assertEqual(to_config(s | dict(num_key_value_heads=None)).kv_heads, 4)
        for key, value in (("clip_qkv", 0), ("clip_qkv", 2.5), ("attention_bias", True), ("sliding_window", 64), ("head_dim", 32)):
            self.assertRaisesRegex(Refused, key + " to " + json.dumps(value), to_config, s | {key: value})


class Qwen2(Proof, Folder):
    kind = "qwen2_moe"

    def test_explicit_windows_and_no_bias(self):
        self.compare(norm_topk_prob=True, qkv_bias=False, layer_types=["full_attention", "sliding_attention"] * 2)
        c = to_config(self.settings)
        self.assertEqual(c.window_layers, (1, 3))
        self.assertEqual((c.ffn, c.mixture.width, c.shared_width), (128, 64, 96))
        self.assertEqual(c.gated_shared, (1, 3))
        for key, value in (("qkv_bias", 1), ("shared_expert_intermediate_size", 0), ("max_window_layers", -1),
                           ("layer_types", ["sliding_attention"]), ("sliding_window", [10, 11]), ("sliding_window", None)):
            self.assertRaisesRegex(Refused, key, to_config, self.settings | {key: value})

    def test_all_sparse(self):
        self.compare(decoder_sparse_step=1, mlp_only_layers=[], intermediate_size=77)
        with self.assertRaisesRegex(Refused, "96 columns"):
            self.build("--scales", 64)
        path = self.build("--form", "gate.four_rows", "--scales", 32)
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)

    def test_packed_and_joined(self):
        self.make(shared_expert_intermediate_size=192)
        path = self.build("--form", "router.with_gate", "--form", "experts.with_dense")
        line = compare_with_original(File(path), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        self.assertIn("router.with_gate", self.command("look", path))

    def test_padding_before_dense(self):
        self.make(shared_expert_intermediate_size=192, num_experts=17, num_experts_per_tok=8, norm_topk_prob=True)
        path = self.build("--form", "router.with_gate", "--form", "experts.with_dense", "--form", "experts.by_rank")
        line = compare_with_original(File(path), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        self.assertIn("17 experts, 8 per token", self.command("look", path))

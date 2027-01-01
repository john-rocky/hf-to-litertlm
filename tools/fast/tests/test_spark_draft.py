"""Spark DSpark from checkpoint rows through the released CPU runtime."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_definitions, check_draft_range, check_drafts, contract, draft_lengths, draft_settings, drafter, drafting
from fast import prove_drafts, prove_states, quantize, read_hf, spread
from fast.check_file import File
from fast.container import Source
from fast.drafter_weights import matrices
from fast.errors import Differs, Refused, Unusable
from fast.find_model import find_model
from fast.graph import Graph
from fast.prove import Weights
from fast.reading import numbers_of
from tests.spark_fixture import SETTINGS, TARGET, checkpoint, target
from tests.spark_plain import forward
from tests.test_draft_kinds import arguments
from tests.test_drafted import made
from tests.test_drafter import Folder, write_tensors


class Settings(Folder):
    def test_sizes_and_counts(self):
        d = self.read(SETTINGS, TARGET)
        self.assertEqual((d.kind, d.taps, d.rank, d.mask, d.block, d.most), ("dspark", (0, 2), 32, 2, 7, 7))
        self.assertEqual((d.front, d.rows(1), d.rows(7), d.windows, d.causal), (0, 7, 7, (11, 11), (False, False)))
        self.assertTrue(d.spark and d.config.head_gates and not d.pairs)
        self.assertEqual((d.config.qk_norm, d.config.theta, d.config.turned), ("none", 10000., 0))
        self.assertEqual(draft_lengths.count(TARGET, d, 7, 4), 7)
        with self.assertRaisesRegex(Unusable, "1 to 7"):
            draft_lengths.count(TARGET, d, 8, 4)
        # A different number of draft layers, captured layers and target layers.
        other = SETTINGS | dict(num_hidden_layers=3, num_draft_layers=3, draft_layer_types=["sliding_attention"] * 3,
                                head_dim=32, markov_rank=16, dspark_block_size=5, mask_token_id=9)
        d = self.read(other, TARGET)
        self.assertEqual((d.config.layers, d.config.head_dim, d.rank, d.most, d.mask), (3, 32, 16, 5, 9))
        self.assertEqual(list(draft_settings.horizon(draft_settings.read(other), d, 5)), [])

    def test_setting_named(self):
        bad = dict(architectures=["Other"], model_type="dspark", hidden_act="silu", fc_norm=False,
                   gate_attn_act_mode="softplus", headwise_attn_output_gate=1, markov_rank=0, markov_head_type="gated",
                   num_draft_layers=3, num_target_layers=4, target_num_hidden_layers=5, target_hidden_size=128,
                   target_layer_ids=[0, 4], draft_layer_types=["full_attention"] * 2,
                   dspark_sliding_window=12, sliding_window=False, dspark_block_size=0, num_experts=1,
                   n_shared_experts=1, q_lora_rank=512, mla_use_output_gate=True, attention_bias=True, mlp_bias=True,
                   draft_vocab_size=12, mask_token_id=TARGET.vocab, rope_interleave=False, gqa_partial_rotary_factor=.5,
                   gqa_rope_theta=1e6, rope_theta=5e6, is_causal=True, sample_from_anchor=False,
                   unknown_option=True, head_dim=15, intermediate_size=95, num_key_value_heads=3, tie_word_embeddings=True)
        for key, value in bad.items():
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                self.read(SETTINGS | {key: value}, TARGET)
        rope = SETTINGS["rope_parameters"]
        for key, value in (("partial_rotary_factor", .25), ("rope_theta", -1), ("extra", True)):
            part = rope["sliding_attention"] | {key: value}
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                self.read(SETTINGS | dict(rope_parameters=rope | dict(sliding_attention=part)), TARGET)

    def test_checkpoint(self):
        w = checkpoint(self.folder)
        d = drafter.read_settings(self.folder, TARGET)
        ck = drafter.Checkpoint(self.folder, d)
        fused = w["layers.0.self_attn.q_k_v_proj.weight"]
        for name, pos, rows in (("q", 0, 64), ("k", 64, 32), ("v", 96, 32)):
            np.testing.assert_array_equal(ck("0." + name).rows(5, 23), fused[pos + 5:pos + min(28, rows)])
        for name in ("layers.0.self_attn.q_k_v_proj.weight", "layers.1.self_attn.g_proj.weight",
                     "layers.0.self_attn.out_proj.weight", "fc_norm.1.weight", "embed_tokens.weight"):
            with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                write_tensors(self.folder / "model.safetensors", w | {name: w[name][1:]})
                drafter.Checkpoint(self.folder, d)
        for name in ("layers.0.self_attn.q_norm.weight", "lm_head.weight"):
            with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                write_tensors(self.folder / "model.safetensors", w | {name: w["embed_tokens.weight"]})
                drafter.Checkpoint(self.folder, d)


class Numerical(Folder):
    def setUp(self):
        super().setUp()
        self.raw = checkpoint(self.folder)
        self.d = drafter.read_settings(self.folder, TARGET)
        self.head = np.random.default_rng(42).normal(0, .1, (TARGET.vocab, TARGET.hidden))

    def unrounded(self, d, turned=False):
        # Keep the actual checkpoint reader and all changes of coordinates.
        # Suppress only rounding so we can compare directly to the raw tensors.
        ck = drafter.Checkpoint(self.folder, d)
        with patch("fast.drafter_weights.Rounded", lambda w, *a, **kw: quantize.Kept(w)):
            stored = matrices(ck, None, turned=turned)
        data = {k: numbers_of(m, 0, m.shape[0]).astype("f8") for k, m in stored.items()}
        data["head"] = spread.spread(self.head) if turned else self.head

        def weight(name):
            x = data[name]
            if len(x) == 1:
                return x[0]
            return SimpleNamespace(times=lambda a: a @ x.T, take=lambda ids: x[ids])

        return prove_drafts.Plainly(d, 7, weight)

    def test_raw_forward(self):
        taps = np.random.default_rng(14).normal(size=(37, 128))
        for turned in (False, True):
            reference = self.unrounded(replace(self.d, back=turned), turned)
            inputs = spread.spread(taps.reshape(-1, 64)).reshape(taps.shape).astype("f8") if turned else taps
            for length in (1, 10, 11, 12, 37):
                with self.subTest(turned=turned, length=length):
                    expected, words = forward(SETTINGS, self.raw, taps[:length], 31, self.head)
                    scores, actual = reference(inputs[:length], 31)
                    np.testing.assert_allclose(scores, expected, rtol=2e-6, atol=2e-6)
                    np.testing.assert_array_equal(actual, words)
        expected = forward(SETTINGS, self.raw, taps, 31, self.head)[0]
        wrong = self.unrounded(replace(self.d, pairs=True))(taps, 31)[0]
        np.testing.assert_allclose(wrong, forward(SETTINGS, self.raw, taps, 31, self.head, adjacent=True)[0], rtol=2e-6, atol=2e-6)
        self.assertGreater(np.max(np.abs(wrong - expected)), .01)

    def proof(self, graph, c, d, drafts):
        shapes = {k: v if len(v) == 2 else (1, *v) for k, v in read_hf.shapes(c).items()}
        weights = prove_drafts.stand_ins(Weights(shapes), d)
        return prove_drafts.prove_drafts(graph, c, d, drafts, weights)

    def test_layouts(self):
        for count, how in ((7, "one_operator"), (3, "pairs")):
            d = replace(self.d, state=16, inner=4)
            if count == 3:
                # Even a window smaller than the block leaves all block keys visible.
                d = replace(d, windows=(3, 3))
            graph = made(TARGET, d, count, "max", how, (4, 16))
            self.assertEqual(contract.broken(draft_lengths.Model(Source(graph))), [])
            self.assertLess(self.proof(graph, TARGET, d, count), 1e-12)

    def test_gpu_activation(self):
        model = draft_lengths.Model(Source(made(TARGET, self.d, 7)))
        verify = model.signature("verify")
        gate = next(op for op in verify.graph.operators if op.kind == "odml.swiglu" and "activation" in op.attributes)
        self.assertEqual(gate.attributes, dict(gate_size=96, activation="gelu_tanh"))
        evaluate = check_definitions.definition(gate.kind, gate.attributes, len(gate.inputs))
        y = evaluate(gate.attributes, np.full((1, 7, 192), 2.))[0]
        np.testing.assert_allclose(y, 3.90919538817555, atol=1e-12, rtol=0)
        # Leave the CPU body alone and corrupt just the GPU annotation.
        gate.attributes["activation"] = "gelu"
        self.assertTrue(contract.broken(model))
        with self.assertRaisesRegex(Refused, "activation"):
            check_definitions.definition(gate.kind, gate.attributes, len(gate.inputs))
        gate.attributes["activation"] = "silu"
        with self.assertRaisesRegex(Refused, "gelu_tanh"):
            prove_states.owners(verify, TARGET, self.d, 7)

    def test_graph_faults(self):
        weight, multiply = Graph.weight, Graph.multiply

        def swapped(g, name, shape):
            if name in ("draft.fc_norm.0", "draft.fc_norm.1"):
                name = "draft.fc_norm." + str(1 - int(name[-1]))
            return weight(g, name, shape)

        def ungated(g, x, y):
            if g.shapes[y] == [1, 7, 4, 1]:
                return x
            return multiply(g, x, y)

        for method, change in (("weight", swapped), ("multiply", ungated)):
            with self.subTest(method=method), patch.object(Graph, method, change):
                graph = made(TARGET, self.d, 7)
                with self.assertRaises(Differs):
                    self.proof(graph, TARGET, self.d, 7)
        # Cross the real boundary with a rejected suffix on a longer cache.
        c = replace(TARGET, cache=640, window=512)
        d = replace(self.d, windows=(512, 512), config=replace(self.d.config, cache=c.cache))
        self.assertLess(self.proof(made(c, d, 7), c, d, 7), 1e-12)
        for window in (511, 513):
            graph = made(c, replace(d, windows=(window, window)), 7)
            with self.subTest(window=window), self.assertRaises(Differs):
                self.proof(graph, c, d, 7)


class Runtime(Folder):
    def run_pair(self, repeat):
        old = target(self.folder, repeat=repeat)
        folder, new = self.folder / "draft", self.folder / "new.litertlm"
        checkpoint(folder, repeat=repeat)
        args = arguments(old, folder, new, "--drafts", "7", "--no-gpu")
        report, log = {}, StringIO()
        with redirect_stdout(log):
            both = drafting.Both(args, find_model(str(folder)))
            passed = drafting.write_and_test(args, both, report)
        checks = {x["name"]: x for x in report["test"]["checks"]}
        for name in ("graphs", "numbers", "range"):
            self.assertTrue(checks[name]["passed"], log.getvalue())
        self.assertEqual(report["range"]["parent"]["embeddings"], "independent")
        self.assertIn("draft.fc_norm.1", report["range"]["before"])
        self.assertIn("d0.head_gate", report["range"]["before"])
        self.assertIn("d1.gated", report["range"]["before"])
        self.assertEqual(both.new["draft.embed"].bits, 4)
        self.assertEqual(both.new["d0.head_gate"].bits, 32)
        self.assertNotIn("draft.kn", both.new)
        replies = checks["replies"]
        self.assertEqual(replies["backend"], "cpu")
        self.assertIn("4 of 4 exact text matches, 4 token sequences with the same stop", replies["sentence"])
        self.assertIs(passed, repeat, log.getvalue())
        if not repeat:
            self.assertIn("Too few tokens per pass", replies["sentence"])
            return
        self.assertGreater(replies["tokens_for_each_pass"], 7)
        # Corrupt each packed tensor separately, including the independent table.
        original = new.read_bytes()
        for name in ("draft.fc_norm.0", "d0.head_gate", "draft.embed"):
            matrix = both.new[name]
            start = original.index(bytes(matrix.codes(0, 1)))
            changed = bytearray(original)
            changed[start] ^= 1
            path = self.folder / "fault.litertlm"
            path.write_bytes(changed)
            line = check_drafts.compare_numbers(File(path), both.graph, both.matrices)
            self.assertFalse(line.passed)
            self.assertIn(name, line.sentence)
            if name == "d0.head_gate":
                # The sigmoid can hide overflow from the final scores.
                changed[start:start + 4] = np.float32(1e7).tobytes()
                path.write_bytes(changed)
                trial = both.range.copy()
                line = check_draft_range.compare(File(path), both.tokens, trial)
                self.assertFalse(line.passed)
                self.assertIn(name, line.sentence)
                self.assertFalse(trial["finite"])

    def test_random(self):
        self.run_pair(False)

    def test_acceptance_and_packed_bytes(self):
        self.run_pair(True)

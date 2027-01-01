"""The EAGLE 3 recurrence on overlapping calls."""
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import contract, draft_range, draft_rotation, drafter, draft_settings, eagle_file, plain_eagle
from fast.container import Source
from fast.draft_lengths import Model
from fast.eagle import Recurrent
from fast.errors import Differs, Refused
from fast.operators import turn
from fast.prove import Weights
from fast.prove_drafts import stand_ins
from tests.test_drafted import LANGUAGE, made, proved, shapes
from tests.test_drafter import LAYERS


C = replace(LANGUAGE, cache=84)
near = Recurrent.near
FLAT = LAYERS | dict(architectures=["LlamaForCausalLMEagle3"], num_hidden_layers=1,
                     vocab_size=C.vocab, draft_vocab_size=83, target_layer_ids=[2, 0, 1])
SPEC = dict(speculators_model_type="eagle3", norm_before_residual=True, draft_vocab_size=83,
            eagle_aux_hidden_state_layer_ids=[3, 1, 2], transformer_layer_config=LAYERS | dict(num_hidden_layers=1, vocab_size=C.vocab))


def model(raw=FLAT, c=C):
    return drafter.configured(draft_settings.read(raw, c), c)


class Graph(unittest.TestCase):
    def test_passes(self):
        for raw, count in ((FLAT, 1), (SPEC, 3), (FLAT, 5), (SPEC, 7)):
            with self.subTest(count=count):
                graph, gap = proved(C, model(raw), count, "max", "one_operator", (4, 16))
                self.assertLess(gap, 1e-10)
                self.assertEqual(contract.broken(Model(Source(graph))), [])

    def test_long_context(self):
        c = replace(C, cache=1024, vocab=65544)
        d = model(FLAT | dict(vocab_size=c.vocab, num_attention_heads=6), c)
        graph, gap = proved(c, d, 3, "max", "one_operator", (4, 32))
        self.assertLess(gap, 1e-10)
        self.assertEqual(contract.broken(Model(Source(graph))), [])

    def test_window(self):
        c = replace(C, window=12, window_layers=(0, 2))
        d = replace(model(SPEC, c), has_table=True, state=16, inner=4, norm_output=True)
        graph, gap = proved(c, d, 3, "max", "pairs", (4, 16))
        self.assertLess(gap, 1e-10)
        self.assertEqual(contract.broken(Model(Source(graph))), [])

    def test_other_positions(self):
        yarn = dict(rope_type="yarn", factor=8.0, original_max_position_embeddings=32)
        llama = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=32)
        plain = model()
        for rope in (yarn, llama):
            d = model({k: v for k, v in FLAT.items() if k != "rope_parameters"} | dict(rope_theta=10000.0, rope_parameters=rope))
            with self.subTest(rope=rope["rope_type"]):
                self.assertNotEqual(d.config.frequencies, plain.config.frequencies)
                self.assertEqual(d.config.rope_gain > 1, rope is yarn)
                graph, gap = proved(C, d, 3, "max", "one_operator", (4, 16))
                self.assertLess(gap, 1e-10)
                self.assertEqual(contract.broken(Model(Source(graph))), [])
                again = json.loads(eagle_file.note(replace(d, has_table=False)))[0]
                self.assertEqual(model(again).config, d.config)
                with patch.object(Recurrent, "draft_turn", lambda self, x, at: turn(self.g, x, at, plain.config)), self.assertRaises(Differs):
                    proved(C, d, 3)
        with self.assertRaisesRegex(Refused, "rope"):
            model({k: v for k, v in FLAT.items() if k != "rope_parameters"} | dict(rope_parameters=dict(rope_type="dynamic", factor=2.0)))

    def test_turns_in_a_long_context(self):
        """Most GPUs hold no odd position beyond 2,048 in their 16 bits: a longer context looks its turns up."""
        yarn = dict(rope_type="yarn", factor=8.0, original_max_position_embeddings=32, rope_theta=10000.0)
        llama = dict(rope_type="llama3", factor=8.0, original_max_position_embeddings=32, low_freq_factor=1.0, high_freq_factor=4.0, rope_theta=10000.0)
        plain = {k: v for k, v in FLAT.items() if k != "rope_parameters"}
        for cache, rope, place in ((2048, yarn, "state"), (2112, yarn, "state"), (2112, llama, "token")):
            c = replace(C, cache=cache)
            d = drafter.configured(draft_settings.read(plain | dict(rope_theta=10000.0, rope_parameters=rope, eagle_position=place), c), c)
            with self.subTest(cache=cache, rope=rope["rope_type"]):
                self.assertEqual(draft_rotation.tabled(d.config), cache > 2048)
                graph, gap = proved(c, d, 3, "max", "one_operator", (4, 16))
                self.assertLess(gap, 1e-10)
                found = Model(Source(graph))
                self.assertEqual(contract.broken(found), [])
                kinds = {o.kind for o in found.signature("verify").graph.operators}
                self.assertEqual("COS" in kinds, cache == 2048)
                if cache > 2048:
                    table = draft_rotation.table(d.config)
                    self.assertEqual(len(draft_rotation.table(d.config, 100)), cache + 101)
                    with patch.object(draft_rotation, "table", lambda c, block: np.roll(table, 1, 0)), self.assertRaises(Differs):
                        proved(c, d, 3)
                    # The graph and the plain model share waves(). A fault there, or in late rows only, meets the formula.
                    waves, late = draft_rotation.waves, table.copy()
                    late[2000:] = late[1999]
                    for name, wrong in (("table", lambda c, block: late), ("waves", lambda c, at: waves(c, np.asarray(at) * 1.01))):
                        with patch.object(draft_rotation, name, wrong), self.assertRaisesRegex(Differs, "draft.turns"):
                            proved(c, d, 3)
                    with patch.object(draft_rotation, "tabled", lambda c: False):
                        self.assertIn("float_positions", str(contract.broken(Model(Source(made(c, d, 3, "max", "one_operator", (4, 16)))))) or "")

    def test_even_states_and_window(self):
        """A norm before fc, over all three states or over each, and a layer that sees only the last tokens."""
        plain, window = model(), dict(layer_types=["sliding_attention"], sliding_window=9)
        for more, form in ((dict(norm_before_fc=True), ("whole", 0)), (dict(fc_norm=True), ("each", 0)), (window, ("", 9)),
                           (dict(norm_before_fc=True, norm_output=True, use_sliding_window=True) | window, ("whole", 9))):
            for raw in (FLAT | more, SPEC | more):
                d = model(raw)
                with self.subTest(more=more, spec=raw is not FLAT):
                    self.assertEqual((d.even, d.windows[0]), form)
                    graph, gap = proved(C, d, 5, "max", "one_operator", (4, 16))
                    self.assertLess(gap, 1e-10)
                    self.assertEqual(contract.broken(Model(Source(graph))), [])
                    again = model(json.loads(eagle_file.note(replace(d, has_table=False)))[0])
                    self.assertEqual((again.even, again.windows), (d.even, d.windows))
                    told = json.loads(eagle_file.note(replace(d, has_table=False)))[0]
                    self.assertEqual(drafter.configured(draft_settings.read(told, None), None).windows, d.windows)  # a finished file is read without its decoder
                    for method, fault in (("evened", lambda self, taps: self.g.concat(taps, 2)), ("near", lambda self, mask, first, step: mask),
                                          ("near", lambda self, mask, first, step: near(self, mask, first, step + 1))):
                        if d.even if method == "evened" else d.windows[0]:
                            with patch.object(Recurrent, method, fault), self.assertRaises(Differs):
                                proved(C, d, 5)
        self.assertEqual((plain.even, plain.windows), ("", (0,)))
        self.assertEqual(model(FLAT | dict(layer_types=["sliding_attention"], sliding_window=C.cache)).windows, (0,))
        self.assertEqual(model(FLAT | dict(layer_types=["full_attention"], sliding_window=9, use_sliding_window=False)).windows, (0,))

    def test_many_places_at_once(self):
        d = model(FLAT | dict(norm_before_fc=True, norm_output=True, layer_types=["sliding_attention"], sliding_window=9))
        loop, random = plain_eagle.Loop(d, stand_ins(Weights(shapes(C)), d)), np.random.default_rng(3)
        tokens = random.integers(0, C.vocab, 24)
        context = loop.prefix(random.normal(size=(24, 3 * C.hidden)), tokens)
        ends = np.array([1, 2, 9, 10, 23])
        scores, words = loop.many(context, ends, tokens[ends], 5)
        for i, end in enumerate(ends):
            one, said = loop.predict(context, end, tokens[end], 5)
            np.testing.assert_allclose(scores[i], one, rtol=1e-10, atol=1e-10)
            np.testing.assert_array_equal(words[i], said)
        self.assertGreater(len(np.unique(words)), 3)

    def test_every_place_counts_for_the_sums(self):
        """The largest sum before the last norm can lie behind any place of the sample."""
        d, random, sums, alone = model(), np.random.default_rng(3), {}, {}
        weights = stand_ins(Weights(shapes(C)), d)
        tokens, taps = random.integers(0, C.vocab, 60), random.normal(size=(60, 3 * C.hidden))

        def see(name, values):
            if name == "d0.output":
                alone[name] = max(alone.get(name, 0), draft_range.square_sum(values))
            return values

        loop = plain_eagle.Loop(d, weights, see)
        context, places = loop.prefix(taps, tokens), np.linspace(1, 59, draft_range.PLACES, dtype=int)
        alone.clear()
        for end in places:
            loop.predict(context, end, tokens[end], 3)
        with patch.object(draft_range, "Weights", lambda *_: weights):
            draft_range.measure(SimpleNamespace(matrices={}, config=C), d, 3, {}, tokens, taps, sums)
        self.assertAlmostEqual(sums["d0.output"] / alone["d0.output"], 1, places=10)

    def test_planted_faults(self):
        def wrong_tap(call, layer, h):
            if layer == 3:
                call.taps[1] = h
            return original(call, layer, h)

        original, offset, norm = Recurrent.passed, Recurrent.offset, Recurrent.norm
        mapped, mask = Recurrent.mapped, Recurrent.mask_to
        faults = {
            "passed": wrong_tap,
            "offset": lambda self, at, n: offset(self, at, n + int(at == self.positions)),
            "norm": lambda self, x, name, *args: x if name == "d0.hidden_norm" else norm(self, x, name, *args),
            "mapped": lambda self, x: offset(self, mapped(self, x), 1),
            "mask_to": lambda self, x: mask(self, offset(self, x, 1)),
        }
        for method, fault in faults.items():
            with self.subTest(method=method), patch.object(Recurrent, method, fault), self.assertRaises(Differs):
                proved(C, model(), 3)

    def test_settings(self):
        for bad in (FLAT | dict(architectures=["LlamaForCausalLMEagle2"]), SPEC | dict(norm_before_residual=1),
                    FLAT | dict(target_layer_ids=[1, 2, 1]), FLAT | dict(target_layer_ids=[1, 2, 4]),
                    FLAT | dict(norm_before_fc=True, fc_norm=True), FLAT | dict(fc_norm=1), FLAT | dict(use_sliding_window=True, sliding_window=9), FLAT | dict(num_hidden_layers=2)):
            with self.assertRaises(Refused):
                model(bad)
        missing = {key: value for key, value in SPEC.items() if key != "norm_before_residual"}
        with self.assertRaisesRegex(Refused, "--eagle-residual"):
            model(missing)
        self.assertFalse(model(missing | dict(eagle_residual="raw")).norm_before_residual)
        self.assertEqual(model(SPEC).taps, model().taps)
        self.assertEqual(model(SPEC).position, 1)
        self.assertEqual(model().position, 0)

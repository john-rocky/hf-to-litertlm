"""Cross-check picture inputs, the hand-off and row-wise routing."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from fast import (decoder, draft_experts, drafted, drafting, graph, grouped_experts, hand_out, pack,
                  places, plain_experts, prove_drafts as passes, prove_hand_out, prove_states, simulate)
from fast.container import Source
from fast.errors import Differs, Refused
from fast.old_graph import Model
from fast.prove import Weights
from fast.prove_drafts import prove_drafts, stand_ins
from fast.record import ExpertConfig, Mixture
from tests.test_drafted import LANGUAGE, DFLASH, shapes


class Pictures(unittest.TestCase):
    def test_copy_cannot_recommend_trained_drafts_for_picture_experts(self):
        from fast.check_draft_source import check_ports
        from fast.container import Container

        c = ExpertConfig(**vars(replace(LANGUAGE, prefill_input="embeddings")), mixture=Mixture(4, 2, 32), expert_layers=(1,))
        data = decoder.write_graph(c, "max", (16,))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "base.litertlm"
            pack.write_sections(path, [("TFLiteModel", {"model_type": "tf_lite_prefill_decode"}, lambda: [data])])
            with self.assertRaisesRegex(Refused, "text-only"):
                check_ports(Container(path), "copy")

    def test_restart_inside_pass(self):
        c = replace(LANGUAGE, cache=80, places=(4, 2, 2), vectors_between=(0, 1, 2), prefill_input="embeddings")
        d = replace(DFLASH, config=replace(DFLASH.config, cache=c.cache))
        data = drafted.write_drafted(c, "max", (8,), d, 3)
        p = passes.Passes(passes.Model(Source(data)), "prefill_8", c, d, 3, stand_ins(Weights(shapes(c)), d))
        p.pictures = prove_states.Pictures(p, (1, p.second))
        p.one(p.prompt, 0)
        p.one(p.prompt, 8)
        p.one("decode", 11)
        p.one("verify", 12, 3)
        # SetCurrentStep(14) makes token 13 pending and clears priming.
        p.one("decode", 13)
        at = p.one("verify", 14, 2)
        while at < p.second:
            at = p.one("decode", at)
        at = p.one(p.prompt, at, piece=4)
        at = p.one("decode", at)
        p.one("verify", at, 1)

    def test_refuse_before_lookup_or_proof(self):
        c = ExpertConfig(**vars(replace(LANGUAGE, prefill_input="embeddings")), mixture=Mixture(4, 2, 32), expert_layers=(1,))
        data = decoder.write_graph(c, "max", (16,))
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(old=Path(folder) / "base.litertlm", drafter="")
            pack.write_sections(args.old, [("TFLiteModel", {"model_type": "tf_lite_prefill_decode"}, lambda: [data])])
            with patch.object(drafting, "find_model") as lookup, patch.object(drafting, "Language") as plan:
                for run in (lambda: drafting.draft(args, {}), lambda: drafting.Both(args, None),
                            lambda: drafted.write_drafted(c, "max", (16,), DFLASH, 3)):
                    with self.assertRaisesRegex(Refused, "token prompts"):
                        run()
                lookup.assert_not_called()
                plan.assert_not_called()

    def test_graph(self):
        c = replace(LANGUAGE, cache=80, places=(4, 2, 2), vectors_between=(0, 1, 2), prefill_input="embeddings")
        d = replace(DFLASH, config=replace(DFLASH.config, cache=c.cache))
        def build():
            return drafted.write_drafted(c, "max", (8,), d, 3)

        def prove(data):
            prove_drafts(data, c, d, 3, stand_ins(Weights(shapes(c)), d))

        good = build()
        prove(good)
        model = Model(Source(good))
        self.assertEqual(model.signature("prefill_8").inputs["embeddings"].shape, (1, 8, 260))
        for name, count in (("verify", 4), ("decode", 1)):
            self.assertIn("tokens", model.signature(name).inputs)
            self.assertEqual(model.signature(name).outputs["activations"].shape, (1, count, 260))

        result = drafted.Drafted.result
        extra = places.extra
        def wrong_row(call, name, x):
            if name == "activations" and call.kind == "verify":
                offset = np.zeros((1, 4, 260))
                offset[0, -1, 1] = 1
                x = call.g.add(x, call.g.constant(offset, offset.shape))
            result(call, name, x)

        def stale(call, name, x):
            if name == "activations" and call.kind == "decode":
                x = call.g.add(x, call.g.number(1))
            result(call, name, x)

        for obj, field, fault, message in (
            (places, "extra", lambda call, i: extra(call, 2-i), "keys and values"),
            (drafted.Drafted, "result", wrong_row, "hands on other drafts"),
            (drafted.Drafted, "result", stale, "decode.*activations"),
        ):
            with self.subTest(message=message):
                with patch.object(obj, field, fault):
                    bad = build()
                self.assertNotEqual(good, bad)
                with self.assertRaisesRegex(Differs, message):
                    prove(bad)

    def test_high_digit(self):
        # Keep the first token's high digit when handing out the second.
        cut = graph.Graph.slice
        def wrong(g, x, start, size):
            if start == [0, 0, 70] and size == [1, 1, 66]:
                return g.concat([cut(g, x, [0, 0, 68], [1, 1, 1]), cut(g, x, [0, 0, 71], [1, 1, 65])], 2)
            return cut(g, x, start, size)

        c = replace(LANGUAGE, prefill_input="embeddings", places=(4, 2, 2))
        def prove(data):
            prove_hand_out.prove({hand_out.DRAFTER: Model(Source(data))}, c.vocab, 3, 68)
        good = hand_out.hand_out(c.vocab, 3, c)
        prove(good)
        with patch.object(graph.Graph, "slice", wrong):
            bad = hand_out.hand_out(c.vocab, 3, c)
        self.assertNotEqual(good, bad)
        with self.assertRaisesRegex(Refused, "draft 2"):
            prove(bad)

    def test_activation_bytes(self):
        c = replace(LANGUAGE, prefill_input="embeddings", places=(4, 2, 2))
        data = hand_out.hand_out(c.vocab, 3, c)
        model = tfl.ModelT.InitFromPackedBuf(data, 0)
        sub = model.subgraphs[0]
        sub.tensors[sub.inputs[0]].type = tfl.TensorType.FLOAT16
        bad = Model(Source(pack.packed(model, b"TFL3")))
        with self.assertRaisesRegex(Refused, "136 float32"):
            prove_hand_out.prove({hand_out.DRAFTER: bad}, c.vocab, 3, 68)


class Routing(unittest.TestCase):
    def test_masked_verify(self):
        c = ExpertConfig(**vars(LANGUAGE), mixture=Mixture(4, 2, 32), expert_layers=(1,))
        weights = stand_ins(Weights(shapes(c)), DFLASH)
        plain_experts.stand_ins(c, weights)
        model = passes.Model(Source(drafted.write_drafted(c, "max", (16,), DFLASH, 3)))
        def replay():
            return passes.Passes(model, "prefill_16", c, DFLASH, 3, weights)

        def step(p, name, at, words, live):
            route = {}
            def observe(g, *args, watch, **kw):
                op = next(o for o in g.operators if o.kind == draft_experts.MOE)
                def collect(t, value):
                    if t in op.inputs[1:3]:
                        route[op.inputs.index(t)] = value[0, :live].copy()
                    watch(t, value)
                return simulate.run(g, *args, watch=collect, **kw)
            with patch.object(passes, "run", observe):
                out = p.call(name, words, at, live)
            return route[2], route[1], out["logits"][0, :live]

        one = replay()
        singles = [step(one, "decode", i, [token], 1) for i, token in enumerate((7, 8))]
        expected = [np.concatenate(rows) for rows in zip(*singles)]
        for padding in ([0, 0], [92, 317]):
            ids, shares, logits = step(replay(), "verify", 0, [7, 8] + padding, 2)
            np.testing.assert_array_equal(ids, expected[0])
            np.testing.assert_allclose(shares, expected[1], atol=1e-12)
            np.testing.assert_allclose(logits, expected[2], atol=1e-10)

    def test_ties_and_padding(self):
        for rule in ("chosen", "all", "sigmoid"):
            with self.subTest(rule=rule):
                m = Mixture(4, 2, 32, rule, bias=rule == "sigmoid", total=1.25 if rule == "sigmoid" else 0.)
                c = ExpertConfig(**vars(LANGUAGE), mixture=m, expert_layers=(1,))
                weights = Weights(shapes(c))
                plain_experts.stand_ins(c, weights)
                model = Model(Source(drafted.write_drafted(c, "max", (16,), DFLASH, 3)))
                scores = np.array([[3., 1., 1., -2.], [-1., 1., 2., 4.], [0.]*4, [0.]*4])
                correction = np.array([0., .125, .125, 0.]) if m.bias else None
                ids, shares = grouped_experts.choice(scores, m, correction)
                self.assertEqual(ids[0].tolist(), [0, 1])
                self.assertEqual(ids[1].tolist(), [2, 3] if m.bias else [3, 2])
                def trial(*args, softmax=False):
                    yield scores, correction, ids
                calls = []
                run = simulate.run
                def collect(g, inputs, probe, **kw):
                    output = run(g, inputs, probe, **kw)
                    calls.append(output)
                    return output
                with patch.object(plain_experts, "trials", trial), patch.object(simulate, "run", collect):
                    draft_experts.choices(model, c, weights)
                self.assertEqual(len(calls), 5)
                np.testing.assert_array_equal(calls[0][1][0], ids)
                np.testing.assert_allclose(calls[0][0][0], shares, atol=1e-12, rtol=1e-10)

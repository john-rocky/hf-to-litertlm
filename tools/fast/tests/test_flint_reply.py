"""Flint forms on live caches and independent router and weight checks."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import contract, decoder, forms, moe_layer, read_hf, read_lm, sinks
from fast.check_file import File
from fast.check_kernels import compare_kernels
from fast.check_logits import Comparison
from fast.check_model import AgainstTheOriginal
from fast.check_rounding import compare_with_original
from fast.check_run import Program
from fast.check_weights import compare_weights
from fast.container import Container, Source
from fast.errors import Differs, Refused
from fast.hf_config import to_config
from fast.old_graph import Model
from fast.prove import LIMIT
from fast.prove_new import ExpertWeights, prove_graph
from flint_compare import graph_scores, grid
from test_flint import SETTINGS
from test_forms import EIGHT
from test_original import Folder, run_model, write_original

NEW = ("flint_sink.column", "flint_mask.broadcast", "flint_router.unit")


def packed(folder, name, *switches, bits=4):
    path = folder / (name + ".litertlm")
    code, log = run_model(folder, path, "--bits", bits, "--threads", 1, "--context", 256, "--prompt-lengths", "128,64,16",
                          *(arg for s in switches for arg in ("--form", s)))
    if code:
        raise AssertionError(log)
    return File(path)


class Reply(Folder):
    def setUp(self):
        super().setUp()
        self.c = replace(to_config(SETTINGS, 256), prefill_input="tokens")

    def graph(self, names):
        form, _ = forms.choose(self.c, "flint", 4, switches=names)
        return decoder.write_graph(self.c, form, (16, 1))

    def prove(self, data):
        shapes = {k: s if len(s) == 2 else (1, *s) for k, s in read_hf.shapes(self.c).items() if len(s) <= 2}
        return prove_graph(data, self.c, ExpertWeights(shapes), rounded=False)

    def test_select(self):
        for s in NEW:
            with self.assertRaises(forms.LedgerError):
                forms.choose(EIGHT, "", 4, switches=[s])
        for s in NEW[:2]:
            with self.assertRaises(forms.LedgerError):
                self.graph(["prompt:" + s])
        self.assertNotEqual(self.graph(["decode:" + NEW[2]]), self.graph([]))

    def test_separate(self):
        plain = Model(Source(self.graph([]))).signature("decode").graph
        for switch, saved in zip(NEW, (11, 8, 2)):
            with self.subTest(switch=switch):
                data = self.graph([switch])
                model = Model(Source(data))
                self.assertEqual(contract.broken(model), [])
                self.assertEqual(len(plain.operators) - len(model.signature("decode").graph.operators), saved)
                self.assertLess(self.prove(data), LIMIT)

    def test_window_and_sink_are_needed(self):
        def wrong(call, near):
            return mask(call, False)

        mask = decoder.Call.allowed_slots
        with patch.object(decoder.Call, "allowed_slots", wrong), self.assertRaises((Differs, Refused)):
            self.prove(self.graph(NEW))
        softmax = sinks.softmax
        with patch.object(sinks, "softmax", lambda c, x: c.g.softmax(x) if c.decode else softmax(c, x)), self.assertRaises(Differs):
            self.prove(self.graph(NEW))

    def test_wrong_shares(self):
        choose = moe_layer.choose

        def wrong(call, layer, x):
            ids, shares = choose(call, layer, x)
            return ids, call.g.multiply(shares, call.g.number(.99))

        with patch.object(moe_layer, "choose", wrong), self.assertRaises((Refused, Differs)):
            self.prove(self.graph(NEW))

    def test_file(self):
        data = grid(4)
        write_original(self.folder, "flint", data)
        old = packed(self.folder, "plain")
        hashes = [s.items["sha256"] for s in Container(old.path).sections if s.kind.startswith("TFLite")]
        self.assertEqual(hashes, ["aeaf20764cafb2a314527cba84beecb8ab6df3d866672f157b44d304d6abe324",
                                  "3a650aee1796076cf9f284fdeaf8072e2a5925e0b1c4b47077b5f81a2ef0bcaf"])
        new = packed(self.folder, "together", *NEW)
        self.assertTrue(read_lm.read(new.path).config.sinks)
        for line in (compare_with_original(new, self.folder, 1), compare_weights(old, new, 1),
                     compare_kernels([Program(new.decoder, k) for k in new.decoder.signatures], 1),
                     *Comparison(old, new, 1).run(), *AgainstTheOriginal(new, read_hf.read_model(self.folder, 256), 1).run()):
            self.assertTrue(line.passed, line.sentence)
        for pieces in ([1] * 8, [16] * 4 + [1], [64, 1]):
            np.testing.assert_array_equal(graph_scores(old, pieces), graph_scores(new, pieces))
        data["model.layers.2.self_attn.sinks"] *= -1
        write_original(self.folder, "flint", data)
        line = compare_with_original(new, self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("sinks", line.sentence)

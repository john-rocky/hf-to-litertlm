"""A prompt may continue a conversation even when another prompt is longer."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import draft_lengths, drafted, prove_drafts, prove_verify
from fast.container import Source
from fast.errors import Differs, Refused
from fast.graph import BOOL, INT32, OP
from fast.prove import Weights
from fast.record import ExpertConfig
from tests.test_drafted import DFLASH, LANGUAGE, made, shapes


class Windows(unittest.TestCase):
    def setUp(self):
        self.c = ExpertConfig(**(vars(LANGUAGE) | dict(cache=128, window=17, window_layers=(0, 2), sinks=True)))
        self.d = replace(DFLASH, config=replace(DFLASH.config, cache=128))
        sizes = shapes(self.c) | {f"{i}.sinks": (1, self.c.heads) for i in range(self.c.layers)}
        self.weights = prove_drafts.stand_ins(Weights(sizes), self.d)

    def test_second_prompt_window(self):
        window = drafted.Drafted.in_window

        def reset(call):
            g, mask = call.g, window(call)
            if g.sub.name != "prefill_4":
                return mask
            slots = g.constant(np.arange(call.c.cache), [1, 1, 1, call.c.cache], INT32)
            start = g.reshape(g.slice(call.input_pos, [0], [1]), [1, 1, 1, 1])
            later = g.op(OP.GREATER_EQUAL, [slots, start], g.shapes[slots], BOOL)
            return g.op(OP.LOGICAL_AND, [mask, later], g.shapes[mask], BOOL)

        with patch.object(drafted.Drafted, "in_window", reset):
            graph = made(self.c, self.d, prompts=(4, 16))
        with self.assertRaisesRegex(Differs, "prefill_4 at position"):
            prove_drafts.prove_drafts(graph, self.c, self.d, 4, self.weights)

    def test_sink_width(self):
        model = draft_lengths.Model(Source(made(self.c, self.d)))
        signature = model.signature("verify")
        softmax = next(o for o in signature.graph.operators if o.kind == "SOFTMAX")
        x = softmax.inputs[0]
        with patch.object(x, "shape", (*x.shape[:-1], self.c.cache)), self.assertRaisesRegex(Refused, "sink"):
            draft_lengths.check(model, self.c, self.d, 4)

    def test_only_the_draft_has_a_window(self):
        c = replace(LANGUAGE, cache=1024)
        d = replace(DFLASH, windows=(512, 512))
        graph = made(c, replace(d, windows=(513, 513)))
        weights = prove_drafts.stand_ins(Weights(shapes(c)), d)
        with self.assertRaisesRegex(Differs, "draft attention mask"):
            prove_drafts.prove_drafts(graph, c, d, 4, weights)

    def test_conditional_logits(self):
        c = replace(LANGUAGE, cache=512)
        scaled = replace(c, logit_scale=.5)
        graph = draft_lengths.Model(Source(made(scaled, DFLASH)))
        draft_lengths.check(graph, scaled, DFLASH, 4)
        with self.assertRaisesRegex(Refused, "logit_scale"):
            draft_lengths.check(graph, replace(c, logit_scale=.25), DFLASH, 4)
        scores = drafted.Drafted.scores

        def changed(call, *args, **kwargs):
            x = scores(call, *args, **kwargs)
            if call.kind != "verify":
                return x
            g = call.g
            pos = g.slice(call.input_pos, [0], [1])
            test = g.op(OP.EQUAL, [pos, g.integers([301])], [1], BOOL)
            bias = np.zeros((1, call.t, call.c.vocab))
            bias[0, 0, 17] = 1000
            return g.select(test, g.add(x, g.constant(bias, list(bias.shape))), x)

        with patch.object(drafted.Drafted, "scores", changed):
            graph = draft_lengths.Model(Source(made(c, DFLASH)))
        with self.assertRaisesRegex(Refused, "logits of verify"):
            draft_lengths.check(graph, c, DFLASH, 4)

    def test_cache_offset(self):
        model = draft_lengths.Model(Source(made(self.c, self.d)))
        signature = model.signature("verify")
        run = prove_verify.run

        def shifted(*args, watch, **kwargs):
            def observe(tensor, value):
                if tensor is signature.outputs["kv_cache_v_2"]:
                    value[..., 16:21] = np.roll(value[..., 16:21], 1, axis=-1)
                watch(tensor, value)
            return run(*args, watch=observe, **kwargs)

        with patch.object(prove_verify, "run", shifted), self.assertRaisesRegex(Differs, "kv_cache_v_2"):
            prove_verify.trial(signature, self.c, self.d, self.weights, 16, 5, prove_drafts.tolerance(self.c), kept=2)

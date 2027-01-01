"""Check the convolution history at each kind of boundary in a drafted reply."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import contract, late, prove_states, simulate
from fast.container import Source
from fast.errors import Differs, Refused
from fast.graph import BOOL, INT32, OP, Graph
from fast.old_graph import Model
from fast.prove import Weights
from fast.prove_drafts import prove_drafts, stand_ins
from fast.prove_new import stand_in_by_name
from fast.read_hf import shapes
from fast.record import MixedConfig
from tests.test_drafted import DSPARK, LANGUAGE, made

BASE = MixedConfig(**(vars(LANGUAGE) | dict(cache=68, qk_norm="before", back=True, conv_layers=(0, 2, 3), conv_length=3)))
DRAFT = replace(DSPARK, block=9, back=True, taps=(0, 1, 3))


def weights(c):
    sizes = {k: (1, int(np.prod(v))) if len(v) == 1 or k.endswith(".filter") else v for k, v in shapes(c).items()}
    return stand_ins(Weights(sizes, {"head": "embed"}), DRAFT)


def prove(c=BASE, drafts=4, lengths=(16,), check="one_operator"):
    graph = made(c, DRAFT, drafts, "max", check, lengths)
    return prove_drafts(graph, c, DRAFT, drafts, weights(c))


class LateConvolution(unittest.TestCase):
    def test_counts(self):
        # The first three cuts keep two, zero and four drafts. Then verify
        # repeats a start and cuts the next pass short despite three matches.
        prepare = late.LateDrafted.prepare
        for kind, at, count in (("verify", 15, 3), ("verify", 16, 1), ("verify", 21, 5), ("verify", 21, 0), ("verify", 22, 1),
                                ("decode", 23, 2), ("decode", 24, 1), ("prompt", 35, 6), ("prompt", 36, 4),
                                ("decode", 15, 4), ("verify", 512, 1)):
            for change in (-1, 1):
                def wrong(call):
                    prepare(call)
                    if call.kind == kind:
                        g = call.g
                        here = g.op(OP.EQUAL, [g.slice(call.input_pos, [0], [1]), g.integers([at])], [1], BOOL)
                        if count == 0:
                            zero = g.op(OP.EQUAL, [call.end, g.integers([0])], [1], BOOL)
                            here = g.op(OP.LOGICAL_AND, [here, zero], [1], BOOL)
                        call.end = g.add(call.end, g.multiply(g.cast(here, INT32), g.integers([change])))

                name = "prefill_16" if kind == "prompt" else kind
                reason = f"kv_cache_c_0 in {name} at position {at} is {count + change} instead of {count}"
                if at == 512:
                    # The full-cache trial compares each state as soon as the kernel returns it.
                    reason = "kv_cache_c_0 differs in verify at position 512 with 5 live rows"
                with self.subTest(call=name, position=at, change=change), patch.object(late.LateDrafted, "prepare", wrong):
                    with self.assertRaisesRegex(Differs, reason):
                        prove(replace(BASE, cache=1024) if at == 512 else BASE)

    def test_wrong_rows_with_the_right_count(self):
        exchange = late.LateDrafted.exchange

        def reversed_rows(call, rows, shape):
            if rows is not None and shape[-1] == BASE.hidden:
                rows = call.g.gather(rows, call.g.integers(range(shape[1] - 1, -1, -1)), 1)
            return exchange(call, rows, shape)

        with patch.object(late.LateDrafted, "exchange", reversed_rows), self.assertRaisesRegex(Differs, "states of layer 0"):
            prove()

    def test_unbound(self):
        exchange = late.LateDrafted.exchange

        def unbound(call, rows, shape):
            old = exchange(call, rows, shape)
            return call.g.add(old, list(call.inputs.values())[-1])

        with patch.object(late.LateDrafted, "exchange", unbound), self.assertRaisesRegex(Refused, "unbound"):
            prove()

    def test_wrong_activation(self):
        composite = Graph.composite

        def activated(g, name, inputs, shapes, settings, body):
            if "use_silu" in settings and g.sub.name == "decode":
                settings = settings | dict(use_silu=True)
            return composite(g, name, inputs, shapes, settings, body)

        with patch.object(Graph, "composite", activated), self.assertRaisesRegex(Refused, "decode"):
            prove()

    def test_bodies(self):
        c = replace(BASE, cache=1024, conv_length=7)
        step = prove_states.Memory.step
        read = stand_in_by_name(weights(c))

        def compare(memory, op, inputs):
            expected = step(memory, op, inputs)
            body = op.inputs[0].model.graph(op.body)
            actual = simulate.run(body, inputs, read, body=True)
            for x, y in zip(actual, expected, strict=True):
                np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-12)
            return expected

        with patch.object(prove_states.Memory, "step", compare):
            self.assertLess(prove(c, 6, (1, 4, 16, 64), "pairs"), 1e-9)
        self.assertLess(prove(BASE, 1, (4,)), 1e-9)
        self.assertFalse(contract.broken(Model(Source(made(c, DRAFT, 6, "max", "pairs")))))

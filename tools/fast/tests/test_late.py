"""Drafts beside linear attention. Run with python -m unittest tests.test_late."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafted import DFLASH, DSPARK, LANGUAGE, made

from fast import contract, late, prove_states, simulate
from fast.container import Source
from fast.errors import Differs, Refused
from fast.old_graph import Model
from fast.prove import Weights
from fast.prove_drafts import Passes, prove_drafts, stand_ins
from fast.prove_new import stand_in_by_name
from fast.read_hf import shapes
from fast.record import LinearConfig

BASE = LinearConfig(**(vars(LANGUAGE) | dict(cache=68, linear_keys=1, linear_heads=2, linear_value=32, log_rate=True,
                                           channel_gates=True, qk_norm="before", conv_layers=(0, 2), gate_groups=("zba",))))


def weights(c, tied=False):
    sizes = {name: (1, int(np.prod(shape))) if len(shape) == 1 or name.endswith(".filter") else shape for name, shape in shapes(c).items()}
    if c.z_gain:
        sizes.update({f"{i}.z_gain": (1, c.hidden) for i in c.conv_layers})
    return Weights(sizes, {"head": "embed"} if tied else {})


def prove(c=BASE, d=DSPARK, drafts=3, check="one_operator", lengths=(16,), tied=False):
    graph = made(c, d, drafts, "max", check, lengths)
    worst = prove_drafts(graph, c, d, drafts, stand_ins(weights(c, tied), d))
    faults = contract.broken(Model(Source(graph)))
    if faults:
        raise AssertionError(faults)
    return worst


class Late(unittest.TestCase):
    def test_large_block(self):
        c = replace(BASE, cache=1024)
        d = replace(DSPARK, config=replace(DSPARK.config, cache=c.cache), block=80)
        prove(c, d)
        with mock.patch.object(type(d), "rows", lambda d, count: count), self.assertRaisesRegex(Differs, "scores of the drafts"):
            prove(c, replace(d, block=72))

    def test_no_draft_comparison(self):
        with mock.patch.object(Passes, "next_drafts"), self.assertRaisesRegex(Refused, "did not compare any drafts"):
            prove()

    def test_default_context_can_equal_a_gate_width(self):
        from fast.hf_config import to_config
        from fast.lengths import Unsure, short_cache
        from tests.test_original import BASE as settings, OWN

        kind = "qwen3_5_text"
        c = to_config(settings | OWN[kind] | dict(model_type=kind, architectures=["Qwen3_5ForCausalLM"],
                                                 linear_num_value_heads=32, max_position_embeddings=1088))
        self.assertEqual(c.cache, 1088)
        self.assertIsInstance(short_cache(c, 16)[1088], Unsure)

    def test_linear_kernel_settings(self):
        from fast.graph import Graph

        composite = Graph.composite
        for graph, key in (("verify", "mode"), ("decode", "eps"), ("verify", "norm_eps"),
                           ("prefill_16", "conv_L_cache"), ("verify", "use_silu")):
            def wrong(g, name, inputs, shapes, settings, body):
                if g.sub.name == graph and key in settings:
                    settings = settings | {key: not settings[key] if key == "use_silu" else settings[key] + 1}
                return composite(g, name, inputs, shapes, settings, body)

            with self.subTest(graph=graph, key=key), mock.patch.object(Graph, "composite", wrong), self.assertRaisesRegex(Refused, graph):
                prove()

    def test_gate_sizes_are_not_cache_lengths(self):
        for slots in (264, 272):
            with self.subTest(slots=slots):
                prove(replace(BASE, cache=slots, linear_heads=8), replace(DSPARK, config=replace(DSPARK.config, cache=slots)))

    def test_selector_groups_are_not_cache_slots(self):
        from test_dflash2 import D

        c = replace(BASE, cache=128, vocab=128)
        prove(c, replace(D, config=replace(D.config, cache=c.cache, vocab=c.vocab)), drafts=5)

    def test_both_models(self):
        for d, count, check in ((replace(DFLASH, block=7), 6, "pairs"), (DSPARK, 1, "one_operator")):
            with self.subTest(d.kind):
                prove(BASE, d, count, check, (1, 4, 16, 32))
                prove(replace(BASE, conv_layers=(1, 3), gate_groups=("z", "ba"), linear_mean=True), d, 3, check)

    def test_bodies(self):
        # Also run the composite bodies, which the GPU replaces with its own kernels.
        c = replace(BASE, cache=512, gate_groups=("z", "ba"), z_gain=True, conv_length=5)
        stand_in = stand_in_by_name(weights(c).quiet(c))
        step = prove_states.Memory.step

        def both(memory, op, inputs):
            expected = step(memory, op, inputs)
            output = op.outputs[1]
            made = simulate.run(output.model.graph(op.body), inputs, stand_in, body=True)
            for x, y in zip(made, expected, strict=True):
                np.testing.assert_allclose(x, y, atol=1e-6, rtol=1e-6)
            return expected

        with mock.patch.object(prove_states.Memory, "step", both):
            prove(c, DSPARK, 4, lengths=(4, 16))

    def test_count_after_511(self):
        original = late.LateDrafted.count
        c = replace(BASE, cache=4096)
        prove(c)

        def lost(call, width):
            n = original(call, width)
            if call.kind != "verify":
                return n
            g = call.g
            first = g.slice(call.input_pos, [0], [1])
            small = g.op(late.OP.LESS, [first, g.integers([512])], [1], late.BOOL)
            return g.multiply(n, g.cast(small, late.INT32))

        with mock.patch.object(late.LateDrafted, "count", lost), self.assertRaisesRegex(Differs, "position 512"):
            prove(c)

    def test_count(self):
        count = late.LateDrafted.count
        for delta in (-1, 1):
            def wrong(call, w):
                n = count(call, w)
                if call.kind != "verify":
                    return n
                g = call.g
                pending = g.op(late.OP.GREATER, [n, g.integers([0])], [1], late.BOOL)
                return g.add(n, g.multiply(g.cast(pending, late.INT32), g.integers([delta])))

            with self.subTest(delta), mock.patch.object(late.LateDrafted, "count", wrong), self.assertRaises(Differs):
                prove()

    def test_cut(self):
        # Make the next call see the number of matches the pass itself found.
        original = Passes.call

        def trust_pass(p, name, tokens, at, real):
            if getattr(p, "matches", None) is not None:
                position = p.memory.values["out_" + late.queues(p.c, p.d.config.layers)[0]]
                position[0, 0, :2] = divmod(at - p.matches, late.DIGIT)
            out = original(p, name, tokens, at, real)
            p.matches = None
            if name == "verify":
                best = out["logits"].reshape(p.w, -1).argmax(-1)
                p.matches = next((i for i in range(1, p.w) if tokens[i] != best[i - 1]), p.w)
            return out

        with mock.patch.object(Passes, "call", trust_pass), self.assertRaisesRegex(Differs, "verify at position 21"):
            prove()

    def test_order(self):
        def reverse(call, rows, indices):
            return call.g.gather(rows, call.g.integers(range(call.g.shapes[indices][1] - 1, -1, -1)), 1)
        with mock.patch.object(late.LateDrafted, "select_rows", reverse), self.assertRaises(Differs):
            prove()

    def test_residual(self):
        original = late.LateDrafted.residual

        def full(call, layer, matrix, rows, gates):
            return original(call, layer, matrix, call.g.sub.operators[-1].inputs[0], gates)

        with mock.patch.object(late.LateDrafted, "residual", full), self.assertRaises(Differs):
            prove()
        with mock.patch.object(late, "RESET", late.HOLD), self.assertRaises(Differs):
            prove()

    def test_unbound(self):
        original = late.LateDrafted.exchange

        def read(call, rows, shape):
            y = original(call, rows, shape)
            return call.g.add(y, list(call.inputs.values())[-1])

        with mock.patch.object(late.LateDrafted, "exchange", read), self.assertRaisesRegex(Refused, "unbound"):
            prove()

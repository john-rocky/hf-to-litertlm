"""A full prompt and a short cache, even when two axes have the same written length."""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_late import BASE, DSPARK, prove, weights

from fast import operators, parallel, prove as comparison, prove_drafts, read_lm
from fast.container import Source
from fast.decoder import write_graph
from fast.errors import Refused
from fast.gated_delta import update
from fast.graph import BOOL, OP
from fast.lengths import Unsure, settled, short_cache
from fast.old_graph import Model
from fast.prove_new import as_the_graph_holds_it, prove_graph, stand_in_by_name
from fast.proof_math import corrections, product, projection, sigmoid
from fast.reference import decoder

TOKENS = 64
LANGUAGE = replace(BASE, heads=8, linear_heads=6, linear_value=16)
ROOMS = (TOKENS * LANGUAGE.heads // LANGUAGE.kv_heads, TOKENS * LANGUAGE.linear_heads)


class LinearCache(unittest.TestCase):
    def test_old_files(self):
        import tiny_file
        from test_recurrent import Linear

        class RepeatedMask(Linear):
            def attention(self, x, layer):
                if self.t == 112 and layer == 2:
                    g, concat = self.g, self.g.concat

                    def repeat(parts, axis):
                        if parts != [self.mask] * 4:
                            return concat(parts, axis)
                        shape = (1, 1, 4 * self.t, self.s["cache"])
                        mask = g.reshape(concat(parts, 1), *shape)
                        if self.fault == "unhide":
                            return g.mul(mask, g.floats(0, []))
                        if self.fault == "exchange":
                            return g.reshape(g.transpose(mask, 0, 1, 3, 2), *shape)
                        return mask

                    g.concat = repeat
                return super().attention(x, layer)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tiny_file, "_Decoder", RepeatedMask), \
                mock.patch.object(parallel, "workers", return_value=1):
            for room in (4 * 112, 2 * 112):
                for fault in ("", "unhide", "exchange"):
                    with self.subTest(room=room, fault=fault):
                        path = Path(folder, f"room{room}{fault}.litertlm")
                        tiny_file.write_tiny_file(path, cache=room, layers=4, heads=8, hidden=64, prompts=(112,),
                                                  custom=True, prefix="", key=128, damage="prefill_112", fault=fault)
                        old = read_lm.read(path)
                        if fault:
                            with self.assertRaisesRegex(Refused, "difference"):
                                old.prove()
                        else:
                            with mock.patch.object(read_lm, "prove", wraps=read_lm.prove) as calls:
                                old.prove()
                            tried = [(call.args[1].cache, call.args[4]) for call in calls.call_args_list if call.args[0].name == "prefill_112"]
                            self.assertEqual(tried, [(179, 3), (179, room - 112)])

    def test_block_state(self):
        rng = np.random.default_rng(46)
        for t in (1, 32, 33, 1024):
            q, k, v = rng.normal(size=(3, t, 3, 128)) * .08
            take = rng.random((t, 3))
            keep = np.exp(-.001 * take)
            keep[t//2, 0] = 0
            take[::5, 1], keep[::5, 1] = 0., 1.
            state = rng.normal(size=(3, 128, 128))
            inputs = q, k, v, take, keep, state
            for expected, made in zip(update(*inputs), corrections(*inputs), strict=True):
                np.testing.assert_allclose(made, expected, rtol=1e-12, atol=1e-13)

    def test_batched_arithmetic(self):
        rng = np.random.default_rng(2)
        x, rows = rng.normal(size=(64, 6)), rng.normal(size=(4096, 6))
        out = np.empty((64, 8192))
        projection(x, rows, out[:, 4096:])
        y = out[:, 4096:]
        np.testing.assert_allclose(y, x @ rows.T, rtol=1e-13, atol=1e-14)
        for z in (y, y.T):
            np.testing.assert_array_equal(sigmoid(z), 1 / (1 + np.exp(-z)))
            np.testing.assert_array_equal(sigmoid(z, silu=True), z / (1 + np.exp(-z)))
        a, b = rng.normal(size=(3, 2, 128, 64)), rng.normal(size=(2, 128, 128))
        a = a.swapaxes(-1, -2)
        np.testing.assert_allclose(product(a, b), a @ b, rtol=1e-13, atol=1e-13)

    def test_real_boundary(self):
        from test_drafted import LANGUAGE as plain, shapes

        c = replace(plain, layers=1, cache=8192, head_dim=128, heads=8)
        w = comparison.Weights(shapes(c))
        where = np.arange(c.cache - 3, c.cache)
        rng = np.random.default_rng(45)
        mask = rng.random((3, c.cache)) < .5
        h = rng.normal(size=(3, c.hidden))

        def scores(proof):
            before = comparison.Slots(c, None)
            return list(decoder(c, w, h, where, where, mask, before.keys, before.values, proof=proof))[-1]

        np.testing.assert_allclose(scores(True), scores(False), rtol=1e-12, atol=1e-13)

    def test_own_length(self):
        for room in ROOMS:
            c = replace(LANGUAGE, cache=room)
            sizes = short_cache(c, TOKENS)
            self.assertIsInstance(sizes[room], Unsure)
            graph = write_graph(c, "max", (16, TOKENS))
            with self.subTest(room=room), mock.patch.object(parallel, "workers", return_value=1), \
                    mock.patch.object(read_lm, "prove", wraps=read_lm.prove) as calls, \
                    mock.patch.object(read_lm, "prove_padded", wraps=read_lm.prove_padded) as padded:
                prove_graph(graph, c, weights(c))
                for runs, index in ((calls, 1), (padded, 2)):
                    tried = {(call.args[0].name, read_lm.len_of(call.args[0]), call.args[index].cache)
                             for call in runs.call_args_list}
                    self.assertIn(("prefill_64", TOKENS, sizes[room]), tried)
                    self.assertTrue(all(slots < room for _, _, slots in tried))
                self.assertTrue(any(call.args[4] == room - 1 for call in calls.call_args_list))

    def test_second_draw(self):
        """In 16 bits a deep model runs again where single rows cross the line, and the same row may not cross it twice."""
        from fast import padded

        c, graph, true = LANGUAGE, write_graph(LANGUAGE, "max", (16,)), padded.run

        def spoiled(lost):
            calls = []

            def run(sub, *more, **names):
                out = true(sub, *more, **names)
                if names.get("half_width"):
                    calls.append(sub)
                    at = next(n for n, x in enumerate(out) if x.ndim == 4 and x.shape[1] == c.linear_heads)
                    out[at] = out[at].copy()
                    for row in lost(len(calls)):
                        out[at][0, 2, row] = 0
                return out

            return run

        draws = []
        for first, lost, passes in ((c.layers, lambda call: [5], False), (0, lambda call: [5], False),  # a prompt and the token behind it = two calls a draw
                                    (0, lambda call: [5 if call < 3 else 6], True), (0, lambda call: range(40), False)):
            model = Model(Source(graph))
            w = weights(c).quiet(c)
            tried = mock.patch.object(padded, "prompt_tokens", wraps=padded.prompt_tokens)
            with self.subTest(first=first, passes=passes), mock.patch.object(padded, "DEEP", first), mock.patch.object(padded, "run", spoiled(lost)), tried as tokens:
                both = model.signature("prefill_16"), model.signature("decode"), c, w, stand_in_by_name(w)
                if passes:
                    self.assertLess(padded.prove_padded(*both)[0], 1e-11)
                else:
                    self.assertRaisesRegex(Refused, "running state .* 16 bits", padded.prove_padded, *both)
                draws.append(sum(call.args[-1] == " again" for call in tokens.call_args_list))
        self.assertEqual(draws, [0, 1, 1, 0])  # many rows at once need no second look

    def test_wrong_masks(self):
        right = operators.mask_rows

        def wrong(g, mask, group):
            if g.shapes[mask][2] != TOKENS:
                return right(g, mask, group)
            rows = right(g, mask, group)
            if exchange:
                # Interleave heads and tokens instead of grouping them by head.
                shape = g.shapes[rows]
                parts = g.reshape(rows, [1, group, TOKENS, shape[-1]])
                return g.reshape(g.transpose(parts, [0, 2, 1, 3]), shape)
            return g.op(OP.LOGICAL_OR, [rows, g.constant([True], [1], BOOL)], g.shapes[rows], BOOL)

        for room in ROOMS:
            c = as_the_graph_holds_it(replace(LANGUAGE, cache=room))
            for exchange in (False, True):
                with self.subTest(room=room, exchange=exchange), mock.patch.object(operators, "mask_rows", wrong):
                    graph = write_graph(c, "max", (TOKENS,))
                    for sizes in (short_cache(c, TOKENS), {}):
                        trial = Model(Source(graph), sizes=sizes).signature("prefill_64")
                        few = replace(c, cache=sizes.get(room, room))
                        w = weights(c).quiet(c)
                        with self.assertRaisesRegex(Refused, "difference"):
                            read_lm.prove(trial, few, w, stand_in_by_name(w), 3)
                    with self.assertRaises(Refused):
                        prove_graph(graph, c, weights(c))

    def test_draft_caches(self):
        for room in ROOMS:
            c = replace(LANGUAGE, cache=room, hidden=room)
            d = replace(DSPARK, config=replace(DSPARK.config, cache=room, hidden=room))
            with self.subTest(room=room), mock.patch.object(prove_drafts, "Passes", wraps=prove_drafts.Passes) as calls:
                prove(c, d, lengths=(16, TOKENS))
                self.assertEqual([call.args[2].cache for call in calls.call_args_list], [83, 131])

    def test_stride(self):
        sizes = {256: 131}
        target = (1, 1, 256, 256)
        for shape, actual, expected in (
            ((1, 4, 64, 256), (1, 4, 64, 131), (1, 1, 256, 131)),
            ((1, 256, 4, 64), (1, 131, 4, 64), (1, 1, 131, 256)),
        ):
            self.assertEqual(settled(target, 256 * 131, sizes, (shape, actual)), expected)
        with self.assertRaises(Refused):
            settled(target, 256 * 131, sizes, ((4, 256, 64), (4, 131, 64)))

    def test_saved_plain_run(self):
        c = as_the_graph_holds_it(replace(LANGUAGE, cache=256))
        w = weights(c).quiet(c)
        saved = comparison.References(w)

        def check(config=c, model=w, start=3, **options):
            graph = write_graph(config, "max", (4,))
            s = Model(Source(graph)).signature("prefill_4")
            return comparison.prove(s, config, model, stand_in_by_name(model), start, references=saved, **options)

        with mock.patch.object(comparison, "decoder", wraps=comparison.decoder) as plain, \
                mock.patch.object(comparison, "run", wraps=comparison.run) as simulated:
            first = check()
            self.assertEqual(check(), first)
            self.assertEqual((plain.call_count, simulated.call_count), (1, 2))
            for i, other in enumerate((dict(used=True), dict(start=4), dict(limit=1e-10),
                                       dict(model=weights(c).quiet(c)), dict(config=replace(c, theta=20000.0, max_timescale=20000.0))), 2):
                with self.subTest(change=list(other)):
                    check(**other)
                    self.assertEqual(plain.call_count, i)
            self.assertEqual(check(), first)
            self.assertEqual((plain.call_count, simulated.call_count), (6, 8))

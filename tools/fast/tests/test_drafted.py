"""Graphs with a draft model inside: small ones of every kind against a plain decoder and a plain draft model, and faults that this comparison has to find.

    python -m unittest tests.test_drafted"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from fast import contract, drafted  # noqa: E402
from fast.container import Source  # noqa: E402
from fast.drafted import Drafted, write_drafted  # noqa: E402
from fast.drafter import Drafter  # noqa: E402
from fast.errors import Differs  # noqa: E402
from fast.graph import FLOAT32, INT32, OP, Model  # noqa: E402
from fast.hand_out import hand_out, no_vectors  # noqa: E402
from fast.old_graph import Model as Read  # noqa: E402
from fast.prove import Weights  # noqa: E402
from fast.prove_drafts import prove_drafts, stand_ins  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.simulate import run  # noqa: E402

N, V = 64, 1300
LANGUAGE = Config(layers=4, hidden=N, heads=4, kv_heads=2, head_dim=16, ffn=96, vocab=V, cache=256, theta=1e4, norm_eps=1e-6, prefill_input="tokens", decode_input="tokens")
LAYERS = Config(layers=2, hidden=N, heads=8, kv_heads=4, head_dim=8, ffn=80, vocab=V, cache=256, theta=5e5, norm_eps=1e-5, qk_norm="before")
DSPARK = Drafter(LAYERS, "dspark", (0, 2), 5, 7, rank=12, causal=(False, False), windows=(0, 0))
DFLASH = Drafter(LAYERS, "dflash", (1, 2), 6, 9, causal=(True, True), windows=(10, 10))


def shapes(c):
    n, q, k = c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim
    found = {"embed": (c.vocab, n), "head": (c.vocab, n), "norm": (1, n)} | ({"back": (n, n)} if c.back else {})
    for i in range(c.layers):
        found |= {f"{i}.{r}": s for r, s in dict(in_norm=(1, n), post_norm=(1, n), q=(q, n), k=(k, n), v=(k, n), o=(n, q), gate=(c.ffn, n), up=(c.ffn, n), down=(n, c.ffn)).items()}
        if c.qk_norm != "none":
            found |= {f"{i}.qn": (1, c.head_dim), f"{i}.kn": (1, c.head_dim)}
    return found


def made(c=LANGUAGE, d=DSPARK, drafts=4, form="max", check="one_operator", prompts=(16,)):
    return write_drafted(c, form, list(prompts), d, drafts, check)


def proved(c=LANGUAGE, d=DSPARK, drafts=4, *more):
    graph = made(c, d, drafts, *more)
    return graph, prove_drafts(graph, c, d, drafts, stand_ins(Weights(shapes(c)), d))


class Proof(unittest.TestCase):
    def test_kernel_settings_in_each_graph(self):
        from fast.errors import Refused
        from fast.graph import Graph

        composite = Graph.composite
        for graph, kind, key in (("prefill_4", "odml.rope", "max_timescale"), ("prefill_16", "odml.rms_norm", "epsilon"),
                                 ("decode", "odml.cache_update", "head_size"), ("verify", "odml.qkv_norm_rope", "num_heads")):
            def wrong(g, name, inputs, shapes, settings, body):
                if g.sub.name == graph and name == kind and (graph != "verify" or settings[key] == LAYERS.heads):
                    settings = settings | {key: settings[key] * 2}
                return composite(g, name, inputs, shapes, settings, body)

            with self.subTest(graph=graph), mock.patch.object(Graph, "composite", wrong), self.assertRaisesRegex(Refused, graph):
                proved(replace(LANGUAGE, cache=68), DSPARK, 4, "max", "one_operator", (4, 16))

    def test_positive_rotation_bases(self):
        for base in (1., .5):
            with self.subTest(base=base):
                d = replace(DSPARK, config=replace(LAYERS, theta=base, max_timescale=base))
                self.right(replace(LANGUAGE, cache=68), d)

    def test_rotation_base_names(self):
        from fast import attributes, decoder
        from fast.errors import Refused

        s = Read(Source(decoder.write_graph(LANGUAGE, "published", [4]))).signature("decode")
        op = next(o for o in s.graph.operators if o.kind == "odml.rope")
        a = op.attributes
        a["base"] = a["max_timescale"]
        attributes.compare(s, LANGUAGE)
        a["base"] *= 2
        with self.assertRaisesRegex(Refused, "base"):
            attributes.compare(s, LANGUAGE)
        del a["max_timescale"]
        with self.assertRaisesRegex(Refused, "base"):
            attributes.compare(s, LANGUAGE)
        a["base"] /= 2
        attributes.compare(s, LANGUAGE)

    def test_wide_second_prompt(self):
        d = replace(DFLASH, block=100, windows=(0, 0))
        self.right(replace(LANGUAGE, cache=124), d, 4, "max", "one_operator", (100,))

    def test_padded_positions(self):
        def check(graph, inputs, *args, **kwargs):
            by_name = {t.name: x for t, x in zip(graph.inputs, inputs)}
            if "input_pos" in by_name:
                pos = by_name["input_pos"].ravel()
                real = by_name["param_tensor"].ravel()[1] - pos[0]
                np.testing.assert_array_equal(pos[real:], 0)
                self.assertFalse(by_name["mask"][0, 0, real:].any())
            return run(graph, inputs, *args, **kwargs)

        with mock.patch("fast.prove_drafts.run", check), mock.patch("fast.prove_verify.run", check):
            self.right(replace(LANGUAGE, cache=68))

    def test_written_rotation(self):
        for parts in (("prompt",), ("decode",), ("prompt", "decode")):
            with self.subTest(parts=parts):
                self.right(LANGUAGE, DSPARK, 4, {"form": "max", **{part: dict(rotation="written") for part in parts}})

    def test_two_products_for_language_layers_even_with_pairs(self):
        form = dict(form="max", prompt=dict(attention="two_products"))
        for check in ("one_operator", "pairs", "rows"):
            graph, worst = proved(LANGUAGE, DSPARK, 4, form, check)
            self.assertLess(worst, 1e-12)
            model = Read(Source(graph))
            self.assertEqual(contract.broken(model), [])
            verify = model.signature("verify")
            products = [op.inputs[1] for op in verify.graph.operators if op.kind == "odml.runtime_bmm"]
            for layer in range(LANGUAGE.layers):
                for kind in "kv":
                    self.assertIn(verify.outputs[f"kv_cache_{kind}_{layer}"], products)
            rows = [op.inputs[0].shape[2] for op in verify.graph.operators if op.kind == "odml.sdpa_transposed"]
            self.assertEqual(rows, {"pairs": [2, 2, 1] * 2, "one_operator": [5, 5], "rows": [10, 10]}[check])

    def right(self, *arguments):
        graph, worst = proved(*arguments)
        self.assertLess(worst, 1e-12)
        self.assertEqual(contract.broken(Read(Source(graph))), [])

    def test_fixed_sizes(self):
        d = replace(DSPARK, config=replace(LAYERS, cache=4096, layers=4, head_dim=128), causal=(False,) * 4, windows=(0,) * 4)
        self.right(replace(LANGUAGE, cache=4096), d)
        for key in ("mask", "short", "rank"):
            with self.subTest(key=key):
                self.right(LANGUAGE, replace(DSPARK, **{key: LANGUAGE.cache}))

    def test_stretched(self):
        from fast import decoder
        from fast.errors import Refused
        from fast.graph import frequencies

        f = frequencies(500000., 16)
        f[4:] /= 8
        waves = decoder.waves_of_slots

        def wrong(*args):
            cosine, sine = waves(*args)
            cosine[-1, 0] += .1
            return cosine, sine

        for norm in ("none", "before"):
            c = replace(LANGUAGE, frequencies=tuple(f.tolist()), qk_norm=norm)
            self.right(c)
            with mock.patch.object(decoder, "waves_of_slots", wrong), self.assertRaisesRegex(Refused, "frequencies"):
                proved(c)

    def test_passing_norm(self):
        from fast import forms, operators
        from fast.prove import PASSING

        c = replace(LANGUAGE, passing_norm=True)
        form = forms.choose(c, "", 8)[0]
        self.assertLess(proved(c, DSPARK, 4, form)[1], PASSING)
        graph = bytearray(made(c, DSPARK, 4, form))
        op = next(o for o in Read(Source(bytes(graph))).signature("decode").graph.operators if o.kind == "odml.qkv_norm_rope")
        gain = np.frombuffer(graph, "<f4", c.head_dim, op.inputs[2].place[0])
        gain[0] += operators.PASS
        with self.assertRaises(Differs):
            prove_drafts(bytes(graph), c, DSPARK, 4, stand_ins(Weights(shapes(c)), DSPARK))

    def test_passing_norm_with_one_gain_a_step_off(self):
        from fast import forms

        # 16 bits have a number every 32 around the gain. No smaller fault can stand in a file.
        c = replace(LANGUAGE, passing_norm=True)
        graph = bytearray(made(c, DSPARK, 4, forms.choose(c, "", 8)[0]))
        op = next(o for o in Read(Source(bytes(graph))).signature("verify").graph.operators if o.kind == "odml.qkv_norm_rope")
        np.frombuffer(graph, "<f4", c.head_dim, op.inputs[3].place[0])[0] += 32
        with self.assertRaises(Differs) as caught:
            prove_drafts(bytes(graph), c, DSPARK, 4, stand_ins(Weights(shapes(c)), DSPARK))
        self.assertGreater(caught.exception.difference, 1e-5)

    def test_partial_base(self):
        from fast import attributes, decoder
        from fast.errors import Refused
        from fast.graph import frequencies

        for base in (1e12, 1e24, 1e28):
            f = frequencies(float(np.float32(base)), 128)
            f[16:] = 0
            c = replace(LANGUAGE, head_dim=128, frequencies=tuple(f.tolist()), frequency_layers=(0,), qk_norm="before")
            s = Read(Source(decoder.write_graph(c, "max", [4]))).signature("decode")
            attributes.compare(s, c)
            op = next(o for o in s.graph.operators if o.attributes.get("proportion") == .25)
            op.attributes["max_timescale"] *= 2
            with self.assertRaisesRegex(Refused, "max_timescale"):
                attributes.compare(s, c)

    def test_dspark_with_prompts_of_many_lengths(self):
        self.right(LANGUAGE, DSPARK, 4, "max", "one_operator", (4, 16, 64, 100))

    def test_follow_up_for_each_shortened_prompt(self):
        seen = {}

        def record(graph, *args, **kwargs):
            model = graph.model
            for name in ("prefill_64", "prefill_100", "decode", "verify"):
                if graph is model.signature(name).graph:
                    seen.setdefault(model, set()).add(name)
                    break
            return run(graph, *args, **kwargs)

        with mock.patch("fast.prove_drafts.run", record):
            self.right(LANGUAGE, DSPARK, 4, "max", "one_operator", (64, 100))
        self.assertCountEqual(seen.values(), [{prompt, "decode", "verify"} for prompt in ("prefill_64", "prefill_100")])

    def test_dspark_in_pairs_with_a_window(self):
        self.right(LANGUAGE, replace(DSPARK, windows=(9, 0)), 5, "rows", "pairs")

    def test_dspark_with_a_short_list(self):
        self.right(LANGUAGE, replace(DSPARK, short=300), 3)

    def test_dspark_that_reads_the_last_layer(self):
        self.right(LANGUAGE, replace(DSPARK, taps=(3,)), 1)

    def test_dspark_in_a_model_with_a_spread_state(self):
        self.right(replace(LANGUAGE, back=True, embed_scale=12.0, norm_groups=4, qk_norm="before"), replace(DSPARK, back=True, table_scale=1 / 12), 4)

    def test_dflash(self):
        self.right(LANGUAGE, DFLASH, 4, "max", "one_operator", (16, 64, 128))  # 128 tokens for 2 query heads of a key head are as many as the cache has slots

    def test_dflash_with_a_short_list_in_pairs(self):
        self.right(LANGUAGE, replace(DFLASH, short=300, causal=(False, True), windows=(12, 0)), 5, "products", "pairs")

    def test_what_can_not_be_asked_for(self):
        for words, d, drafts, check in (("writes 1 to 5 drafts", DSPARK, 6, "pairs"), ("writes 1 to 6 drafts", replace(DSPARK, block=9), 7, "pairs"), ("is not one of", DSPARK, 4, "x")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                made(d=d, drafts=drafts, check=check)
        with self.assertRaisesRegex(ValueError, "look their tokens up themselves"):
            made(replace(LANGUAGE, decode_input="embeddings"))


class Faults(unittest.TestCase):
    """What is wrong in a graph has to be seen in the scores, in a cache or in the drafts."""

    def found(self, name, wrong, d=DSPARK, words="drafts|scores|keys"):
        with mock.patch.object(Drafted, name, wrong), self.assertRaisesRegex(Differs, words):
            proved(LANGUAGE, d)

    def test_truncated_block(self):
        with mock.patch.object(Drafter, "rows", lambda d, count: count), self.assertRaisesRegex(Differs, "scores of the drafts"):
            proved()

    def test_the_first_wrong_draft_counts_and_not_the_last(self):
        def judged(self, scores):
            g, w = self.g, self.t
            best = self.largest(scores, 2)
            wrong = g.op(OP.NOT_EQUAL, [g.slice(best, [0, 0], [1, w - 1]), g.slice(self.inputs["tokens"], [0, 1], [1, w - 1])], [1, w - 1], drafted.BOOL)
            weight = g.multiply(g.cast(wrong), g.constant(np.arange(2, w + 1), [1, w - 1]))
            kept = self.largest(g.concat([weight, g.constant([[0.5]], [1, 1])], 1), 1)
            return g.reshape(self.picked(g.reshape(best, [1, w, 1]), kept, 1), [1]), kept

        self.found("judged", judged)

    def test_the_rows_of_wrong_drafts_are_hidden(self):
        views = Drafted.views

        def seen(self, b, first, kept):
            return views(self, b, first, self.plus(kept, self.g.integers([1]), [1]))

        self.found("views", seen)

    def test_the_caches_of_the_draft_model_are_written_by_a_prompt(self):
        context = Drafted.context

        def lost(self, taps):
            return context(self, taps if self.kind == "verify" else self.g.multiply(taps, self.g.number(0.5)))

        self.found("context", lost)

    def test_the_draft_in_front_shifts_the_scores(self):
        self.found("shifted", lambda self, anchor, scores: self.largest(scores, 2))

    def test_the_vector_of_the_masked_places(self):
        wrong = replace(DSPARK, mask=8)
        graph = made(d=wrong)
        with self.assertRaisesRegex(Differs, "scores of the drafts"):
            prove_drafts(graph, LANGUAGE, DSPARK, 4, stand_ins(Weights(shapes(LANGUAGE)), DSPARK))

    def test_the_layers_that_it_reads(self):
        graph = made(d=replace(DSPARK, taps=(1, 2)))
        with self.assertRaisesRegex(Differs, "scores of the drafts"):
            prove_drafts(graph, LANGUAGE, DSPARK, 4, stand_ins(Weights(shapes(LANGUAGE)), DSPARK))


class Conditions(unittest.TestCase):
    """What a GPU is told about the rows of the block, which stand behind those of the pass."""

    def broken(self, name, wrong):
        with mock.patch.object(Drafted, name, wrong):
            return {b.check for b in contract.broken(Read(Source(made())))}

    def test_the_range_of_the_block(self):
        views = Drafted.views

        def short(self, b, first, kept):
            return views(self, b, first, kept)[0], self.live

        self.assertIn("live_range", self.broken("views", short))


class HandOut(unittest.TestCase):
    def test_the_drafts_come_out_one_by_one(self):
        for vocab, drafts in ((1300, 4), (150000, 6), (700, 1)):
            words = np.random.default_rng(1).integers(0, vocab, drafts)
            model, wide = Read(Source(hand_out(vocab, drafts))), drafted.width(drafts)
            graph = model.signature("serving_default")
            row = np.zeros(wide)
            row[: 2 * drafts] = np.stack([words // 512, words % 512], 1).reshape(-1)
            given = np.concatenate([np.full(wide, 0.25), row]).reshape(1, 1, -1)
            for word in words:
                seen = {}
                names = {id(t): name for name, t in graph.outputs.items()}
                ports = {id(t): name for name, t in graph.inputs.items()}
                inputs = [given if ports[id(t)] == "activations" else np.array([3]) for t in graph.graph.inputs]
                run(graph.graph, inputs, lambda tensor: None, watch=lambda t, x, seen=seen, names=names: seen.update({names[id(t)]: x}) if id(t) in names else None, keep=False)
                self.assertEqual(int(seen["logits"].reshape(-1).argmax()), word)
                given = np.concatenate([np.zeros((1, 1, wide)), seen["projected_activations"].reshape(1, 1, -1)], 2)

    def test_the_vectors_that_nobody_reads(self):
        graph = Read(Source(no_vectors(4))).signature("serving_default")
        self.assertEqual({n: t.shape for n, t in {**graph.inputs, **graph.outputs}.items()}, {"tokens": (1, 1), "embeddings": (1, 1, 8)})


class Operators(unittest.TestCase):
    def test_the_first_of_two_largest_numbers(self):
        """The runtime takes the first one as well, and so does the kernel for a GPU."""
        model = Model()
        g = model.graph("main")
        x = g.tensor([1, 1, 5], FLOAT32, "x")
        made_ = Drafted.largest(type("Holder", (), {"g": g, "whole": lambda self, code, inputs, shape, options=None: g.op(code, inputs, shape, INT32, options)})(), x, 2)
        model.signature(g, {"x": x}, {"y": made_})
        graph = Read(Source(model.serialize())).signature("main").graph
        seen = []
        run(graph, [np.array([[[1.0, 3.0, 2.0, 3.0, 0.0]]])], lambda tensor: None, watch=lambda t, value: seen.append(value), keep=False)
        self.assertEqual(int(np.ravel(seen[-1])[0]), 1)


if __name__ == "__main__":
    unittest.main()

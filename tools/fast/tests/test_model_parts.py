"""Parts that a decoder may have, each without the others: a gate behind each head, layers that see only a window of the last tokens, two rotations of
which one turns a part of each head, a feed-forward part with GELU, norms that take the mean away, and a feed-forward part beside the attention
instead of behind it (Cohere's Compass has the last two). For each part alone, and for all together: the graph writer writes it in every form, the
proof sees it when it is wrong, and the reader finds it in an old file. No model, no download; about three minutes.

    python -m unittest tests.test_model_parts        or        python tests/test_model_parts.py"""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import _Graph, write_tiny_file  # noqa: E402

from fast import decoder, operators, read_lm, report, rewrite  # noqa: E402
from fast.container import Source  # noqa: E402
from fast.contract import OTHER, UNREAD, broken  # noqa: E402
from fast.decoder import Call, write_graph  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import OP, filled, frequencies, tfl  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.parts import FORMS  # noqa: E402
from fast.prove import Weights  # noqa: E402
from fast.read_hf import shapes  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.record import Config  # noqa: E402

SLOW = tuple(float(x) for x in frequencies(5e6, 8))  # for the first 8 of the 16 numbers of a head
PLAIN = Config(layers=3, hidden=64, heads=8, kv_heads=2, head_dim=16, ffn=96, vocab=50, cache=40, theta=1e4, norm_eps=1e-6)
PARTS = {
    "head gates": dict(head_gates=True),
    "window": dict(window=12, window_layers=(0, 2)),
    "two rotations": dict(frequencies=SLOW, frequency_layers=(1,)),
    "gelu": dict(activation="gelu"),
    "side by side": dict(side_by_side=True),
    "centered norms": dict(centered_norms=True),
}
MODELS = {name: replace(PLAIN, **fields) for name, fields in PARTS.items()} | {"all": replace(PLAIN, **{k: v for x in PARTS.values() for k, v in x.items()})}


# Faults of the writer, each in one place


def of_another_head(right):
    return lambda call, y, gate: right(call, y, call.g.gather(gate, call.g.integers(np.roll(np.arange(call.c.heads), 1)), 2))


def silu_for_sigmoid(right):
    def gate(call, x, name):
        y = call.linear(x, name + "head_gate", call.c.heads)
        return call.g.multiply(y, call.g.each(OP.LOGISTIC, y))

    return gate


def of_twice_the_input(right):
    return lambda call, x, name: right(call, call.g.multiply(x, call.g.number(2)), name)


def only_for_one_token(right):
    return lambda call, near: right(call, near and call.decode)


def with_tanh(right):
    return lambda g, gate, kind: g.each(OP.GELU, gate, filled(tfl.GeluOptionsT(), approximate=True))


def of_what_came_last(change=lambda call, h, name: h):
    """The feed-forward part reads the hidden state behind the attention, the last tensor that was made."""
    return lambda right: lambda call, x, name: right(call, change(call, len(call.g.shapes) - 1, name), name)


def of_the_first_layer(right):
    first = {}
    return lambda call, x, name: right(call, first.setdefault(id(call), x), name)


def norm_of(top=lambda g, x, y, mean: y, inside=lambda x, y: y, epsilon=lambda g, x, e: g.number(e), reshaped=False):
    """A layer norm written once more, top / sqrt(mean(inside^2) + epsilon) * gain, so that one thing in it can be changed. `reshaped`: the second mean loses
    its axis and gets it back in front of the root."""

    def norm(g, x, gain, e):
        mean = lambda t, keep=True: g.op(OP.MEAN, [t, g.integers([2])], g.shapes[t][:-1] + [1] * keep, options=filled(tfl.ReducerOptionsT(), keepDims=keep))
        middle = mean(x)
        y = g.subtract(x, middle)
        squares = g.multiply(inside(x, y), inside(x, y))
        added = g.add(mean(squares, not reshaped), epsilon(g, x, e))
        root = g.each(OP.RSQRT, g.reshape(added, g.shapes[middle]) if reshaped else added)
        return g.multiply(g.multiply(top(g, x, y, middle), root), gain)

    return lambda right: norm


# What is wrong with a part: a graph of another model, or a fault of the writer (where, what, the fault)
WRONG = {
    "head gates": (dict(head_gates=False), (Call, "gated", of_another_head), (Call, "head_gate", silu_for_sigmoid), (Call, "head_gate", of_twice_the_input)),
    "window": (dict(window=11), dict(window=13), dict(window_layers=(0, 1, 2)), dict(window_layers=(0,)), dict(window_layers=(1,)), dict(window=0, window_layers=()),
               (Call, "allowed_slots", only_for_one_token)),
    "two rotations": (dict(frequency_layers=(0,)), dict(frequency_layers=(0, 2)), dict(frequency_layers=(0, 1, 2)), dict(frequencies=SLOW[:-1] + (0.0,)),
                      dict(frequencies=tuple(float(x) for x in frequencies(5e6, 16))), dict(frequencies=(), frequency_layers=())),
    "gelu": (dict(activation="silu"), (decoder, "activated", with_tanh)),
    "side by side": ((Call, "feed_forward", of_what_came_last()), (Call, "feed_forward", of_the_first_layer),
                     (Call, "feed_forward", of_what_came_last(lambda call, h, name: call.stream_norm(h, name + "in_norm")))),
    "centered norms": (dict(centered_norms=False), dict(norm_eps=1.1e-6), (decoder, "layer_norm", norm_of(top=lambda g, x, y, mean: x)),
                       (decoder, "layer_norm", norm_of(inside=lambda x, y: x))),
}


def proof(graph, config):
    weights = Weights({name: size if len(size) == 2 else (1, *size) for name, size in shapes(config).items()})
    return rewrite.prove_graph(graph, config, weights)


def breaks(graph):
    return [b for b in broken(Model(Source(graph))) if b.effect != OTHER]


class Writer(unittest.TestCase):
    def test_every_form(self):
        for name, config in MODELS.items():
            for form in FORMS:
                with self.subTest(name, form=form):
                    graph = write_graph(config, form, (8, 4))
                    self.assertLess(proof(graph, config), 1e-11)
                    self.assertEqual([str(b) for b in breaks(graph)], [])

    def test_wrong_graphs(self):
        """Each is refused in a model with this part alone, and in one with all of them."""
        for name, faults in WRONG.items():
            for config in (MODELS[name], MODELS["all"]):
                for fault in faults:
                    with self.subTest(name, fault=str(fault), all=config is MODELS["all"]):
                        if isinstance(fault, dict):
                            graph = write_graph(replace(config, **fault), "products", (8, 4))
                        else:
                            where, what, change = fault
                            with mock.patch.object(where, what, change(getattr(where, what))):
                                graph = write_graph(config, "products", (8, 4))
                        self.assertRaisesRegex(Refused, "not computed in the way|does not hold the cosine and sine|two halves of a head by different numbers", proof, graph, config)

    def test_a_window_in_a_long_cache(self):
        """The proof makes the cache short, but not shorter than the window, which may be more than half of it."""
        for cache in (1536, 512):
            c = replace(MODELS["window"], cache=cache, window=300)
            self.assertLess(proof(write_graph(c, "products", (8, 64)), c), 1e-11)
            wrong = {window: write_graph(replace(c, window=window), "products", (8, 64)) for window in (299, 301)}
            with mock.patch.object(Call, "allowed_slots", only_for_one_token(Call.allowed_slots)):
                wrong["only for one token"] = write_graph(c, "products", (8, 64))
            for window, graph in wrong.items():
                with self.subTest(cache=cache, window=window), self.assertRaises(Refused):
                    proof(graph, c)

    def test_a_long_cache_is_proven_on_a_short_one(self):
        """Also beside a table with a row for every position, and where a prompt has as many tokens as the window. Else a proof takes ten times as long."""
        right = read_lm.prove
        for cache in (1536, 512):
            c, slots = replace(MODELS["all"], cache=cache, window=300), []

            def watched(signature, few, *more, slots=slots, **named):
                slots.append(few.cache)
                return right(signature, few, *more, **named)

            with self.subTest(cache=cache), mock.patch.object(read_lm, "prove", watched):
                self.assertLess(proof(write_graph(c, "products", (8, 64, 300)), c), 1e-11)
                self.assertEqual(slots.count(cache), 2)  # one token where the window leaves slot zero, one at the end of the long cache
                self.assertLess(sorted(slots)[-3], 400)

    def test_a_window_that_real_scores_can_break(self):
        """Many exporters only take 10,000 from the scores outside a window. Some heads have real scores below that."""
        right, c = Call.allowed_slots, replace(MODELS["window"], heads=2)  # a mask with one row for each token

        def with_a_number(call, near):
            g, mask = call.g, right(call, False)
            return g.add(mask, g.select(call.in_window(), g.multiply(mask, g.number(0)), g.number(-1e4))) if near else mask

        with mock.patch.object(Call, "allowed_slots", with_a_number):
            graph = write_graph(c, "plain", (8, 4))
        self.assertRaisesRegex(Refused, "not computed in the way", proof, graph, c)

    def test_a_window_that_a_gpu_drops(self):
        """No proof can see this one, for it runs the bodies: told that it is causal, a GPU leaves the mask out, and with it the window."""
        with mock.patch.object(decoder, "sdpa", lambda g, q, k, v, mask, live, causal: operators.sdpa(g, q, k, v, mask, live, True)):
            graph = write_graph(MODELS["window"], "max", (8, 4))
        self.assertLess(proof(graph, MODELS["window"]), 1e-11)
        self.assertEqual({(b.check, b.where.split(",")[0]) for b in breaks(graph)}, {("causal_mask", n) for n in ("prefill_8", "prefill_4", "decode")})

    def test_a_norm_that_a_gpu_does_not_join(self):
        """No proof sees these either: they compute the same. A GPU makes one kernel of a layer norm, but only of these operators in this order, with no
        other reader and no reshape in between. Without it the squares of the hidden state are made in 16 bits."""
        c = MODELS["centered norms"]
        for name, change, where in (
            ("written once more", norm_of(), set()),
            ("the mean is read twice", norm_of(top=lambda g, x, y, mean: g.subtract(x, mean)), {"prefill_8", "prefill_4", "decode"}),
            ("a reshape in front of the root", norm_of(reshaped=True), {"prefill_8", "prefill_4", "decode"}),
            ("an epsilon for each token", norm_of(epsilon=lambda g, x, e: g.constant(np.full(g.shapes[x][:-1] + [1], e), g.shapes[x][:-1] + [1])), {"prefill_8", "prefill_4"}),
        ):
            with self.subTest(name):
                with mock.patch.object(decoder, "layer_norm", change(None)):
                    graph = write_graph(c, "max", (8, 4))
                self.assertLess(proof(graph, c), 1e-11)
                self.assertEqual({(b.check, b.effect, b.where) for b in breaks(graph)}, {("written_norm", UNREAD, name) for name in where})

    def test_sentences(self):
        for change, words in ((dict(window=5), "need each other"), (dict(window_layers=(1,)), "need each other"), (dict(window=5, window_layers=(3,)), "numbered from 0 to 2"),
                              (dict(activation="relu"), "is not one of silu, gelu"), (dict(frequencies=(0.5,) * 9, frequency_layers=(1,)), "8 pairs"), (dict(frequencies=SLOW), "8 pairs")):
            with self.subTest(**change), self.assertRaisesRegex(ValueError, words):
                replace(PLAIN, **change)
        for change, words in ((dict(frequencies=SLOW[:3], frequency_layers=(1,)), "of which 6 or 16 turn"), (dict(centered_norms=True, norm_groups=4), "norms take the mean away"),
                              (dict(side_by_side=True, norms_behind=True), "work side by side")):
            with self.subTest(**change), self.assertRaisesRegex(ValueError, words):
                write_graph(replace(PLAIN, **change), "max", (8,))


class Reader(unittest.TestCase):
    OLD = {  # how the maker of tiny files is told of each part, what the reader has to find, and what `look` has to say
        "window": (dict(windows={0: 40, 2: 40}), dict(window=40, window_layers=(0, 2)), "in 2 of 3 layers a token sees only the last 40 tokens"),
        "two rotations": (
            dict(partly={1: (8, 5e6)}),
            dict(frequency_layers=(1,), frequencies=tuple(np.float32(5e6 ** (-np.arange(4) / 4)).tolist())),
            "in 1 of 3 layers the heads turn by other frequencies, and 8 numbers of each instead of 16",
        ),
        "head gates": (dict(head_gates=True), dict(head_gates=True), "what each query head finds is multiplied by a gate of its own"),
        "gelu": (dict(activation="gelu"), dict(activation="gelu"), "the feed-forward part has GELU with the error function where most models have SiLU"),
        "side by side": (dict(side_by_side=True), dict(side_by_side=True), "the attention and the feed-forward part stand side by side behind one norm"),
        "centered norms": (dict(centered=True), dict(centered_norms=True), "the norms of the hidden state take the mean away first, as LayerNorm does"),
    }

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path, self.new = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))

    def old(self, *parts, **more):
        """An old file with these parts. The base is one whose frequencies need no rounding."""
        write_tiny_file(self.path, **{"layers": 3, "theta": 65536.0} | {k: v for p in parts for k, v in self.OLD[p][0].items()} | more)
        return self.path

    def test_a_file(self):
        plain = read(self.old()).config
        for parts in ((), *((name,) for name in self.OLD), tuple(self.OLD)):
            with self.subTest(parts=parts):
                plan = rewrite.Rewrite(self.old(*parts))
                c = plan.old.config
                said = [line for line in report.in_words(report.describe(plan)) if line.startswith("part ")]
                self.assertEqual(said, [f"part      {self.OLD[p][2]}" for p in parts])
                self.assertEqual(c, replace(plain, **{k: v for p in parts for k, v in self.OLD[p][1].items()}))
                self.assertEqual(plan.old.hides, -10000 if "window" in parts else None)
                self.assertEqual("feed_forward" in plan.form["decode"], "gelu" not in parts)
                self.new.unlink(missing_ok=True)
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                again = rewrite.Rewrite(self.new)
                np.testing.assert_allclose(again.old.config.frequencies, c.frequencies, rtol=1e-7)  # read back from a table, to the last digit or the one beside it
                self.assertEqual(replace(again.old.config, frequencies=c.frequencies), c)
                self.assertEqual((again.old.hides, again.before), (None, again.after))

    def test_scale_after_down(self):
        product = _Graph.product

        def scaled(g, x, name):
            y = product(g, x, name)
            return g.mul(y, g.floats(.22, [])) if name.endswith(".down") else y

        with mock.patch.object(_Graph, "product", scaled):
            old = read(self.old())
        self.assertLess(old.prove(), 1e-11)
        c, weights = old.config, old.stand_ins()[0]
        self.assertEqual(c.down_scale, float(np.float32(.22)))
        self.assertEqual(Config.from_dict(c.as_dict()), c)
        self.assertLess(rewrite.prove_graph(write_graph(c, "max", old.lengths), c, weights), 1e-11)
        with self.assertRaisesRegex(Refused, "keys of layer 1"):
            rewrite.prove_graph(write_graph(replace(c, down_scale=1.), "max", old.lengths), c, weights)

    def test_an_operator_for_each_rotation(self):
        """Some exporters turn the heads with odml.rope in every layer, and each operator names the base of its own layer. A GPU goes by that base, a CPU
        by the body: the reader has to tell which of the two rotations an operator is for, and whether it says so itself."""
        right, faults = Call.turn, {"none": (), "one of the second kind": (1,), "one of the first kind": (0,), "all alike": (1, 4)}

        def with_operators(told):
            """The writer of an old file: layers 1 and 4 turn the first 8 numbers of a head by the base 5,000,000. `told`: layers whose operators name the other base."""

            def turn(call, x):
                g, layer, second = call.g, len([n for n in call.outputs if n.startswith("kv_cache_k_")]), call.stretched
                own = replace(call.c, frequencies=(), frequency_layers=(), turned=8 if second else 0, theta=5e6 if second else 65536.0)
                own = replace(own, max_timescale={5e6: 65536.0, 65536.0: 5e6}[own.theta] if layer in told else own.theta)
                if not second:
                    return operators.rope(g, x, call.positions, own)
                front, rest = (g.slice(x, [0, 0, 0, 8 * at], [*g.shapes[x][:3], 8]) for at in (0, 1))
                return g.concat([operators.rope(g, front, call.positions, own), rest], 3)

            return turn

        self.old(layers=5, partly={1: (8, 5e6), 4: (8, 5e6)})
        for name, told in faults.items():
            with self.subTest(name):
                self.new.unlink(missing_ok=True)
                with mock.patch.object(Call, "turn", with_operators(told)), mock.patch.object(Call, "look_up_waves"), mock.patch.object(rewrite, "prove_graph", return_value=0.0):
                    rewrite.Rewrite(self.path, ("rotation.operator",)).write(self.new)
                old = read(self.new)
                self.assertEqual(sum(o.kind == "odml.rope" for o in old.decode.graph.operators), 2 * 5)
                self.assertEqual((old.config.theta, old.config.max_timescale, old.config.frequency_layers), (65536.0, 65536.0, (1, 4)))
                if told:
                    self.assertRaisesRegex(Refused, "odml.rope in .* says max_timescale = .*, and its body computes with", old.prove)
                else:
                    self.assertLess(old.prove(), 1e-11)
                    self.assertEqual(right, Call.turn)
                    self.assertLess(proof(write_graph(old.config, "products", (8,)), old.config), 1e-11)

    def test_side_by_side_behind_a_norm_each(self):
        """Such models exist. Every weight is found, and the proof has to see that the writer would put the feed-forward part behind the attention."""
        old = read(self.old(side_by_side="two norms"))
        self.assertFalse(old.config.side_by_side)
        self.assertRaisesRegex(Refused, "not computed in the way", old.prove)

    def test_a_prompt_longer_than_the_window(self):
        """The small file hides what lies a window behind a token and what lies a window ahead, as some exporters do."""
        for prompts, cache in ((16,), 128), ((40, 8), 2048):
            with self.subTest(prompts=prompts):
                old = read(self.old(windows={0: 12}, prompts=prompts, cache=cache))
                self.assertEqual((old.config.window, old.config.window_layers), (12, (0,)))
                self.assertLess(old.prove(), 1e-6)

    def test_a_prompt_as_long_as_the_cache(self):
        self.assertLess(read(self.old(cache=64, prompts=(64,))).prove(), 1e-6)

    def test_a_window_as_long_as_the_cache(self):
        self.assertEqual(read(self.old(windows={0: 512, 1: 600, 2: 512})).config, read(self.old()).config)

    def test_sentences(self):
        for changes, words in ((dict(windows={0: 40, 1: 41}), "a longer window of the last tokens than others"), (dict(activation="gelu_tanh"), "GELU with tanh"),
                               (dict(partly={0: (8, 5e6), 1: (8, 3e6)}), "more than two rows of frequencies"), (dict(head_gates="every number"), "a gate for every number")):
            with self.subTest(**changes), self.assertRaisesRegex(Refused, words):
                read(self.old(**changes))


if __name__ == "__main__":
    unittest.main()

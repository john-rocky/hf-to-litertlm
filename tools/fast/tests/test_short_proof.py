"""The proof of a graph with a long context runs on a short one, also where the length of the cache is another size of the model as well: then what a
number in a shape means is settled by the numbers that come to it. What is refused at full length has to be refused so too. No model, no download.

    python -m unittest tests.test_short_proof        or        python tests/test_short_proof.py"""
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_window import with_window  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import read_lm, rewrite  # noqa: E402
from fast.decoder import Call, write_graph  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import BOOL, OP, frequencies  # noqa: E402
from fast.lengths import settled  # noqa: E402
from fast.prove import Weights  # noqa: E402
from fast.read_hf import shapes  # noqa: E402
from fast.record import Config  # noqa: E402

SLOTS = 512
OWN = Config(layers=2, hidden=96, heads=8, kv_heads=2, head_dim=16, ffn=80, vocab=50, cache=SLOTS, theta=1e4, norm_eps=1e-6)
SLOW = tuple(float(x) for x in np.float32(frequencies(1e4, 16)) / np.float32([1, 1, 1, 1, 2, 4, 8, 8]))
MODELS = {  # what else the length of the cache is
    "nothing": OWN,
    "a row of all heads": replace(OWN, head_dim=64),  # Phi-4-mini, Ministral 3
    "a row of all heads and the width of the model": replace(OWN, head_dim=64, hidden=SLOTS),  # Olmo 3
    "the row of the feed-forward part": replace(OWN, ffn=SLOTS),
    "the rows of a table": replace(OWN, frequencies=SLOW),
    "all of these": replace(OWN, head_dim=64, hidden=SLOTS, ffn=SLOTS, frequencies=SLOW + SLOW[-1:] * 24),
}
LENGTHS = (128, 16, 4, 1)  # 128 tokens for each of the four query heads of a key head are as many again


def proof(graph, config, full=False):
    """The caches that were run. `full`: nothing is made short."""
    slots, right = [], read_lm.prove

    def watched(signature, few, *more, **named):
        slots.append(few.cache)
        return right(signature, few, *more, **named)

    weights = Weights({name: size if len(size) == 2 else (1, *size) for name, size in shapes(config).items()})
    as_it_is = mock.patch.multiple(read_lm, short_cache=lambda *a: {}, short_sizes=lambda *a: {}, rename=mock.Mock(side_effect=read_lm.NotAlike))
    with mock.patch.object(read_lm, "prove", watched), as_it_is if full else nullcontext():
        rewrite.prove_graph(graph, config, weights)
    return slots


def hides_a_slot(right):
    """Slot 5 is never read, whatever the mask says."""

    def slots(call, *more):
        g, mask = call.g, right(call, *more)
        return g.op(OP.LOGICAL_AND, [mask, g.constant(np.arange(call.c.cache) != 5, [1, 1, 1, call.c.cache], BOOL)], g.shapes[mask], BOOL)

    return slots


class ShortProof(unittest.TestCase):
    def test_prefix_and_window(self):
        import tiny_file
        from tiny_file import OP, TYPE

        class Prefix(tiny_file._Decoder):
            def near(self, count):
                g, slots = self.g, self.s["cache"]
                shape, every = [1, self.t, slots], g.ints(*range(slots))
                end = g.add(OP.SUB, [g.reshape(self.positions, 1, self.t, 1), g.ints(count)], [1, self.t, 1], TYPE.INT32, options="SubOptions")
                if comparison:
                    stop = g.add(OP.MINIMUM, [every, end], shape, TYPE.INT32)
                    start = g.add(OP.MINIMUM, [every, g.ints(1023)], [slots], TYPE.INT32)
                    last = g.add(comparison, [every, stop], shape, TYPE.BOOL)
                    first = g.add(comparison, [every, start], [slots], TYPE.BOOL)
                    if comparison == OP.EQUAL:
                        last = g.add(OP.LOGICAL_NOT, [last], shape, TYPE.BOOL)
                    else:
                        first = g.add(OP.LOGICAL_NOT, [first], [slots], TYPE.BOOL)
                else:
                    last = g.add(OP.GREATER, [every, end], shape, TYPE.BOOL)
                    first = g.add(OP.LESS, [every, g.ints(1024)], [slots], TYPE.BOOL)
                both = g.add(OP.LOGICAL_OR, [first, last], shape, TYPE.BOOL)
                return g.plus(g.add(OP.SELECT_V2, [both, g.floats(0, []), g.floats(-1e4, [])], shape, options="SelectV2Options"), self.mask)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "window.litertlm")
            sizes = dict(cache=2048, prompts=(256, 64, 16, 8), windows={0: 128, 1: 128})
            for comparison in (None, OP.EQUAL, OP.NOT_EQUAL):
                with self.subTest(comparison=comparison), mock.patch.object(tiny_file, "_Decoder", Prefix):
                    write_tiny_file(path, **sizes)
                    with self.assertRaisesRegex(Refused, "compares positions"):
                        rewrite.opened(path)
            write_tiny_file(path, **sizes)
            self.assertEqual(rewrite.opened(path).config.window, 128)

    def test_moving_window(self):
        import tiny_file
        from tiny_file import TYPE

        class Window(tiny_file._Decoder):
            def near(self, count):
                g, slots = self.g, self.s["cache"]
                shape, every = [1, self.t, slots], g.ints(*range(slots))
                end = g.add(OP.SUB, [g.reshape(self.positions, 1, self.t, 1), g.ints(count)], [1, self.t, 1], TYPE.INT32, options="SubOptions")
                if comparison != OP.GREATER:
                    end = g.add(OP.MINIMUM, [every, end], shape, TYPE.INT32)
                last = g.add(comparison, [every, end], shape, TYPE.BOOL)
                if comparison == OP.EQUAL:
                    last = g.add(OP.LOGICAL_NOT, [last], shape, TYPE.BOOL)
                return g.plus(g.add(OP.SELECT_V2, [last, g.floats(0, []), g.floats(-1e4, [])], shape, options="SelectV2Options"), self.mask)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tiny_file, "_Decoder", Window):
            path = Path(folder, "window.litertlm")
            for comparison in (OP.GREATER, OP.EQUAL, OP.NOT_EQUAL):
                with self.subTest(comparison=comparison):
                    write_tiny_file(path, cache=2048, prompts=(16, 4), windows={0: 128, 1: 128})
                    self.assertEqual(rewrite.Rewrite(path, ["attention.two_products"]).old.config.window, 128)

    def test_same_name_different_bodies(self):
        from fast.container import Source
        from fast.graph import Model
        from fast.old_graph import Model as Read

        model = Model()
        g = model.graph("decode")
        shape = [1, 1, 1, 8]
        mask, tokens, pos = g.tensor(shape), g.tensor(shape), g.tensor([1])
        first, = g.composite("example.mask", [mask], [shape], {}, lambda b, x: [b.add(x, b.number(0))])

        def prefix(b, x, position):
            slots = b.constant(np.arange(8), shape)
            early = b.op(OP.EQUAL, [slots, position], shape, BOOL)
            return [b.select(early, b.constant(np.zeros(8), shape), x)]

        second, = g.composite("example.mask", [first, pos], [shape], {}, prefix)
        model.signature(g, {"mask": mask, "embeddings": tokens, "input_pos": pos}, {"scores": g.add(tokens, second)})
        self.assertTrue(read_lm.chooses_slots(Read(Source(model.serialize())).signature("decode")))

    def test_mask_conversion_stays_short(self):
        import tiny_file
        from tiny_file import TYPE

        class Converted(tiny_file._Decoder):
            def port(self, name, shape, kind=TYPE.FLOAT32):
                x = super().port(name, shape, kind)
                if name != "mask":
                    return x
                g, zero = self.g, self.g.floats(0, [])
                seen = g.add(comparison, [zero, x] if left else [x, zero], shape, TYPE.BOOL)
                choices = [zero, x] if comparison == OP.EQUAL else [x, zero]
                return g.add(OP.SELECT_V2, [seen, *choices], shape, options="SelectV2Options")

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tiny_file, "_Decoder", Converted):
            path = Path(folder, "mask.litertlm")
            for comparison in (OP.EQUAL, OP.NOT_EQUAL):
                for left in (True, False):
                    with self.subTest(comparison=comparison, left=left), mock.patch.object(read_lm, "prove", wraps=read_lm.prove) as run:
                        write_tiny_file(path, cache=2048, prompts=(16, 4))
                        rewrite.opened(path)
                        sizes = [c.args[1].cache for c in run.call_args_list if c.args[0].name == "decode"]
                        self.assertLess(max(sizes), 2048)

    def test_inferred_split_and_scalar_reshape(self):
        import tiny_file
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        from fast.container import Source
        from fast.old_graph import Model
        from fast.simulate import run

        model = tiny_file._Model({})
        g = tiny_file._Graph(model, "run")
        x = g.input([1, 4])
        left = g.add(OP.SPLIT_V, [x, g.ints(-1, 2), g.ints(1)], [1, 2], options="SplitVOptions", numSplits=2)
        right = g.tensor([1, 2])
        g.sub.operators[-1].outputs.append(right)
        shape = g.tensor([1, 1], tiny_file.TYPE.INT32, data=np.array([[1]], "<i4").tobytes())
        scalar = g.add(OP.RESHAPE, [g.slice(x, [0, 0], [1, 1]), shape], [], options="ReshapeOptions", newShape=[0])
        outputs = {"left": left, "right": right, "scalar": scalar}
        g.sign("run", {"x": x}, outputs)
        data, values = model.serialize(), np.arange(4, dtype="f4")[None]
        cpu = Interpreter(model_content=data, num_threads=1, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        cpu.allocate_tensors()
        expected = cpu.get_signature_runner("run")(x=values)
        actual = run(Model(Source(data)).signature("run").graph, [values], lambda _: None)
        for name, value in zip(outputs, actual, strict=True):
            np.testing.assert_array_equal(value, expected[name], strict=True)

    def test_split_axes(self):
        from types import SimpleNamespace
        from fast import simulate

        op, x = SimpleNamespace(outputs=(1, 2)), np.arange(4, dtype="f4")[None]
        for split in (lambda a: simulate.split(op, a, x), lambda a: simulate.split_sizes(op, x, [2, 2], a)):
            for axis in (1, -1, [1], [-1], [[1]]):
                np.testing.assert_array_equal(split(np.array(axis, "i4")), [[[0, 1]], [[2, 3]]])
            with self.assertRaises(ValueError):
                split(np.array([1, 1], "i4"))

    def test_column_of_integers(self):
        from types import SimpleNamespace
        from fast.simulate import COMPUTE

        x, axis = np.arange(4, dtype="f4").reshape(2, 2), np.array([[1]], "i4")
        options = SimpleNamespace(numbers=lambda field: [1, 4])
        output = SimpleNamespace(model=SimpleNamespace(unsure={}))
        op = SimpleNamespace(option=lambda *args: False, options=options, outputs=[output])
        for name, arg, want in (("ARG_MAX", axis, [1, 1]), ("SUM", axis, [1, 5]), ("MEAN", axis, [0.5, 2.5]),
                                ("TRANSPOSE", [[1], [0]], x.T), ("TILE", [[1], [2]], np.tile(x, (1, 2))),
                                ("RESHAPE", [[4], [1]], x.reshape(1, 4))):
            with self.subTest(name):
                np.testing.assert_array_equal(COMPUTE[name](op, x, np.asarray(arg, "i4")), want)

    def test_right_graphs(self):
        for name, config in MODELS.items():
            for form in ("products", "max", "plain"):
                with self.subTest(name, form=form):
                    self.assertLess(max(proof(write_graph(config, form, LENGTHS), config)), 100)
        self.assertEqual(set(proof(write_graph(OWN, "max", LENGTHS), OWN, full=True)), {SLOTS})

    def test_wrong_graphs(self):
        for name, config in MODELS.items():
            wrong = {
                "another scale": write_graph(replace(config, q_scale=config.q_scale * 1.001), "products", LENGTHS),
                "another epsilon": write_graph(replace(config, norm_eps=1.1e-6), "products", LENGTHS),
                "another base": write_graph(replace(config, theta=1.001e4, frequencies=tuple(x * 1.001 for x in config.frequencies)), "products", LENGTHS),
            }
            with with_window(SLOTS - 1):  # only the last token of a full context misses anything, the very first slot
                wrong["a window"] = write_graph(config, "products", LENGTHS)
            with mock.patch.object(Call, "allowed_slots", hides_a_slot(Call.allowed_slots)):
                wrong["a slot that is never read"] = write_graph(config, "products", LENGTHS)
            for fault, graph in wrong.items():
                for full in (False, True):
                    with self.subTest(name, fault=fault, full=full), self.assertRaises(Refused):
                        proof(graph, config, full)

    def test_the_factor_of_the_scores_in_the_weights(self):
        """A right graph of many layers must not be refused for its rounding. Where a file has the factor of the scores in the gain of the norm on q, the
        stand-in for that gain has to hold it too, or the scores are ten times as large as in the model, and the rounding adds up over the layers."""
        deep = replace(OWN, layers=24, heads=4, head_dim=128, cache=64, q_scale=1.0)
        for norm in ("none", "before"):
            with self.subTest(norm):
                config = replace(deep, qk_norm=norm)
                sizes = {name: size if len(size) == 2 else (1, *size) for name, size in shapes(config).items()}
                right = rewrite.prove_graph(write_graph(config, "products", (8, 1)), config, Weights(sizes, on_q=config.head_dim**-0.5))
                self.assertLess(right, 1e-13)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.litertlm"
            write_tiny_file(path)
            old = read_lm.read(path)
            apart, together = old.stand_ins()[0]("0.q").rows, replace(old.config, q_scale=1.0)
            old.config = together
            np.testing.assert_allclose(old.stand_ins()[0]("0.q").rows, apart * old.config.head_dim**-0.5, rtol=1e-12)

    def test_what_a_number_means(self):
        self.assertEqual(settled((1, 7, 512), 7 * 67, {512: 67}), (1, 7, 67))
        self.assertEqual(settled((1, 7, 512), 7 * 512, {512: 67}), (1, 7, 512))
        for shape, count in (((512, 512), 67 * 512), ((7, 512), 100)):  # it could be either of the two, or neither
            with self.subTest(shape=shape), self.assertRaises(Refused):
                settled(shape, count, {512: 67})


if __name__ == "__main__":
    unittest.main()

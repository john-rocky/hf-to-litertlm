"""Models whose layers get more than the vector of a token and its position: operators in front of the layers find the place of a token in a picture,
and further vectors of a picture are added behind some layers (Qwen3-VL and what is made of it), or a table holds the angles of a picture at a fixed
place (PaddleOCR-VL-1.8). The tool copies these operators, or looks up what they give for each position, and writes the layers anew. Small random
files are written, read again and compared, the released runtime answers with them, and wrong ones have to be refused. No download; about two minutes.

    python -m unittest tests.test_front        or        python tests/test_front.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
import wrong_files  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import decoder as writer  # noqa: E402
from fast import check, front, graph, rewrite  # noqa: E402
from fast.check import _pictures  # noqa: E402
from fast.container import Source  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.fields import Graph  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.plans import plan_for  # noqa: E402

SIDE, FIRST = 4, 3  # a picture has 4 x 4 pieces, and the first of them stands at position 3
MIDDLE = 300  # a position in the middle of the cache of 512; no comparison number by number looks there
WIDE = dict(layers=3, vectors=True)
RELU, FROM_MINUS_1_TO_1 = 1, 2  # activations that can be built into an operator


def with_picture(norms=False, late=(), change=lambda decoder: None, middle=False):
    """The tiny decoder with a wide input: the vector of a token, two more, a flag and three zeros. `norms`: q and k have a norm each in front of
    the rotation. `late`: names of graphs in which the places behind a picture are one too high. `middle`: the first further vector is added in the
    middle of a layer. change(decoder) may do anything else before the layers are written."""

    class Decoder(tiny_file._Decoder):
        def build(self, signature):
            self.name, n = signature, self.s["hidden"]
            port = self.port

            def wide(name, shape, kind=TYPE.FLOAT32):
                if name != "embeddings":
                    return port(name, shape, kind)
                self.wide = port(name, [1, self.t, 3 * n + 4])
                return self.g.slice(self.wide, [0, 0, 0], [1, self.t, n])

            self.port = wide
            super().build(signature)

        def angles(self):
            g, t, half, n = self.g, self.t, self.s["head_dim"] // 2, self.s["hidden"]
            one = lambda x: g.floats([x], [])
            minus = lambda a, b, built_in=0: g.add(OP.SUB, [a, b], [1, t, 1], options="SubOptions", fusedActivationFunction=built_in)
            step = lambda x: minus(g.add(OP.RELU, [x], [1, t, 1]), minus(x, one(1), RELU))  # 1 from 1 on, for whole numbers
            flag = g.slice(self.wide, [0, 0, 3 * n], [1, t, 1])
            at = g.add(OP.CAST, [g.reshape(self.positions, 1, t, 1)], [1, t, 1], options="CastOptions", inDataType=TYPE.INT32, outDataType=TYPE.FLOAT32)
            pieces = SIDE * SIDE
            text = minus(at, g.mul(step(minus(at, one(FIRST + pieces - 1))), one(pieces - SIDE - (self.name in late))))
            inside = minus(at, one(FIRST))
            row = step(minus(inside, one(SIDE - 1)))
            for i in range(2, SIDE):
                row = g.plus(row, step(minus(inside, one(i * SIDE - 1))))
            column = minus(inside, g.mul(row, one(SIDE)))
            other = g.mul(minus(one(1), flag), text)
            places = [g.plus(g.mul(flag, x), other) for x in (one(FIRST), g.plus(row, one(FIRST)), g.plus(column, one(FIRST)))]
            turns = np.float32(self.s["theta"] ** (-np.arange(half) / half))
            angle = None
            for i, place in enumerate(places):
                part = g.mul(place, g.floats(np.where(np.arange(half) % 3 == i, turns, 0), [1, 1, half]))
                angle = part if angle is None else g.plus(angle, part)
            angle = g.concat([angle, angle], 2)
            self.cos, self.sin = (g.add(op, [angle], g.shapes[angle]) for op in (OP.COS, OP.SIN))
            change(self)
            self.added, plus, sums = 0, g.plus, []

            def with_vectors(a, b):
                out = plus(a, b)
                if g.shapes[out] == [1, t, n]:
                    sums.append(out)
                    if len(sums) in ((1, 4) if middle else (2, 4)):
                        self.added += 1
                        out = plus(out, g.slice(self.wide, [0, 0, self.added * n], [1, t, n]))
                return out

            g.plus = with_vectors

        def turned(self, x):
            return super().turned(self.g.norm(x, "norm_of_heads", self.s["eps"]) if norms else x)

    return Decoder


def at_a_fixed_place(norms=False, change=lambda decoder: None):
    """The tiny decoder with one table of angles for a picture that always stands at the same positions. change(decoder) may do anything else before the
    layers are written."""

    class Decoder(tiny_file._Decoder):
        def angles(self):
            g, t, half, pieces = self.g, self.t, self.s["head_dim"] // 2, np.arange(SIDE * SIDE)
            places = np.tile(np.arange(self.s["cache"], dtype="f8"), (3, 1))  # a time, a row and a column for every position
            places[:, FIRST + len(pieces) :] -= len(pieces) - SIDE
            places[:, FIRST : FIRST + len(pieces)] = FIRST + np.stack([0 * pieces, pieces // SIDE, pieces % SIDE])
            table = places[np.arange(half) % 3].T * self.s["theta"] ** (-np.arange(half) / half)
            angle = g.add(OP.GATHER, [g.floats(table, [1, *table.shape]), self.positions], [1, t, half], options="GatherOptions", axis=1)
            angle = g.concat([angle, angle], 2)
            self.cos, self.sin = (g.add(op, [angle], g.shapes[angle]) for op in (OP.COS, OP.SIN))
            change(self)

        def turned(self, x):
            return super().turned(self.g.norm(x, "norm_of_heads", self.s["eps"]) if norms else x)

    return Decoder


def wide_vectors(weights, sizes):
    """The graph that looks up the vectors: behind them stand zeros, and a flag of 0."""
    model = tiny_file._Model(weights)
    n = sizes["hidden"]
    for tokens, signature in ((1, "decode_embedder"), (max(sizes["prompts"]), f"prefill_embedder_{max(sizes['prompts'])}")):
        g = tiny_file._Graph(model, signature)
        ids = g.input([1, tokens], TYPE.INT32, "token_ids")
        rest = g.floats(np.zeros((tokens, 2 * n + 4)), [1, tokens, 2 * n + 4])
        g.sign(signature, {"token_ids": ids}, {"embeddings": g.concat([g.look_up(ids, tokens, n), rest], 2)})
    return model


class WithFront(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / name for name in ("old.litertlm", "new.litertlm"))

    def write_old(self, fixed=False, **how):
        make = tiny_file._random_weights

        def weights(sizes, bits, random):
            return make(sizes, bits, random) | {"norm_of_heads": random.uniform(0.7, 1.3, sizes["head_dim"]).astype("<f4")}

        more = {} if fixed else {"_embedder": wide_vectors}
        with mock.patch.multiple(tiny_file, _Decoder=(at_a_fixed_place if fixed else with_picture)(**how), _random_weights=weights, **more):
            tiny_file.write_tiny_file(self.old, **WIDE)

    def plan(self, forms=(), **how):
        self.write_old(**how)
        self.new.unlink(missing_ok=True)
        return rewrite.Rewrite(self.old, forms)

    def test_ordered_front(self):
        from fast.order_file import Order

        plan = self.plan(("attention.two_products",))
        plan.schedule = Order({})
        plan.write(self.new)
        self.assertIsNotNone(plan.schedule.before)
        self.assertTrue(plan.compare(self.new)["same"])

    def test_read_again(self):
        """The new file holds the weights of the old one and every operator in front of the layers, and leaves nothing to do."""
        cases = [(norms, forms) for norms in (False, True) for forms in ((), ("attention.two_products",), ("rotation.operator",), ("rotation.written",))]
        for norms, forms in cases:
            with self.subTest(norms=norms, forms=forms):
                plan = self.plan(forms, norms=norms)
                c = plan.old.config
                self.assertEqual((c.input_width, c.given_rotation, c.vectors_between, c.qk_norm), (148, True, (0, 1), "before" if norms else "none"))
                self.assertEqual(len(set(plan.copied.values())), 1)
                self.assertGreater(plan.copied["decode"], 40)
                self.assertEqual(plan.after["odml.qkv_norm_rope"], 0 if forms and forms[0].startswith("rotation") else 3)
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                again = rewrite.Rewrite(self.new, forms)
                self.assertEqual(again.old.config, c)
                self.assertEqual((again.before, again.copied), (again.after, plan.copied))

    def test_a_new_file_with_another_picture_part(self):
        """The command `test` asks both files about text alone, so it compares these operators by themselves."""
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                plan = self.plan(fixed=fixed)
                plan.write(self.new)
                line = _pictures(self.old, self.new)
                self.assertTrue(line.passed, line.sentence)
                with mock.patch("fast.check_answers.compare_answers", return_value=line._replace(details={})), mock.patch.object(check, "run_lines", return_value=[]):
                    verdict = check.test_report(self.old, self.new, tell=lambda line: None, no_gpu=True)["verdict"]
                self.assertEqual(check.NOT_ASKED in verdict, not fixed)  # the line has asked for every row of a table
                file = wrong_files.File(self.new)
                g = file.graphs["prefill_8"]
                found = [(op, k, v) for op in file.operators(g, "SUB", "GATHER", "EMBEDDING_LOOKUP") for k, i in enumerate(op.inputs) if (v := file.values(g, i)) is not None and v.dtype == "f4"]
                op, at, value = max(found, key=lambda x: x[2].size)  # a table of angles, or a number that places a picture
                op.inputs = np.array(op.inputs)
                value = value.copy()
                value[value.size // 2] += 1
                op.inputs[at] = file.constant(g, value, g.tensors[op.inputs[at]].shape, TYPE.FLOAT32)
                wrong = self.new.with_name("wrong.litertlm")
                file.write(wrong)
                line = _pictures(self.old, wrong)
                self.assertFalse(line.passed)
                self.assertIn("are not those of the old file: ", line.sentence)
        tiny_file.write_tiny_file(self.old.with_name("plain.litertlm"))
        self.assertIsNone(_pictures(self.old.with_name("plain.litertlm"), self.new))

    def test_picture_at_a_fixed_place(self):
        """Its table of angles is no position times a frequency. The new graph has a table of their cosine and sine instead; without norms on q and k
        the joined row is turned as a whole. The new file holds the same table when it is read again, and leaves nothing to do. With rotation.computed
        the four operators are copied."""
        for norms, *forms in ((True,), (False,), (False, "rotation.operator"), (False, "rotation.computed"), (True, "rotation.computed")):
            computed = "rotation.computed" in forms
            with self.subTest(norms=norms, forms=forms):
                plan = self.plan(forms, fixed=True, norms=norms)
                c = plan.old.config
                self.assertEqual((c.input_width, c.given_rotation, c.vectors_between), (0, True, ()))
                self.assertEqual(sorted(plan.old.front.kinds), ["CONCATENATION", "COS", "GATHER", "SIN"])
                self.assertEqual((plan.after["COS"], plan.after["EMBEDDING_LOOKUP"], plan.copied["decode"]), (1, 0, 4) if computed else (0, 1, 0))
                whole = 0 if norms or "rotation.operator" in forms else 2 + c.layers  # two for the factors, and the partners in each layer
                self.assertEqual(plan.after["GATHER"], computed + whole)
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                again = rewrite.Rewrite(self.new, forms)
                self.assertEqual((again.old.config, again.before, again.is_fast), (c, again.after, True))
                self.assertEqual(plan_for(self.new).is_fast, "rotation.operator" not in forms)  # left alone without a word
                self.assertTrue(all(map(np.array_equal, again.old.front.table, plan.old.front.table)))
                if not computed:
                    again.old.front.table = [np.roll(x, 1) for x in again.old.front.table]
                    self.assertRaisesRegex(Refused, "makes something else than", again.compare, self.new)
        self.assertRaisesRegex(Unusable, "goes into all graphs of this file at once", rewrite.Rewrite, self.old, ["decode:rotation.computed"])

    def test_wrong_table(self):
        """The last digit of one number in the middle, a row that stands at the place of the next one, or one graph with another table than the rest."""
        for forms in ((), ("rotation.operator",)):
            plan = self.plan(forms, fixed=True)
            old, c = plan.old, plan.old.config
            right, weights, look_up = old.front.table, old.stand_ins()[0], writer.Call.look_up

            def prove(table, only=None):
                def another(call, parts):
                    if only in (None, call.g.sub.name):
                        parts = [table[0], table[1], -table[1], parts[3]] if parts[2] is not parts[3] else [table[0], table[0], table[1], table[1]]
                    return look_up(call, parts)

                with mock.patch.object(writer.Call, "look_up", another):
                    graph = rewrite.write_graph(c, plan._graph_form(), old.lengths, old.front)
                return rewrite.prove_graph(graph, c, weights, front=old.front)

            self.assertLess(prove(right), 1e-11)
            digit, row = [[x.copy() for x in right] for _ in range(2)]
            digit[0][MIDDLE, 3] = np.nextafter(np.float32(digit[0][MIDDLE, 3]), np.float32(2))
            for x in row:
                x[MIDDLE + 1] = x[MIDDLE]
            for name, table, only in (("a digit", digit, None), ("a row", row, None), ("one graph", digit, "prefill_8")):
                with self.subTest(name, forms=forms):
                    self.assertRaisesRegex(Refused, "In front of its layers the graph prefill_.* makes something else", prove, table, only)

    def test_engine(self):
        """The released runtime gives the same scores with both files: the command `file` with its own test. The report has a sentence for each part."""
        for name, how, forms in (("a wide input", dict(norms=True), []), ("a fixed place", dict(fixed=True), []), ("computed", dict(fixed=True), ["--form", "rotation.computed"])):
            with self.subTest(name):
                report = self.old.with_name("report.json")
                self.new.unlink(missing_ok=True), report.unlink(missing_ok=True)
                self.write_old(**how)
                command = [sys.executable, "-B", HERE.parent / "fast.py", "file", self.old, self.new, *forms, "--json", report, "--threads", "2", "--no-gpu"]
                done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                told = json.loads(report.read_text())
                self.assertEqual((done.returncode, told["rewrite"], told["test"]["passed"]), (0, "whole", True), done.stdout)
                words = "as for a picture that always stands at the same place" if name == "a fixed place" else "a cosine and sine that operators in front of the layers make"
                self.assertIn(words, done.stdout)
                self.assertEqual("Further vectors of the input are added behind the layers 0, 1." in done.stdout, "fixed" not in how)

    def test_writer_makes_a_mistake(self):
        """Cosine and sine exchanged, a vector one layer late, the two vectors exchanged, a vector left out: the proof has to notice each."""
        between, build, turn = front.Copy.between, rewrite.write_graph, front.Copy.turn.fget
        mistakes = {
            "cosine and sine": mock.patch.object(front.Copy, "turn", property(lambda copy: turn(copy)[::-1])),
            "one layer late": mock.patch.multiple(
                front.Copy, between=lambda copy, layer: between(copy, layer - 1), create=False
            ),
            "vectors exchanged": mock.patch.object(front.Copy, "between", lambda copy, layer: between(copy, 1 - layer)),
            "one left out": mock.patch.object(rewrite, "write_graph", lambda c, *rest: build(replace(c, vectors_between=(0,)), *rest)),
        }
        late = mock.patch.object(rewrite, "write_graph", lambda c, *rest: build(replace(c, vectors_between=(1, 2)), *rest))
        for norms in (False, True):
            self.write_old(norms=norms)
            for name, mistake in mistakes.items():
                with self.subTest(name, norms=norms), mistake, late if name == "one layer late" else mock.MagicMock():
                    self.assertRaisesRegex(Refused, "does not pass its own proof", rewrite.Rewrite, self.old)

    def test_new_graph_cuts_the_hidden_state(self):
        """An activation may be built into a copied operator, and into no other. The numbers alone do not show this one: the proof keeps the hidden state small."""
        self.write_old()
        add = graph.Graph.add

        def cut(g, x, y):
            out = add(g, x, y)
            g.sub.operators[-1].builtinOptions.fusedActivationFunction = FROM_MINUS_1_TO_1
            return out

        with mock.patch.object(graph.Graph, "add", cut):
            self.assertRaisesRegex(Refused, "does not pass its own proof: The graph has ADD with an activation built in", rewrite.Rewrite, self.old)

    def test_copy_makes_a_mistake(self):
        """One number, one option, one size or one version of the copied part changed: the comparison names the operator, whatever the numbers say."""
        plan = self.plan()
        right = plan.graph
        compare = lambda data: plan.old.front.compare(Model(Source(data)), Graph(Source(data), 0, len(data)))
        self.assertEqual(compare(right), plan.copied)
        take = front.Copy._operator

        def spoiled(kind, change):
            def operator(copy, o):
                take(copy, o)
                op = copy.g.sub.operators[-1]
                if o.kind == kind and copy.handed.signature.name == "decode" and not self.done:
                    self.done = change(copy.g, op) is not False
            return operator

        def number(g, op):
            x = next((i for i, t in enumerate(op.inputs) if g.sub.tensors[t].buffer and g.shapes[t] == []), None)
            if x is None:
                return False
            op.inputs[x] = g.number(float(FIRST + SIDE * SIDE + 7))

        def option(g, op):
            if not op.builtinOptions.fusedActivationFunction:
                return False
            op.builtinOptions.fusedActivationFunction = 0

        def version(g, op):
            op.opcodeIndex = g.model.code(OP.COS, 7)

        def order(g, op):
            op.inputs = op.inputs[::-1]

        for kind, change in (("SUB", number), ("SUB", option), ("COS", version), ("SUB", order)):
            self.done = False
            with self.subTest(change.__name__), mock.patch.object(front.Copy, "_operator", spoiled(kind, change)):
                wrong = rewrite.write_graph(plan.old.config, plan._graph_form(), plan.old.lengths, plan.old.front)
                self.assertTrue(self.done)
                self.assertRaisesRegex(Refused, "is not in the new graph as it was", compare, wrong)

    def test_old_graphs_differ(self):
        """A prompt graph that places the text behind a picture in another way than decode, which shows from position 19 on only."""
        self.assertRaisesRegex(Refused, "makes something else than", self.plan, late=("prefill_8",))

    def test_halves_differ_at_one_position(self):
        """The new graph turns both halves of a head by the numbers of the first one."""

        def one_number(decoder):
            g, width = decoder.g, decoder.s["head_dim"]
            more = np.zeros((decoder.s["cache"], width))
            more[MIDDLE, width // 2 + 3] = 1e-3
            decoder.cos = g.plus(decoder.cos, g.add(OP.GATHER, [g.floats(more, [1, *more.shape]), decoder.positions], [1, decoder.t, width], options="GatherOptions", axis=1))

        for norms in (False, True):
            with self.subTest(norms=norms):
                self.assertRaisesRegex(Refused, "two halves of a head by different numbers", self.plan, fixed=True, norms=norms, change=one_number)

    def test_row_differs_at_one_position(self):
        """A new graph that changes cosine and sine once more, where they are laid out for a row of all heads. The numbers at other positions do not show it, but the
        layers no longer turn by what the operators in front of them make."""
        make = writer.Call.factors

        def changed(call, rows):
            g, by_position = call.g, np.ones((call.c.cache, 1))
            by_position[MIDDLE] = 0.5
            factor = g.reshape(g.gather(g.constant(by_position, by_position.shape), call.input_pos), [1, call.t, 1])
            return make(call, g.multiply(rows, factor))

        with mock.patch.object(writer.Call, "factors", changed):
            for fixed in (False, True):
                with self.subTest(fixed=fixed):
                    self.assertRaisesRegex(Refused, "own proof: The layers of .* do not all turn their heads by the same cosine and sine", self.plan, fixed=fixed)

    def test_layers_get_something_else_at_one_position(self):
        """A new graph that changes at one position what the copied operators make, before the layers take it. All of these are in it as they were, and the
        numbers at other positions are right."""

        def changed(copy, x):
            g, by_position = copy.g, np.ones((tiny_file.SIZES["cache"], 1))
            by_position[MIDDLE] = 0.5
            position = copy.known[id(copy.handed.part.ports["input_pos"])]
            factor = g.reshape(g.gather(g.constant(by_position, by_position.shape), position), [1, copy.handed.tokens, 1])
            return g.multiply(x, factor)

        hidden, turn, between = front.Copy.hidden.fget, front.Copy.turn.fget, front.Copy.between
        ways = {
            "the hidden state": mock.patch.object(front.Copy, "hidden", property(lambda copy: changed(copy, hidden(copy)))),
            "cosine and sine": mock.patch.object(front.Copy, "turn", property(lambda copy: tuple(changed(copy, x) for x in turn(copy)))),
            "a vector between layers": mock.patch.object(front.Copy, "between", lambda copy, layer: changed(copy, between(copy, layer))),
        }
        for norms in (False, True):
            self.write_old(norms=norms)
            for name, way in ways.items():
                with self.subTest(name, norms=norms), way:
                    self.assertRaisesRegex(Refused, "own proof: The layers of .* do not get what the operators in front of them make", rewrite.Rewrite, self.old)

    def test_not_understood(self):
        def no_angle(decoder):
            g = decoder.g
            decoder.cos = g.mul(decoder.cos, g.floats([2.0], []))

        def two_rows(decoder):
            g, make, count = decoder.g, decoder.turned, []

            def turned(x):
                if len(count) == 2:  # the second layer turns by cosine and sine of its own
                    decoder.cos, decoder.sin = (g.mul(y, g.floats([1.0], [])) for y in (decoder.cos, decoder.sin))
                count.append(x)
                return make(x)

            decoder.turned = turned

        def cut(decoder):
            g, plus, n = decoder.g, decoder.g.plus, decoder.s["hidden"]

            def with_cut(a, b):
                out = plus(a, b)
                if g.shapes[out] == [1, decoder.t, n]:
                    out = g.add(OP.MUL, [out, g.floats([1.0], [])], g.shapes[out], options="MulOptions", fusedActivationFunction=FROM_MINUS_1_TO_1)
                return out

            g.plus = with_cut

        for name, words, how in (
            ("a hidden state that is cut", "MUL with an activation built in", dict(change=cut)),
            ("no cosine", "not 1 and 0 at position 0", dict(change=no_angle)),
            ("another pair in one layer", "gets the cosine and sine|the same cosine and sine", dict(change=two_rows)),
            ("a vector in the middle of a layer", "not computed in the way that this tool can write", dict(middle=True)),
        ):
            with self.subTest(name):
                self.assertRaisesRegex(Refused, words, self.plan, **how)

    def test_token_input(self):
        """The graph can not look up a row that holds more than the vector of the token."""
        self.assertRaisesRegex(Refused, "Operators in front of the layers read the input `embeddings`", self.plan, ("input.tokens",))


if __name__ == "__main__":
    unittest.main()

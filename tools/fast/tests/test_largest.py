"""Which tokens each graph reads, on small decoders whose products give a value that is known: 1 + slope * position, times the scale of the graph."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tiny_file
from litert_lm_builder import tflite_schema_py_generated as tfl
from test_half_places import skim, weights_inside
from tiny_file import OP, TYPE

from fast import half_places, largest, precision
from fast.container import Container
from fast.errors import Refused
from fast.graph import filled

CAST = dict(options="CastOptions", inDataType=TYPE.INT32, outDataType=TYPE.FLOAT32)


class Line(tiny_file._Decoder):
    """`slope`, `scales` {signature: factor}, `token`: in `decode` one more product reads 80,000 for it, `every`: (token, value) that all graphs add for a token,
    `floats`: the graphs whose names begin with this hold no 8-bit matrix, `turned`: `decode` keeps the state in another shape, `own`: this graph has a matrix that no other graph has, `no_mask`."""

    def build(self, signature):
        s, t, n = self.s, self.t, 16
        g, self.inputs = tiny_file._Graph(self.model, signature), {}
        self.g = g
        ids, at = self.port("tokens", [1, t], TYPE.INT32), self.port("input_pos", [t], TYPE.INT32)
        if not s.get("no_mask"):
            self.port("mask", [1, 1, t, s["cache"]])
        shape = [1, n, 1] if s.get("turned") and not self.tokens else [1, 1, n]
        self.port("kv_cache_c_0", shape)
        self.model.weights["eye"] = np.eye(n, dtype="i1"), np.full((n, 1), s.get("scales", {}).get(signature, 1), "f4")
        x = g.plus(g.floats(1, []), g.mul(g.floats(s.get("slope", 0), []), g.reshape(g.add(OP.CAST, [at], [t], **CAST), 1, t, 1)))
        x = g.mul(x, g.floats(np.ones(n), [n]))
        if s.get("every"):
            x = g.plus(x, self.only(ids, *s["every"]))
        if signature.startswith(s.get("floats", "none")):
            y = g.add(OP.FULLY_CONNECTED, [x, g.floats(np.eye(n), [n, n]), -1], [1, t, n], options="FullyConnectedOptions", keepNumDims=True)
        else:
            if s.get("own") == signature:
                codes, scales = self.model.weights["eye"]
                self.model.weights["mine"] = -codes, scales  # other numbers, or it would be the same matrix
            y = g.product(x, "mine" if s.get("own") == signature else "eye")
        out = {"kv_cache_c_0": g.reshape(g.slice(y, [0, t - 1, 0], [1, 1, n]), *shape)}
        if s.get("dynamic"):
            zero = g.add(OP.SUB, [at, at], [t], TYPE.INT32, options="SubOptions")
            dims = g.add(OP.ADD, [g.ints(*s["dynamic"]), g.slice(zero, [0], [1])], [3], TYPE.INT32, options="AddOptions")
            out["kv_cache_c_0"] = g.add(OP.RESHAPE, [out["kv_cache_c_0"], dims], [1, 1, 1])
        if not self.tokens:
            if s.get("token") is not None:
                self.model.weights["last"] = np.eye(24, n, dtype="i1"), np.ones((24, 1), "f4")
                z = g.product(g.plus(y, self.only(ids, s["token"], 80000)), "last")
                y = g.slice(z, [0, 0, 0], [1, 1, n])
            if signature.startswith(s.get("floats", "none")):
                out["logits"] = g.add(OP.FULLY_CONNECTED, [y, g.floats(np.ones((258, n)), [258, n]), -1], [1, 1, 258], options="FullyConnectedOptions", keepNumDims=True)
            else:
                out["logits"] = g.product(y, "head")
        g.sign(signature, self.inputs, out)

    def only(self, ids, token, value):
        """`value` for this token, and zero for the others."""
        g, t = self.g, self.t
        here = g.add(OP.EQUAL, [ids, g.ints(token)], [1, t], TYPE.BOOL, options="EqualOptions")
        here = g.add(OP.CAST, [here], [1, t], options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32)
        return g.mul(g.reshape(here, 1, t, 1), g.floats(np.full(16, value), [16]))


class Largest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def file(self, **sizes):
        def share(model):  # `weights_inside` gives every graph its own copy of a matrix
            first = {}
            for t in (t for g in model.subgraphs for t in g.tensors if t.type in largest.WEIGHTS and t.buffer):
                t.buffer = first.setdefault(t.name, t.buffer)

        source, path = (str(self.folder / f"{n}.litertlm") for n in ("source", "file"))
        with patch.object(tiny_file, "_Decoder", Line):
            tiny_file.write_tiny_file(source, hidden=16, **sizes)
        weights_inside(source, path, share, {precision.NOTE: "fp32"})
        return path

    def values(self, path):
        """({matrix: largest value into it or out of it}, the matrices of which too little is known)"""
        found, told = largest.products(skim(path)), []
        largest.measure(path, 1, self.folder, told.append)
        return {found[tuple(key)].name: max(x, y) for *key, x, y in told[-1]["peaks"]}, {found[tuple(key)].name for key in told[-1]["hidden"]}

    def kept(self, change=None, **sizes):
        """The graphs that are read, after `change` (the tables of the model, its graph `prefill_64`) in memory."""
        from fast.run_inplace import whole_graph

        path = self.file(**{"prompts": (1024, 256, 64, 32, 16, 4), "cache": 2048, "slope": 1, **sizes})
        container, s = Container(path), skim(path)
        whole, _, used, _ = largest.used_graphs(s, largest.products(s))
        model, places = whole_graph(container)
        if change:
            change(model, places, model.subgraphs[next(d.subgraphIndex for d in model.signatureDefs if d.signatureKey == b"prefill_64")])
        return list(largest.without_repeats(model, places, used, (whole,), largest.products(s)))

    def test_graphs_that_do_the_same_work_are_read_once(self):
        every = ["prefill_1024", "prefill_256", "prefill_64", "prefill_32", "prefill_16", "prefill_4", "decode"]
        self.assertEqual(self.kept(), ["prefill_1024", "prefill_256", "decode"])  # the smaller one reads the beginnings
        self.assertEqual(self.kept(prompts=(2048, 256, 4)), ["prefill_256", "decode"])
        # `decode` does what the graph for one token does, and the scores
        self.assertEqual(self.kept(prompts=(1024, 16, 1), scales={"prefill_1": 2, "decode": 2}), ["prefill_1024", "prefill_16", "decode"])
        self.assertEqual(self.kept(prompts=(1024, 16, 1), scales={"prefill_1": 2}), ["prefill_1024", "prefill_16", "prefill_1", "decode"])
        one = self.values(path := self.file(prompts=(1024, 256, 64, 16, 4), cache=2048, slope=3))
        with patch.object(largest, "without_repeats", lambda model, places, sizes, *_: sizes):
            self.assertEqual(self.values(path), one)
        for name in every[1:4]:
            with self.subTest(name):
                self.assertEqual(self.kept(scales={name: 4}), [n for n in every if n in ("prefill_1024", name, "prefill_64" if name == "prefill_256" else "prefill_256", "decode")])
                self.assertIn(name, self.kept(own=name))

    def test_a_graph_stays_for_what_it_alone_reads(self):
        """The last places of a context, where the longest graph does not fit any more, and the beginnings in the way of a graph that does not read them itself."""
        self.assertEqual(self.kept(prompts=(1024, 512, 256, 8), cache=1280), ["prefill_1024", "prefill_256", "decode"])
        self.assertAlmostEqual(self.values(self.file(prompts=(1024, 512, 256, 8), cache=1536, slope=10))[0]["eye"], 1 + 1535 * 10, delta=1)
        self.assertEqual(self.kept(prompts=(1024, 256, 8)), ["prefill_1024", "prefill_256", "decode"])

    def test_every_matrix_keeps_a_graph(self):
        """In some files each graph has a copy of its own of a matrix."""

        def needed(model):
            """Without the operators that no result needs: for their products every graph stays."""
            for g in model.subgraphs:
                need, kept = {int(x) for x in g.outputs}, []
                for op in reversed(g.operators):
                    if need & {int(x) for x in op.outputs}:
                        kept.append(op)
                        need |= {int(x) for x in op.inputs}
                g.operators = kept[::-1]

        source, path = (str(self.folder / f"{n}.litertlm") for n in ("source", "copies"))
        tiny_file.write_tiny_file(source, prompts=(128, 64, 32, 16), cache=256)
        weights_inside(source, path, needed, {precision.NOTE: "fp32"})
        found, told = largest.products(skim(path)), []
        largest.measure(path, 1, self.folder, told.append)
        self.assertEqual({tuple(key) for *key, _, _ in told[-1]["peaks"]}, set(found))

    def test_tables_and_scalars(self):
        from fast.run_inplace import whole_graph

        def table(model, places, g, rows):
            """The number that the cast positions are multiplied by becomes a table with a row for every token."""
            op = [op for op in g.operators if model.operatorCodes[op.opcodeIndex].builtinCode == OP.MUL][0]
            x = g.tensors[next(int(i) for i in op.inputs if model.buffers[g.tensors[int(i)].buffer].data is not None)]
            model.buffers.append(filled(tfl.BufferT(), data=np.array(rows, "<f4").view("u1")))
            places.append(None)
            x.buffer, x.shape = len(model.buffers) - 1, np.array([1, len(rows), 1], "i4")

        path = self.file(prompts=(64, 16), cache=256, slope=1)
        found, one, two = largest.products(skim(path)), np.arange(64), np.ones(80)
        for small, large, same in ((one[:16], one, True), (one[-16:], one, True), (one[8:24], one, False), (one, one[:16], False), (two, two[:64], True), (two * 2, two, False)):
            model, places = whole_graph(Container(path))
            for name, rows in (("prefill_16", small), ("prefill_64", large)):
                table(model, places, model.subgraphs[next(d.subgraphIndex for d in model.signatureDefs if d.signatureKey == name.encode())], rows)
            with self.subTest(small=len(small), large=len(large), same=same):
                self.assertEqual("prefill_16" not in largest.without_repeats(model, places, {"prefill_64": 64, "prefill_16": 16}, ("prefill_64",), found), same)
        model, places = whole_graph(Container(path))
        for t in (t for g in model.subgraphs for t in g.tensors if t.shape is not None and not len(t.shape)):
            t.shape = None  # so some writers say that it is a scalar
        self.assertEqual(list(largest.without_repeats(model, places, {"prefill_64": 64, "prefill_16": 16}, ("prefill_64",), found)), ["prefill_64"])

    def test_what_makes_it_other_work(self):
        def find(model, g, code):  # the first one with a number in the file
            held = lambda x: model.buffers[g.tensors[int(x)].buffer].data is not None or code == OP.FULLY_CONNECTED
            return next(op for op in g.operators if model.operatorCodes[op.opcodeIndex].builtinCode == code and held(op.inputs[1]))

        def stored(model, places, g, op, at, turn):
            """Gives an input of an operator other numbers, in a buffer of its own."""
            x = g.tensors[int(op.inputs[at])]
            data = turn(np.frombuffer(np.asarray(model.buffers[x.buffer].data, "u1").tobytes(), largest.PLAIN[x.type]))
            model.buffers.append(filled(tfl.BufferT(), data=np.array(data, largest.PLAIN[x.type]).view("u1")))
            places.append(None)
            x.buffer = len(model.buffers) - 1

        def number(model, places, g):
            stored(model, places, g, find(model, g, OP.MUL), 1, lambda x: x * 2)

        def cut(model, places, g):
            stored(model, places, g, find(model, g, OP.SLICE), 1, lambda x: x - [0, 7, 0])

        def option(model, places, g):
            find(model, g, OP.FULLY_CONNECTED).builtinOptions.keepNumDims ^= True

        def wiring(model, places, g):
            op = [op for op in g.operators if model.operatorCodes[op.opcodeIndex].builtinCode == OP.ADD][-1]
            op.inputs = op.inputs[::-1].copy()

        def scale(model, places, g):
            g.tensors[int(find(model, g, OP.FULLY_CONNECTED).inputs[1])].quantization.scale = np.full(16, 3, "f4")

        def fewer(model, places, g):
            g.operators.pop()

        def port(model, places, g):
            next(d for d in model.signatureDefs if d.signatureKey == b"prefill_64").inputs[0].name = b"other"

        def kind(model, places, g):
            find(model, g, OP.MUL).opcodeIndex = next(i for i, c in enumerate(model.operatorCodes) if c.builtinCode == OP.ADD)

        self.assertNotIn("prefill_64", self.kept(lambda *_: None))
        for change in (number, cut, option, wiring, scale, fewer, port, kind):
            with self.subTest(change.__name__):
                self.assertIn("prefill_64", self.kept(change))

    def test_a_graph_in_the_middle_is_read_at_every_place(self):
        """Neither the one for whole texts nor the one for beginnings: it goes on behind another graph, as in use."""
        for prompts, cache, slope, name, last in (((256, 64, 16), 256, 100, "prefill_64", 255), ((1024, 8), 2048, 10, "prefill_8", 1024), ((1024, 4), 1024, 25, "prefill_4", 1020),
                                                  ((1024, 16), 4096, 6, "prefill_1024", 4095)):
            with self.subTest(name):
                path = self.file(prompts=prompts, cache=cache, slope=slope, scales={name: 4})
                self.assertGreaterEqual(self.values(path)[0]["eye"], 4 * (1 + last * slope) - 1)

    def test_a_graph_with_scales_of_its_own(self):
        """A token that only some graphs read counts for the others, too, as many times as large as the text that all of them read."""
        long, beginnings = largest.texts(Container(self.file(prompts=(256, 16), cache=1024)), 1024)
        deep = max(long, key=len)
        near = {x for ids in beginnings for x in ids} | set(deep) | set(long[0])
        text = next(x for ids in long for x in ids if x not in near)
        first = next(x for ids in beginnings for x in ids if all(x not in other for other in long))
        for prompts, name, token in (((256, 16), "decode", text), ((256, 64, 16), "prefill_64", text), ((256, 16), "prefill_256", first)):
            with self.subTest(name):
                path = self.file(prompts=prompts, cache=1024, scales={name: 4}, every=(token, 20000))
                self.assertAlmostEqual(self.values(path)[0]["eye"], 80004, delta=1)
        path = self.file(prompts=(256,), cache=1024, every=(first, 80000), floats="decode")  # nobody else can read the beginnings
        self.assertAlmostEqual(self.values(path)[0]["eye"], 80001, delta=1)

    def test_a_graph_with_matrices_of_its_own(self):
        """No other graph tells of them, so it reads the beginnings, too."""
        long, beginnings = largest.texts(Container(self.file(prompts=(256, 16), cache=1024)), 1024)
        first = next(x for ids in beginnings for x in ids if all(x not in other for other in long))
        for prompts, name in (((256, 64, 16), "prefill_64"), ((256, 16), "prefill_256")):
            with self.subTest(name):
                path = self.file(prompts=prompts, cache=1024, scales={name: 4}, every=(first, 20000), own=name)
                self.assertAlmostEqual(self.values(path)[0]["mine"], 80004, delta=1)

    def test_prompt_graphs_between_the_longest_and_the_shortest(self):
        """One of them may compute the same matrix in its own way, so each of up to 256 tokens reads the beginnings, too."""
        seen, run = {}, largest.run

        def told(interpreter, into, inputs):
            seen.setdefault(inputs["tokens"].size, set()).update(inputs["tokens"].reshape(-1).tolist())
            run(interpreter, into, inputs)

        path = self.file(prompts=(512, 256, 64, 16), cache=1024, scales={"prefill_256": 2, "prefill_64": 3})
        beginnings = {x for ids in largest.texts(Container(path), 1024)[1] for x in ids}
        with patch.object(largest, "run", told):
            self.values(path)
        self.assertEqual([beginnings <= seen[size] for size in (512, 256, 64, 16)], [False, True, True, True])

    def test_readers_by_matrix(self):
        """Every matrix of a prompt graph has one that reads the texts and one that reads the beginnings, also where graphs hang together by a third one."""
        sizes = {"prefill_256": 256, "prefill_64": 64, "prefill_8": 8, "decode": 1}
        for places, every, starts in (
            ([["prefill_256", "prefill_64"], ["prefill_64", "decode"]], {"prefill_256", "prefill_64"}, {"prefill_256", "prefill_64"}),
            ([["prefill_64", "prefill_8", "decode"]], {"prefill_64"}, {"prefill_64"}),
            ([["prefill_64", "prefill_8", "decode"], ["prefill_8"]], {"prefill_64", "prefill_8"}, {"prefill_64", "prefill_8"}),
            ([["prefill_256", "decode"], ["decode"]], {"prefill_256"}, {"prefill_256"}),
            ([["prefill_256"], ["decode"]], {"prefill_256", "decode"}, {"prefill_256", "decode"}),
        ):
            found = {(n,): largest.Matrix("", (1, 1), TYPE.INT8, dict.fromkeys(names, [0])) for n, names in enumerate(places)}
            with self.subTest(places):
                self.assertEqual(largest.readers(found, sizes), (every, starts))
        found = {(0,): largest.Matrix("", (1, 1), TYPE.INT8, {"prefill_1024": [0], "decode": [0]})}
        self.assertEqual(largest.readers(found, {"prefill_1024": 1024, "decode": 1}), ({"prefill_1024"}, {"decode"}))

    def test_a_short_graph_with_a_matrix_of_its_own_near_the_end(self):
        """The calls of the long graph do not reach the end of the common text, those of the short one do."""
        seen, run = {}, largest.run

        def told(interpreter, into, inputs):
            at, tokens = inputs["input_pos"].reshape(-1).tolist(), inputs["tokens"].reshape(-1).tolist()
            seen.setdefault(len(at), set()).update(zip(at, tokens, strict=True))
            run(interpreter, into, inputs)

        path = self.file(prompts=(128, 16), cache=192, own="prefill_16")
        common = set(enumerate(max(largest.texts(Container(path), 192)[0], key=len)))
        with patch.object(largest, "run", told):
            self.values(path)
        self.assertEqual((len(common), common <= seen[16], common <= seen[128]), (192, True, False))

    def test_a_state_is_carried_whole_unless_one_write_explains_it(self):
        for start, axis, changed, got in ((1, 0, (1,), (1,)), (1, 0, (0, 1), (1,)), (1, 0, (0,), (0,)), (1, None, (0, 1), (0, 1)), (2, 0, (2, 3), (2,)), (2, 0, (0, 3), (0, 3))):
            old, new = np.ones((4, 2), "f4"), np.ones((4, 2), "f4")
            new[list(changed)] = np.nan if start == 2 else 5
            with self.subTest(start=start, axis=axis, changed=changed):
                largest.carry(old, new, start, 1, axis)
                self.assertEqual(tuple(np.flatnonzero((old != 1).any(axis=1))), got)
        old, new = (np.array([0, np.nan, 0, last], "f4") for last in (0, 80000))  # place 1 was no number before: that says nothing
        largest.carry(old, new, 1, 1, 0)
        np.testing.assert_array_equal(old, new)
        for state in (np.zeros((3, 4), "f4"), np.array(True), np.arange(24, dtype="i4").reshape(2, 3, 4), np.array([0, np.nan, 2, 0], "f4")):
            shape, place, part = largest.kept(state)
            back = np.zeros(shape, part.dtype)
            back[place] = part
            np.testing.assert_array_equal(back, state)
            self.assertEqual((back.shape, back.dtype), (state.shape, state.dtype))

    def test_the_long_graph_alone_has_matrices_of_its_own(self):
        """The others share theirs, and none of them may rely on what the long graph read."""
        long, beginnings = largest.texts(Container(self.file(prompts=(256, 64, 16), cache=1024)), 1024)
        deep = max(long, key=len)
        token = next(x for ids in long if ids is not deep for x in ids if all(x not in other for other in (deep, *beginnings)))
        for name in ("prefill_64", "decode"):
            with self.subTest(name):
                path = self.file(prompts=(256, 64, 16), cache=1024, scales={name: 8}, every=(token, 10000), own="prefill_256")
                self.assertAlmostEqual(self.values(path)[0]["eye"], 80008, delta=1)

    def test_decode_is_read_deep_in_a_text(self):
        """A prompt graph as long as the context leaves it nothing to go on with."""
        for prompts in ((1024,), (1024, 32)):
            with self.subTest(prompts):
                path = self.file(prompts=prompts, cache=1024, slope=25, scales={"decode": 4})
                self.assertGreater(self.values(path)[0]["eye"], 4 * 990 * 25)

    def test_a_matrix_in_decode_alone(self):
        """It sees a long text, too, and not only the first words of some."""
        plain = self.file(prompts=(256, 16), cache=1024)
        long, beginnings = largest.texts(Container(plain), 1024)
        early = {x for ids in beginnings for x in ids} | set(long[0][:largest.HEAD])
        token = next(x for x in max(long, key=len) if x not in early)
        first = next(x for ids in beginnings for x in ids[:largest.HEAD] if x not in max(long, key=len))
        for token in (token, first):
            values, hidden = self.values(self.file(prompts=(256, 16), cache=1024, token=token))
            self.assertEqual((values["last"], hidden), (80001., set()))

    def test_prompt_graphs_without_such_a_product(self):
        path = self.file(prompts=(128, 32), cache=1024, slope=80, floats="prefill")
        self.assertEqual(largest.used_graphs(s := skim(path), largest.products(s))[2], {"decode": 1})
        self.assertAlmostEqual(self.values(path)[0]["eye"], 1 + 1023 * 80, delta=1)

    def test_state_shape_known_only_after_the_call(self):
        sizes = dict(prompts=(128,), cache=256, slope=1)
        self.assertEqual(self.values(self.file(**sizes, dynamic=[1, 1, 16])), self.values(self.file(**sizes)))
        with self.assertRaisesRegex(ValueError, "kv_cache_c_0"):
            self.values(self.file(**sizes, dynamic=[1, 16, 1]))

    def test_a_state_of_another_shape(self):
        """It can not be handed on, so `decode` reads the ends of the texts from their first token."""
        path = self.file(prompts=(128,), cache=200, slope=1, scales={"decode": 4}, turned=True)
        self.assertEqual(self.values(path)[0]["eye"], 4 * 200)

    def test_without_a_mask(self):
        path = self.file(prompts=(128, 16), cache=256, no_mask=True)
        self.assertFalse(half_places.possible(skim(path)))  # so `file` does not name a form that it would refuse
        with self.assertRaisesRegex(Refused, "no mask"):
            half_places.choose(Container(path), None, skim(path), 1)
        self.assertTrue(half_places.possible(skim(self.file(prompts=(128, 16), cache=256))))

    def test_what_the_other_texts_add(self):
        """A matrix in `decode` alone gets the rise of the largest value of all matrices of its shape that stand in two graphs."""
        shapes = {"a": (4, 4), "b": (8, 4), "c": (8, 4), "last": (8, 4), "other": (2, 4)}
        found = {name: largest.Matrix(name, shape, 9, {}) for name, shape in shapes.items()}
        near = lambda rows: {key: [round(v, 6) for v in pair] for key, pair in rows.items()}
        whole, same = {"a": [50., 20.], "b": [6., 6.], "c": [8., 3.]}, {"a": [5., 20.], "b": [4., 6.], "c": [1., 3.]}
        one = same | {"last": [3., 7.], "other": [1., 1.]}
        values, unknown = largest.together({"prefill": whole, "decode": one}, {"prefill": same, "decode": one}, found)
        self.assertEqual((near(values), unknown), (whole | {"last": [6, 7], "other": [10, 1]}, set()))
        twice = {key: [2 * v for v in pair] for key, pair in same.items()}
        self.assertEqual(largest.together({"prefill": whole, "decode": twice}, {"prefill": same, "decode": twice}, found)[0]["a"], [100, 40])
        alone = largest.together({"prefill": whole, "decode": {"last": [3., 7.]}}, {"prefill": same, "decode": {"last": [1., 7.]}}, found)
        self.assertEqual(alone[0]["last"], [3, 7])  # it read every text
        zero = {"b": [0., 5.], "last": [3., 7.]}
        self.assertIn("last", largest.together({"prefill": whole, "decode": zero}, {"prefill": same, "decode": zero}, found)[1])
        still = {"prefill": {"b": [1., 80000.]}, "decode": {"b": [1., 0.]}}, {"prefill": {"b": [1., 0.]}, "decode": {"b": [1., 0.]}}
        self.assertEqual(largest.together(*still, found), ({"b": [1., 80000.]}, {"b"}))  # what was read is never lost
        for odd in (float("nan"), float("inf")):
            rows = {"prefill": {"b": [odd, 1.]}, "decode": {"b": [1., 1.], "last": [3., 7.]}}, {"prefill": {"b": [1., 1.]}, "decode": {"b": [1., 1.], "last": [3., 7.]}}
            self.assertFalse(all(v < half_places.LINE for v in largest.together(*rows, found)[0]["last"]))


if __name__ == "__main__":
    unittest.main()

"""Which tokens each graph reads, on small decoders whose products give a value that is known: 1 + slope * position, times the scale of the graph."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tiny_file
from test_half_places import skim, weights_inside
from tiny_file import OP, TYPE

from fast import half_places, largest, precision
from fast.container import Container
from fast.errors import Refused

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

"""Read the packed graphs and compare both picture towers with their independent references."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from fast import arguments, check_pictures, check_qwen_eye, contract, forms, picture_graph as pix, pictures, pixtral, qwen_graph as qwen, read_hf
from fast.container import Container, Source
from fast.errors import Refused, Unusable
from fast.graph import Graph, INT32, Model
from fast.old_graph import Model as Written
from tests.picture_counts import COMMON, PARTS, count, variants
from tests.picture_model import VISION, pictures as random_weights
from tests.test_file import fast
from tests.test_lighton import lighton
from tests.test_original import Folder, run_model
from tests.test_qwen_pictures import VISION as QWEN, eye, small

MASK, ROTATION, PATCHES = COMMON
JOIN, NORM = "picture_feed_forward.joined", "picture_norm.mean_first"
FEW, MANY = PARTS


def packed(module, c, weights, *marks):
    return b"".join(module.encoder(c, weights, *marks).graph())


def selected(c, *names):
    return replace(c, forms=frozenset(names))


class Graphs(Folder):
    def setUp(self):
        super().setUp()
        lighton(self.folder)
        self.c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 24, 8)
        self.weights = random_weights()
        self.marks = np.random.default_rng(42).normal(size=(2, self.c.text)).astype("f4")
        self.q, self.original = eye()

    def check(self, c, weights, changed=None):
        path = self.folder / "eye"
        if isinstance(c, pixtral.Vision):
            shape = self.folder / "rows"
            path.write_bytes(packed(pix, c, changed or weights, self.marks))
            shape.write_bytes(pix.output_rows(c.cells, c.text, "serving_default"))
            rows = check_pictures.verify(c, weights, self.marks, [path, shape], 1)
        else:
            path.write_bytes(packed(qwen, c, weights))
            rows = check_qwen_eye.verify(c, weights, [path], 1)
        self.assertLess(max(row["unexplained"] for row in rows), 1e-5)
        return Written(Source(path)).signature("serving_default")

    def test_default_bytes(self):
        for module, c, w, expected in (
            (pix, self.c, self.weights, ("4e23a4c94bfb7bc7185c4f18a854bb208438b767ce78ddbe9d64c84e1d401c68",
                                       "4eef580a7bce2c80c76e409b4a89188a76b84500c692d48e3c53fefb31690608")),
            (qwen, self.q, self.original, ("7236294ad911e170c2eee27b94047b981fc043332dde5ceee573ac5933d97bd4",
                                          "5a12bfe040dbb0299ddbb8f4080205843f2e0da3373d9f496e4d50e761167d27"))):
            for bits, digest in zip((8, 16), expected):
                marks = (self.marks,) if module is pix else ()
                self.assertEqual(sha256(packed(module, replace(c, bits=bits), w, *marks)).hexdigest(), digest)

    def test_forms_and_combinations(self):
        for c, weights, own in ((self.c, self.weights, JOIN), (self.q, self.original, NORM)):
            # Use small maps to exercise uneven cuts on the small encoders.
            row = c.heads*4*c.cells
            with patch.dict(pix.MAP_LIMITS, {FEW: 40*row, MANY: 15*row}):
                for bits in (8, 16):
                    for name, switches in variants(own):
                        with self.subTest(model=c.name, bits=bits, form=name):
                            config = selected(replace(c, bits=bits), *switches)
                            signature = self.check(config, weights)
                            ops = signature.graph.operators
                            kinds = [o.kind for o in ops]
                            parts = 3 if FEW in switches else 7 if MANY in switches else 1
                            self.assertEqual(kinds.count("SOFTMAX"), parts*c.layers)
                            self.assertEqual(kinds.count("odml.swiglu"), c.layers if JOIN in switches else 0)
                            self.assertEqual(kinds.count("RSQRT"), 2*c.layers+1 if NORM in switches else 0)
                            transposes = 2 if ROTATION in switches and own == NORM else 4
                            self.assertEqual(kinds.count("TRANSPOSE"), transposes*c.layers + int(PATCHES in switches))
                            if JOIN in switches:
                                for op in ops:
                                    if op.kind == "odml.swiglu":
                                        self.assertEqual(op.attributes["gate_size"], c.inner)
                                        self.assertEqual(op.inputs[0].shape[-1], 2*c.inner)
                            if NORM in switches:
                                self.assertEqual(list(contract.Net(signature).norms()), [])
                            if MASK in switches:
                                makers = {t: o for o in ops for t in o.outputs}
                                for op in ops:
                                    if op.kind == "SOFTMAX":
                                        product = makers[op.inputs[0]]
                                        self.assertEqual(product.kind, "BATCH_MATMUL")
                                        self.assertEqual([x.shape[-1] for x in product.inputs], [c.head+4]*2)
                            if bits == 8:
                                values = sum(np.prod(t.shape) for t in signature.graph.tensors if t.type == "INT8")
                                self.assertEqual(pictures.memory(config)["matrix_values"], values)
                                if not switches:
                                    before = count(signature.graph)
                                    multiplies = kinds.count("MUL")
                                elif name == ROTATION:
                                    self.assertEqual(kinds.count("MUL"), multiplies - 2*c.layers + 1)
                                elif name == MASK:
                                    self.assertEqual(count(signature.graph)[3] - before[3], 4*c.heads*(4*c.cells)**2*c.layers)
                                elif name in PARTS or name in (JOIN, NORM):
                                    self.assertEqual(count(signature.graph)[3], before[3])

    def test_cut_keys(self):
        # Force the cut of the keys, including a short last block. One
        # softmax still sees the entire picture in each mask representation.
        with patch.object(pix.textures, "LIMIT", 9):
            for c, weights in ((self.c, self.weights), (self.q, self.original)):
                for forms in ((), (MASK,)):
                    sig = self.check(selected(replace(c, cells=13), *forms), weights)
                    maps = [o.outputs[0].shape for o in sig.graph.operators if o.kind == "SOFTMAX"]
                    self.assertTrue(all(m[-1] == 52 for m in maps))

    def test_middle(self):
        vision = dict(hidden_size=128, intermediate_size=320, patch_size=8)
        c, w = eye(QWEN | vision | dict(num_heads=4, depth=3))
        p = replace(self.c, hidden=128, inner=320, heads=4, patch=8, layers=3)
        data = random_weights(VISION | vision | dict(num_attention_heads=4, num_hidden_layers=3))
        for config, weights, own in ((c, w, NORM), (p, data, JOIN)):
            for bits in (8, 16):
                with self.subTest(model=config.name, bits=bits):
                    self.check(selected(replace(config, cells=97, bits=bits), *COMMON, MANY, own), weights)

    def test_memory(self):
        for c in (self.c, self.q):
            page = replace(c, cells=1564, hidden=768, heads=12, inner=3072, patch=16, layers=12)
            before = pictures.memory(page)
            compact = pictures.memory(selected(page, PATCHES))
            self.assertEqual(before["matrix_values"] - compact["matrix_values"], 8847360)
            self.assertEqual(before["stored_bytes"] - compact["stored_bytes"], 8847360 + 3*768*16)
            self.assertEqual(before["expanded_bytes"] - compact["expanded_bytes"], 4*8847360)
            wider = pictures.memory(selected(page, MASK))
            self.assertGreater(wider["stored_bytes"], before["stored_bytes"])
            self.assertGreater(wider["live_bytes"], before["live_bytes"])
            for name, rows in ((FEW, 1564), (MANY, 391)):
                self.assertEqual(pictures.memory(selected(page, name))["attention_bytes"], 4*12*6256*rows)
        wide = replace(self.c, inner=2048)
        self.assertLess(pictures.memory(selected(wide, JOIN))["live_bytes"], pictures.memory(wide)["live_bytes"])

    def test_maps_per_signature(self):
        c, w = eye(QWEN | dict(hidden_size=96, num_heads=12, depth=1))
        c = replace(c, cells=1564, smaller=(256, 784))
        for choice, expected in ((FEW, (1, 2, 4)), (MANY, (1, 5, 16))):
            selected_sizes = selected(c, MASK, choice)
            model = Written(Source(packed(qwen, selected_sizes, w)))
            live = 0
            for (name, one), parts in zip(selected_sizes.graphs(), expected, strict=True):
                ops = model.signature(name).graph.operators
                maps = [o.outputs[0].shape for o in ops if o.kind == "SOFTMAX"]
                self.assertEqual(len(maps), parts)
                self.assertEqual(sum(m[-2] for m in maps), 4*one.cells)
                self.assertEqual(pictures.memory(one)["attention_bytes"], 4*max(np.prod(m) for m in maps))
                live += pictures.memory(one)["live_bytes"]
            self.assertEqual(pictures.memory(selected_sizes)["live_bytes"], live)
        for choice in PARTS:
            for cells in range(1, 2049):
                n = 4*cells
                rows = pix.map_rows(12, n, [choice])
                self.assertTrue(1 <= rows <= n)
                self.assertLessEqual(12*rows*n, pix.MAP_LIMITS[choice])
        self.assertEqual(pix.map_rows(12, 6256), 894)

    def test_one_more_valid_cell(self):
        padding = pix.padding

        def longer(g, c, x):
            moved = g.concat([pix.integer(g, 0), g.slice(x, [0, 0], [1, c.cells-1])], 1)
            return padding(g, c, moved)

        with patch.object(pix, "padding", longer), self.assertRaisesRegex(Refused, "unused cells"):
            self.check(selected(self.c, MASK), self.weights)

    def test_missing_part(self):
        parts = pix.in_parts

        def omitted(g, q, rows, attended):
            _, heads, n, width = g.shapes[q]
            first = [1, heads, rows, width]
            rest = g.slice(q, [0, 0, rows, 0], [1, heads, n-rows, width])
            return g.concat([g.constant(np.zeros(first), first), parts(g, rest, rows, attended)], 2)

        for choice in PARTS:
            with patch.dict(pix.MAP_LIMITS, {choice: 2*96*25}), patch.object(pix, "in_parts", omitted), self.assertRaisesRegex(Refused, "encoder"):
                self.check(selected(self.q, choice), self.original)

    def test_wrong_gate(self):
        other = self.weights.copy()
        layer = "vision_tower.transformer.layers.0.feed_forward."
        gate, up = (layer + name + "_proj.weight" for name in ("gate", "up"))
        other[gate], other[up] = other[up], other[gate]
        with self.assertRaisesRegex(Refused, "encoder"):
            self.check(selected(self.c, JOIN), self.weights, other)

    def test_wrong_sign(self):
        with patch.object(qwen, "waves", lambda g, c, cos, sin: (cos, sin, True)), self.assertRaisesRegex(Refused, "encoder"):
            self.check(selected(self.q, ROTATION), self.original)

    def test_patch_order(self):
        transpose = Graph.transpose

        def exchanged(g, x, order):
            y = transpose(g, x, order)
            c, p = self.c, self.c.patch
            if g.shapes[y] != [2*c.cells, 2, p, 3*p]:
                return y
            cells = g.reshape(y, [c.cells, 2, 2, 3*p*p])
            return g.reshape(transpose(g, cells, [0, 2, 1, 3]), g.shapes[y])

        with patch.object(Graph, "transpose", exchanged), self.assertRaisesRegex(Refused, "encoder"):
            self.check(selected(self.c, PATCHES), self.weights)

    def test_missing_mean(self):
        subtract = Graph.subtract

        def unchanged(g, x, mean):
            if len(g.shapes[x]) == 3 and g.shapes[x][-1] == self.q.hidden:
                return x
            return subtract(g, x, mean)

        with patch.object(Graph, "subtract", unchanged), self.assertRaisesRegex(Refused, "encoder"):
            self.check(selected(self.q, NORM), self.original)

    def test_extreme_scores(self):
        from ai_edge_litert.interpreter import Interpreter

        c = selected(replace(self.c, cells=2, heads=1, hidden=8), MASK)
        g = Model().graph("serving_default")
        q, k, v = [g.tensor([1, 1, 8, 8], name=name) for name in "qkv"]
        positions = g.tensor([1, 2], INT32, "x")
        seen = pix.attended_rows(g, c, q, k, v, pix.padding(g, c, positions))
        pix.signed(g, dict(q=q, k=k, v=v, x=positions), dict(y=seen))
        runtime = Interpreter(model_content=g.model.serialize(), num_threads=1)
        runtime.allocate_tensors()
        run = runtime.get_signature_runner()
        query = np.zeros((1, 1, 8, 8), "f4")
        query[..., 0] = 1
        key = np.zeros_like(query)
        key[..., 0] = [-10000, 0, 1, -9999, 9999, 10000, 10001, -10000]
        values = np.eye(8, dtype="f4")[None, None]
        got = run(q=query, k=key, v=values, x=np.array([[0, -1]], "i4"))["y"]
        scores = key[0, 0, :, 0].astype("f8")
        scores[4:] -= 10000
        expected = np.exp(scores - scores.max())
        np.testing.assert_allclose(got[0], np.tile(expected/expected.sum(), (8, 1)), atol=1e-6)

    def test_nearly_constant_rows(self):
        from ai_edge_litert.interpreter import Interpreter

        c = selected(self.q, NORM)
        g = Model().graph("serving_default")
        x = g.tensor([1, 2, c.hidden], name="x")
        name = "visual.blocks.0.norm1"
        y = qwen.layer_norm(g, c, self.original, x, name)
        pix.signed(g, dict(x=x), dict(y=y))
        runtime = Interpreter(model_content=g.model.serialize(), num_threads=1)
        runtime.allocate_tensors()
        rows = np.full((1, 2, c.hidden), 512., "f4")
        rows[0, 1, ::2] += 1/1024
        got = runtime.get_signature_runner()(x=rows)["y"]
        expected = check_qwen_eye.norm(rows.astype("f8"), self.original, name, c.epsilon)
        np.testing.assert_allclose(got, expected, atol=1e-6)


class Commands(Folder):
    def test_names_and_conflicts(self):
        for name in (*COMMON, *PARTS, JOIN, NORM):
            self.assertEqual(arguments.form_name(name), name)
            self.assertEqual(arguments.file_form(name), name)
            entry, = [e for e in forms.load()["forms"] if e["id"] == name]
            self.assertEqual(entry["status"], "switch")
            for place in ("prompt", "decode"):
                with self.assertRaisesRegex(argparse.ArgumentTypeError, "without a prefix"):
                    arguments.form_name(place + ":" + name)
        args = self.folder, self.folder / "none.litertlm", "--bits", 8, "--threads", 1
        with self.assertRaisesRegex(Unusable, "need --pictures"):
            run_model(*args, "--form", MASK)
        with self.assertRaisesRegex(Unusable, "few.*many"):
            run_model(*args, "--pictures", "--form", FEW, "--form", MANY)
        lighton(self.folder, vision_config=VISION | dict(intermediate_size=63))
        with self.assertRaisesRegex(Refused, "Omit --form picture_feed_forward.joined.*divisible by 4"):
            run_model(*args, "--pictures", "--form", JOIN)

    def test_model_and_file(self):
        for make, cells, own in ((lighton, "12", JOIN), (small, "6,12", NORM)):
            make(self.folder)
            path = self.folder / (own + ".litertlm")
            report = self.folder / (own + ".json")
            names = *COMMON, MANY, JOIN, NORM
            switches = [arg for name in names for arg in ("--form", name)]
            status, text = run_model(self.folder, path, "--pictures", "--bits", 8, "--threads", 1, "--context", 256,
                                     "--picture-cells", cells, "--json", report, "--why", "--form", "decode:attention.two_products", *switches)
            self.assertEqual(status, 0, text)
            box = Container(path)
            box.check_hashes()
            for name in names:
                self.assertIn("--form " + name, box.system["made_with"])
            saved = json.loads(report.read_text())
            self.assertIn(MANY + " leaves the attention maps unchanged", text)
            self.assertIn(saved["pictures"]["parts_note"], text)
            self.assertEqual(set(saved["pictures"]["forms"]), {*COMMON, MANY, own})
            self.assertEqual(saved["pictures"]["parts"], [dict(cells=n, rows=4*n, count=1) for n in map(int, cells.split(","))])
            self.assertFalse(any(k.startswith("picture_") for parts in saved["form"].values() for k in parts))
            self.assertEqual(saved["form"]["decode"]["attention"], "two_products")
            new = self.folder / "new.litertlm"
            status, text = fast("file", path, new, "--threads", 1, "--form", MASK)
            self.assertEqual(status, 3, text)
            self.assertRegex(text.strip().splitlines()[-1], r"^Rebuild .* model MODEL .*--pictures --form picture_mask.in_scores\.$")
            status, text = fast("file", path, new, "--threads", 1, "--form", FEW, "--form", MANY)
            self.assertEqual(status, 2, text)
            self.assertIn("either picture_parts.few or picture_parts.many", text)
            self.assertFalse(new.exists())

"""One-operator GPU contracts, and the same checks at the command boundary."""
import io
import runpy
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import contract, decoder, pack, picture_graph, pictures, textures
from fast.check_conditions import check_input, compare_conditions
from fast.check_file import File
from fast.container import Container, Source
from fast.errors import Refused
from fast.graph import Graph, INT32, Model, OP, tfl
from fast.hf_config import to_config
from fast.old_graph import Model as Written
from tests import hybrid_fixture, test_minicpm_pictures as mini
from tests.test_contract import written
from tests.test_file import Folder, fast
from tests.test_original import run_model


def lookup(method, shape=(8,)):
    model = Model()
    g = model.graph("serving_default")
    ids = g.tensor(list(shape), INT32)
    ports = {"ids": ids}
    if method == "constant":
        table = g.constant(range(48), [16, 3])
    else:
        ports["pixels"] = table = g.tensor([16, 3])
        if method == "reshape":
            table = g.reshape(table, [8, 6])
    if method == "gather":
        y = g.gather(table, ids)
    else:
        y = g.op(OP.EMBEDDING_LOOKUP, [ids, table], [8, g.shapes[table][-1]])
    model.signature(g, ports, {"features": y})
    return model.serialize()


def product(*shapes, transpose=False, fc=False):
    model = Model()
    for i, (h, m, k, n) in enumerate(shapes):
        g = model.graph(f"vision_{i}")
        x = g.tensor([1, h, m, k])
        if fc:
            w = g.tensor([n, k])
            y = g.linear(x, w)
        elif transpose:
            w = g.tensor([1, h, n, k])
            y = g.product(x, w)
        else:
            w = g.tensor([1, h, k, n])
            y = g.op(OP.BATCH_MATMUL, [x, w], [1, h, m, n], options=tfl.BatchMatMulOptionsT())
        model.signature(g, {"x": x, "w": w}, {"y": y})
    return model.serialize()


def findings(data):
    return list(contract.gpu_inputs([(Written(Source(data)), "picture ")]))


class Checks(Folder):
    def write_eye(self, data, backend="gpu,cpu"):
        notes = dict(model_type=pictures.ENCODER, backend_constraint=backend)
        pack.write_sections(self.old, [
            ("TFLiteModel", dict(model_type="tf_lite_prefill_decode"), lambda: [written("max", (), 4)]),
            ("TFLiteModel", notes, lambda: [data]),
        ])

    def test_picking_pixels(self):
        for method in ("input", "reshape"):
            fault, = findings(lookup(method))
            self.assertEqual((fault.check, fault.effect), ("computed_table", contract.REFUSED))
        for method in ("constant", "gather"):
            self.assertFalse(findings(lookup(method)))
        fault, = findings(lookup("gather", (1, 8)))
        self.assertEqual((fault.check, fault.effect), ("gather", contract.REFUSED))

    def test_a_graph_without_a_signature(self):
        model = Model()
        g = model.graph("main")
        pixels, ids = g.tensor([16, 3]), g.tensor([8], INT32)
        model.signature(g, {"pixels": pixels, "ids": ids}, {"features": g.op(OP.EMBEDDING_LOOKUP, [ids, pixels], [8, 3])})
        model.schema.signatureDefs = []
        fault, = findings(model.serialize())
        self.assertEqual(fault.check, "computed_table")

    def test_the_old_decoder_does_not_stop_a_command(self):
        """The rewrite takes such a table away, and a new tokenizer leaves every graph as it is."""
        with patch.object(contract, "input_rules", lambda models: [("gather", contract.REFUSED, "a test", prefix + "decode") for _, prefix in models]):
            self.write_eye(product((1, 1, 4, 4)))
            with self.assertRaisesRegex(Refused, "picture decode"):
                check_input(Container(self.old), "gpu")
            args = SimpleNamespace(command="file", path=None, form=["text.original"], json=None)
            runpy.run_path(str(Path(__file__).parents[1] / "fast.py"))["check_decoder"](str(self.old), args)
            self.old.unlink()
            self.write_eye(product((1, 1, 4, 4)), backend="cpu")
            self.assertIsNone(check_input(Container(self.old), "gpu"))

    def test_both_spellings_of_attention(self):
        for kind, keys, values in (("odml.sdpa_transposed", (1, 12, 4096, 64), (1, 12, 64, 4096)),
                                   ("odml.scaled_dot_product_attention", (1, 4096, 12, 64), (1, 4096, 12, 64))):
            q, k, v = (SimpleNamespace(shape=x, type="FLOAT32") for x in (keys, keys, values))
            self.assertEqual(textures.attention(SimpleNamespace(kind=kind, inputs=[q, k, v])), (16, 12288))

    def test_dimensions(self):
        # The right operand after adjoints determines the packed dimensions.
        for shape, want in [((96, 512, 1024, 72), "18 x 24576"), ((16, 16, 2049, 64), "16 x 8208"),
                            ((21, 32, 1601, 37), "10 x 8421"), ((1, 16, 64, 32769), "8194 x 16")]:
            for adj in (False, True):
                note, = findings(product(shape, transpose=adj))
                self.assertIn(want, note.text)
                self.assertEqual(note.effect, contract.OTHER)
        self.assertFalse(findings(product((16, 128, 2048, 64), (1, 32769, 64, 32))))
        self.assertFalse(findings(product((1040, 4, 72, 48), (96, 8, 1024, 72), transpose=True)))
        self.assertTrue(findings(product((96, 9, 1024, 72), transpose=True)))
        self.assertFalse(findings(product((1, 1, 64, 157184), fc=True)))
        note, = findings(product((1, 16, 64, 157184), fc=True))
        self.assertIn("39296 x 16", note.text)

    def test_tall_storage_and_filters(self):
        model = Model()
        for i, shape in enumerate(([1, 1040, 48, 72], [1, 1, 157184])):
            g = model.graph(f"storage_{i}")
            x = g.tensor(shape)
            model.signature(g, {"x": x}, {"y": g.softmax(x)})
        self.assertFalse(findings(model.serialize()))
        model = Model()
        g = model.graph("filter")
        x, w = g.tensor([1, 3, 18, 8400]), g.tensor([8, 3, 3, 8400])
        y = g.op(OP.CONV_2D, [x, w, -1], [1, 1, 16, 8], options=tfl.Conv2DOptionsT())
        model.signature(g, {"x": x, "w": w}, {"y": y})
        note, = findings(model.serialize())
        self.assertIn("2 x 18900", note.text)

    def test_one_notice(self):
        self.write_eye(product((12, 894, 6256, 64), (96, 512, 1024, 72), (16, 1024, 8580, 64)))
        with redirect_stdout(io.StringIO()) as out:
            check_input(Container(self.old), "gpu")
        line, = out.getvalue().splitlines()
        for word in ("16 x 34320", "Apple", "fewer cells", "smaller grid"):
            self.assertIn(word, line)
        result = compare_conditions(None, File(self.old))
        self.assertTrue(result.passed)
        self.assertIn("34320", result.sentence)

    def test_commands(self):
        self.write_eye(lookup("reshape"))
        for command in [("look", self.old), ("file", self.old, self.new, "--no-test"),
                        ("draft", self.old, "copy", self.new, "--no-test")]:
            with self.subTest(command=command[0]):
                status, message = fast(*command)
                self.assertNotEqual(status, 0)
                self.assertIn("EMBEDDING_LOOKUP", message)
                self.assertFalse(self.new.exists())
        with self.assertRaisesRegex(Refused, "constant table"):
            check_input(Container(self.old), "gpu")
        self.assertIsNone(check_input(Container(self.old), "cpu"))
        self.assertFalse(compare_conditions(None, File(self.old)).passed)
        self.old.unlink()
        self.write_eye(lookup("reshape"), backend="cpu")
        self.assertIsNone(check_input(Container(self.old), "gpu"))
        self.assertIsNone(compare_conditions(None, File(self.old)))

    def test_model_rejects_regression_before_packing(self):
        mini.checkpoint(self.folder, mini.OCR)
        gather = Graph.gather

        def previous(g, table, ids, axis=0):
            if axis == 0 and g.shapes[table][-1] == 3*8:  # lines of 8 pixels in three colours
                return g.op(OP.EMBEDDING_LOOKUP, [ids, table], [*g.shapes[ids], 3*8])
            return gather(g, table, ids, axis)

        with patch.object(Graph, "gather", previous), patch.object(picture_graph.Bound, "graph", side_effect=AssertionError):
            with self.assertRaisesRegex(Refused, "EMBEDDING_LOOKUP"):
                run_model(self.folder, self.new, "--pictures", "--bits", 4, "--picture-cells", 4,
                          "--picture-grid", "3x2", "--context", 512, "--prompt-lengths", 16)
        self.assertFalse(self.new.exists())

    def test_head_limits(self):
        for heads, n, d in ((96, 1024, 72), (144, 1024, 72), (648, 196, 64), (108, 1600, 64),
                            (16, 8580, 64), (16, 8192, 80), (16, 16384, 72), (147456, 4, 72)):
            group = textures.heads_per_group(heads, n, d)
            self.assertLessEqual(max(textures.size(group, n, d)), 8192)
            if textures.packed(n, d, n, True):
                self.assertLessEqual(max(textures.size(group, d, n)), 8192)

    def test_padding_and_small_matrices(self):
        for k, n in [(64, 32), (40, 48), (32, 64), (8, 128)]:
            batch = 32768//k + 32
            self.assertFalse(findings(product((batch, 32, k, n))))
            self.assertTrue(findings(product((batch, 32, k, n+1))))
        self.assertTrue(findings(product((544, 32, 65, 4))))

    def test_cache(self):
        # A prompt with two query heads for each KV head has twice as many product rows.
        config = tuple(dict(heads=20, kv_heads=10, head_dim=128, cache=4096).items())
        self.assertFalse(findings(written("max", config, 4)))
        warning, = findings(written("max", config, 16))
        self.assertIn("32 x 10240", warning.text)
        self.assertIn("prefill_16", warning.where)

    def test_separate_cache_buffers(self):
        for kind in hybrid_fixture.MODELS:
            c = replace(to_config(hybrid_fixture.settings(kind)), heads=16, kv_heads=8,
                        hidden=2048, head_dim=128, linear_heads=16, linear_value=128)
            self.assertFalse(findings(decoder.write_graph(replace(c, cache=4096), "max", [16])))
            note, = findings(decoder.write_graph(replace(c, cache=4097), "max", [16]))
            self.assertIn("32 x 8200", note.text)

    def test_decoder_without_drafts(self):
        config = tuple(dict(heads=20, kv_heads=10, head_dim=128, cache=4096).items())
        self.assertNotIn("texture", [f.check for f in contract.broken(Written(Source(written("max", config, 16))))])

    def test_encoders_that_ran(self):
        """Files of these encoders read their pages on real GPUs. Their graphs stay as they were timed."""
        for cells, heads in ((1564, 12), (784, 12), (2145, 16), (784, 16)):
            c = SimpleNamespace(cells=cells, heads=heads, head=64, hidden=64*heads, patch=16, forms=frozenset())
            self.assertEqual(picture_graph.map_heads(c), heads)

"""Small changes that can escape a numerical comparison of the whole picture."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_minicpm, check_qwen_eye, decoder, embedder, minicpm_graph, minicpm_slices, ocr_graph
from fast import picture_graph, pictures, pixtral, qwen_graph, read_hf
from fast.container import Source
from fast.errors import Refused
from fast.graph import Graph, INT32, Model, OP, tfl
from fast.old_graph import Model as Written
from fast.prove_new import prove_graph
from tests import ocr_model, picture_model, test_minicpm_pictures as mini
from tests.qwen_memory import walk
from tests.test_moe_layer import stand_weights
from tests.test_original import Folder
from tests.test_qwen_pictures import eye


class Pictures(Folder):
    def test_grid_reads_the_actual_size(self):
        weights, marks = mini.checkpoint(self.folder)
        c = mini.settings(self.folder, (4,), grid=(1, 2))
        source = minicpm_slices.source_pixels

        def fixed(g, extent, target, side, shape):
            # Always assume the input fills the grid.
            zero = g.multiply(extent, picture_graph.integer(g, 0))
            count = g.add(zero, picture_graph.integer(g, target//side))
            return source(g, count, target, side, shape)

        path, adapter = self.folder/"grid", self.folder/"adapter"
        adapter.write_bytes(minicpm_graph.adapter(c))
        with patch.object(minicpm_slices, "source_pixels", fixed):
            path.write_bytes(b"".join(minicpm_graph.encoder(c, weights, marks).graph()))
        with self.assertRaisesRegex(Refused, "stretched grid"):
            check_minicpm.verify(c, weights, marks, [path, adapter], 1)

    def test_previous_turn_in_proof(self):
        ocr_model.checkpoint(self.folder, 128, "UnlimitedOCR")
        c = read_hf.read_model(self.folder, 256).config
        op = Graph.op

        def forget(g, kind, inputs, *args, **kwargs):
            if kind == OP.LESS_EQUAL and g.shapes[inputs[0]] == [1, 1, 1, c.cache] and not hasattr(g, "limited"):
                # Look for the end of the prompt only in the first two slots.
                g.limited = True
                limit = g.constant([1], [1]*4, INT32)
                inputs = [inputs[0], op(g, OP.MINIMUM, [inputs[1], limit], [1]*4, INT32)]
            return op(g, kind, inputs, *args, **kwargs)

        def prove(graph):
            return prove_graph(graph, c, stand_weights(c))

        self.assertLess(prove(decoder.write_graph(c, "max", [16])), 1e-10)
        with patch.object(Graph, "op", forget):
            graph = decoder.write_graph(c, "max", [16])
        with self.assertRaisesRegex(Refused, "signature decode"):
            prove(graph)

    def test_token_bounds(self):
        for first, last, padding in ((0, 52, 4), (1, 52, 4), (0, 51, 4), (0, 52, 0), (0, 51, 0)):
            g = Model().graph("decode_embedder")
            ids = g.tensor([1, 1], INT32)
            x = g.op(OP.MAXIMUM, [ids, g.constant([first], [1, 1], INT32)], [1, 1], INT32)
            x = g.op(OP.MINIMUM, [x, g.constant([last], [1, 1], INT32)], [1, 1], INT32)
            table = g.constant(np.zeros((53, 8)), [53, 8])
            y = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(x, [1]), table], [1, 8])
            out = g.concat([y, g.constant(np.zeros(padding), [1, padding])], 1) if padding else y
            g.model.signature(g, {"token_ids": ids}, {"embeddings": g.reshape(out, [1, 1, 8 + padding])})
            call = Written(Source(g.model.serialize())).signature("decode_embedder")
            weight = SimpleNamespace(shape=(53, 8), at=call.graph.tensors[table].place[0])
            if (first, last) == (0, 52):
                embedder.prove_table(call, weight, padding)
            else:
                with self.assertRaisesRegex(Refused, "vectors of the tokens"):
                    embedder.prove_table(call, weight, padding)

    def test_quiet_product(self):
        c, weights = eye()
        c = replace(c, cells=13, forms=frozenset([picture_graph.TINY]))
        weights["visual.blocks.0.mlp.linear_fc2.weight"] *= .001
        project = qwen_graph.projected
        parts = []

        def repeat(g, c, weights, part, name, *args):
            if name == "visual.blocks.0.mlp.linear_fc1":
                parts.append(part)
                if len(parts) == 2:
                    part = parts[0]
            return project(g, c, weights, part, name, *args)

        path = self.folder/"tiles"
        with patch.object(qwen_graph, "projected", repeat):
            path.write_bytes(b"".join(qwen_graph.encoder(c, weights).graph()))
        with self.assertRaisesRegex(Refused, "unused encoder slice"):
            check_qwen_eye.verify(c, weights, [path], 1)

    def test_feature_type(self):
        from fast import check_ocr

        c, weights = eye()
        _, document, page = ocr_model.checkpoint(self.folder, 128)
        signed = picture_graph.signed

        def half(g, inputs, outputs):
            outputs["features"] = g.cast(outputs["features"], tfl.TensorType.FLOAT16)
            return signed(g, inputs, outputs)

        for module, data, config, verify, why in ((qwen_graph, weights, c, check_qwen_eye.verify, "features"),
                                                  (ocr_graph, document, page, check_ocr.verify, "picture rows")):
            path = self.folder/"eye"
            with patch.object(qwen_graph if module == qwen_graph else picture_graph, "signed", half):
                path.write_bytes(b"".join(module.encoder(config, data).graph()))
            with self.assertRaisesRegex(Refused, why):
                verify(config, data, [path], 1)

    def test_document_ports(self):
        _, weights, c = ocr_model.checkpoint(self.folder, 128)
        actual = walk(Written(Source(b"".join(ocr_graph.encoder(c, weights).graph()))))
        estimate = pictures.memory(c)
        for key in ("largest_bytes", "attention_bytes", "live_bytes", "expanded_bytes"):
            self.assertEqual(estimate[key], actual[key])

    def test_unchanged_maps(self):
        few = "picture_parts.few"
        _, weights, c = ocr_model.checkpoint(self.folder, 128)
        c = replace(c, forms=frozenset([few]))
        model = ocr_graph.encoder(c, weights).model
        self.assertIn(few + " leaves the attention maps unchanged", pictures.parts_note(c, model))
        with patch.dict(picture_graph.MAP_LIMITS, {few: 4096}):
            self.assertIsNone(pictures.parts_note(c, model))
        c, weights = eye()
        c = replace(c, forms=frozenset([picture_graph.TINY, "picture_parts.many"]))
        model = qwen_graph.encoder(c, weights).model
        self.assertIn("picture_tiles.tiny takes precedence", pictures.parts_note(c, model))

    def test_map_needs_a_whole_row(self):
        for form in picture_graph.TILED:
            patches = picture_graph.MAP_LIMITS[form] // 16 + 4
            self.assertEqual(picture_graph.map_rows(16, patches, [form]), 1)

    def test_pixtral_coordinates(self):
        picture_model.checkpoint(self.folder)
        c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 13, 8, (1, 7))
        c = replace(c, forms=frozenset([picture_graph.TILES]))
        packed = picture_graph.encoder(c, picture_model.pictures(), np.ones((2, c.text), "f4"))
        actual = walk(Written(Source(b"".join(packed.graph()))))
        self.assertEqual(pictures.memory(c)["live_bytes"], actual["live_bytes"])

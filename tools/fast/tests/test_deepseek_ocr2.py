"""DeepSeek-OCR-2: learned queries read the cells of a page through a mask of two kinds."""
import itertools
import json
import math
import warnings
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_ocr, metadata, ocr, ocr_eye, ocr_graph, picture_graph, pictures, pixtral, read_hf
from fast.check_file import File
from fast.check_pictures import rounded
from fast.container import Container, Source
from fast.errors import Refused, Unusable
from fast.graph import Graph
from fast.old_graph import Model
from tests import ocr_model
from tests.picture_model import save
from tests.qwen_memory import walk
from tests.test_docling_pictures import command, read, runtime
from tests.test_original import Folder, run_model
from tests.test_pictures import png

# The published settings, and each name of a weight with the numbers that stand at its marks and with its shape.
SOURCE = json.loads(Path(__file__).with_name("deepseek_ocr2.json").read_text())
SMALL = dict(query_layers=2, query_heads=4, key_heads=2, query_inner=24)
LAYERS = "model.qwen2_model.model.model."


def write(folder, name, data):
    (folder / (name+".json")).write_text(json.dumps(data))


def checkpoint(folder, size=256):
    """The small decoder of the first model, with the encoders of the second."""
    config, weights, _ = ocr_model.checkpoint(folder, size)
    weights = {k: w for k, w in weights.items() if not k.startswith(ocr.EYES)}
    sam = config["vision_config"]["width"]["sam_vit_b"]
    config.update(architectures=["DeepseekOCR2ForCausalLM"],
                  vision_config=dict(image_size=size, mlp_ratio=3.7362, model_name="deepencoderv2", model_type="vision",
                                     width={"sam_vit_b": sam, "qwen2-0-5b": dict(dim=32)}),
                  projector_config=dict(model_type="mlp_projector", projector_type="linear", input_dim=32, n_embed=64))
    write(folder, "config", config)
    write(folder, "processor_config", SOURCE["processor_config"] | dict(candidate_resolutions=[[size, size]]))
    eye = ocr_eye.settings(folder, read_hf.read_settings(folder)[2], [256], 8, frozenset())
    rng = np.random.default_rng(1284)
    for key, shape in eye.shapes():
        gain = len(shape) == 1 and key.endswith("norm.weight") or ".norm" in key and key.endswith("weight") or "neck.1.w" in key or "neck.3.w" in key
        scale = .12 if len(shape) == 1 or "pos" in key else .62 / np.sqrt(np.prod(shape[1:]))
        if "q_proj.weight" in key or "k_proj.weight" in key:
            scale *= 3  # so that every row has keys that it prefers
        if "query" in key:
            scale = .5
        weights[key] = rng.normal(float(gain), scale, shape).astype("<f4")
    save(folder, {key: ("F32", a) for key, a in weights.items()})
    return config, weights, eye


def laid(eye, grid, **changes):
    """The same encoder for another grid of tiles."""
    return replace(eye, cells=256 + 144*math.prod(grid), tiles=grid, **{"prepared": True} | changes)


def published():
    """Every weight of the checkpoint with its shape."""
    for name, marks, shape in SOURCE["tensors"]:
        for numbers in itertools.product(*marks):
            whole = name
            for number in numbers:
                whole = whole.replace("#", str(number), 1)
            yield whole, tuple(shape)


class DeepseekOcr2(Folder):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(ocr_eye.QUERY_SIZES, SMALL))

    def verify(self, c, graph_weights, weights):
        path = self.folder/"eye.tflite"
        path.write_bytes(b"".join(ocr_graph.encoder(c, graph_weights).graph()))
        return check_ocr.verify(c, weights, [path], 1)

    def test_published(self):
        """The settings as they stand in the repository, and the name and the shape of each of its 2,707 weights."""
        for name in ("config", "processor_config"):
            write(self.folder, name, SOURCE[name])
        tensors = {name: (None, SOURCE["dtype"], list(shape), 0) for name, shape in published()}
        self.assertEqual(len(tensors), 2707)
        with patch.dict(ocr_eye.QUERY_SIZES, query_layers=24, query_heads=14, key_heads=2, query_inner=4864), patch.object(
                read_hf, "read_tensors", return_value=tensors):
            model = read_hf.read_model(self.folder, 4096)
            c = model.config
            self.assertEqual(c, check_checkpoint.original(self.folder, 4096).config)
            self.assertEqual((c.layers, c.hidden, c.heads, c.vocab, c.mixture.experts, c.mixture.chosen), (12, 1280, 10, 129280, 64, 6))
            for cells, image, slots in ((256, (1024, 1024), 257), (832, (1536, 1536), 833), (1120, (2304, 1536), 1121)):
                eye = ocr_eye.settings(self.folder, c, [cells], 8, frozenset())
                self.assertEqual((eye.cells, eye.image, eye.slots, eye.tile, eye.head), (cells, image, slots, 768, 64))
                pixtral.Weights(eye, tensors)
                costs = ocr_graph.costs(eye)
                print(cells, "cells,", costs["operators"], "operators, largest", costs["largest_bytes"], "bytes")
                self.assertLessEqual(costs["largest_bytes"], 256 << 20)
            self.assertEqual(replace(eye, prepared=True).image, (2304+1024, 1536))
            # Every grid of the original program, and none else.
            for rows, cols in itertools.product(range(1, 8), repeat=2):
                count = rows*cols
                if count > 6:
                    with self.assertRaisesRegex(Unusable, "2 to 6 tiles"):
                        ocr_eye.settings(self.folder, c, (), 8, frozenset(), (rows, cols))
                    continue
                one = ocr_eye.settings(self.folder, c, (), 8, frozenset(), (rows, cols))
                self.assertEqual((one.cells, one.slots), (256, 257) if count == 1 else (256+144*count, 257+144*count))
                prepared = replace(one, prepared=True)
                self.assertEqual(prepared.image, (1024, 1024) if count == 1 else (768*rows+1024, max(768*cols, 1024)))
                self.assertLessEqual(ocr_graph.costs(prepared)["largest_bytes"], 256 << 20)
            # Each weight belongs to the decoder or to the encoder, and to one of them only.
            shapes = dict(eye.shapes())
            self.assertEqual({k: s for k, s in published() if k.startswith(ocr.eyes(SOURCE["config"]))}, shapes)
            with self.assertRaisesRegex(Refused, "query_768"):
                pixtral.Weights(eye, {k: e for k, e in tensors.items() if "query_768" not in k})
            with self.assertRaisesRegex(Refused, "image_newline"):
                pixtral.Weights(eye, tensors | {ocr_eye.LINE: (None, "BF16", [1280], 0)})

    def test_settings(self):
        config, _, _ = checkpoint(self.folder)
        decoder = read_hf.read_settings(self.folder)[2]
        processor = read(self.folder, "processor_config")

        def refused(why, cells=256, **changes):
            write(self.folder, "config", changes.get("config", config))
            write(self.folder, "processor_config", processor | changes.get("processor", {}))
            with self.subTest(why, **changes), self.assertRaisesRegex(Refused, why):
                ocr_eye.settings(self.folder, decoder, [cells], 8, frozenset())

        vision, width = config["vision_config"], config["vision_config"]["width"]
        for key, value in (("image_size", 320), ("model_name", "deeplip_b_l"), ("mlp_ratio", 4), ("model_type", "clip"), ("patch_size", 14)):
            refused(key, config=config | dict(vision_config=vision | {key: value}))
        for tower, key, value in (("qwen2-0-5b", "dim", 36), ("qwen2-0-5b", "layers", 2), ("sam_vit_b", "window", 7),
                                  ("sam_vit_b", "global_attn_indexes", [2])):
            other = vision | dict(width=width | {tower: width[tower] | {key: value}})
            refused("vision heads" if key == "dim" else key, config=config | dict(vision_config=other))
        refused("projector_config", config=config | dict(projector_config=config["projector_config"] | dict(input_dim=64)))
        refused("vision_config", config=config | dict(vision_config=vision | dict(width={"sam_vit_b": width["sam_vit_b"]})))
        refused("clip-l-14-224", config=config | dict(vision_config=vision | dict(width=width | {"clip-l-14-224": {}})))
        refused("global_view_pos", config=config | dict(global_view_pos="tail"))
        refused("candidate_resolutions", config=config | dict(candidate_resolutions=[[768, 768]]))
        for key, value in (("image_mean", [.4]*3), ("image_std", [1.]*3), ("normalize", False), ("patch_size", 14), ("downsample_ratio", 2),
                           ("image_token", "<img>"), ("tile_size", 640), ("crop", True)):
            refused(key, processor={key: value})
        refused("choose 256, 832 or 1120", cells=856)
        refused("choose 256, 832 or 1120", cells=688)
        with self.assertRaisesRegex(Unusable, "2x3 has 1120 cells"):
            ocr_eye.settings(self.folder, decoder, [832], 8, frozenset(), (2, 3))
        write(self.folder, "config", config)
        write(self.folder, "processor_config", processor)
        self.assertEqual(ocr_eye.settings(self.folder, decoder, [1120], 8, frozenset(), (2, 3)).grid, (2, 3))
        # A width that fits the small decoder is refused beside the published one.
        with patch.object(ocr_eye, "fixed", side_effect=ocr_eye.fixed) as fixed, self.assertRaisesRegex(Refused, "image_size"):
            write(self.folder, "config", config)
            ocr_eye.settings(self.folder, replace(decoder, hidden=1280), [256], 8, frozenset())
        self.assertTrue(fixed.called)
        write(self.folder, "config", config | dict(architectures=["DeepseekOCR3ForCausalLM"]))
        with self.assertRaisesRegex(Refused, "architectures"):
            read_hf.read_settings(self.folder)

    def test_two_models_of_one_type(self):
        """The first model keeps CLIP, and the second refuses its cell counts."""
        _, _, first = ocr_model.checkpoint(self.folder, 256)
        self.assertEqual((type(first), first.name), (ocr_eye.Vision, "SAM and CLIP"))
        with self.assertRaisesRegex(Refused, "656, 856 or 1156"):
            ocr_eye.settings(self.folder, read_hf.read_settings(self.folder)[2], [1120], 8, frozenset())

    def test_text_only(self):
        checkpoint(self.folder)
        code, log = run_model(self.folder, self.folder/"text.litertlm", "--bits", 8, "--threads", 1, "--context", 512)
        self.assertEqual(code, 0, log)
        self.assertIn("language part only", log)

    def test_line_by_line(self):
        _, weights, eye = checkpoint(self.folder)
        rng = np.random.default_rng(7)
        for c in (eye, laid(eye, (2, 2)), laid(eye, (3, 2)), laid(eye, (1, 3)), laid(eye, (3, 1))):
            image = rng.random((*c.image, 3))
            tiles, overview = [], image
            if c.prepared:
                h, w = c.grid
                tiles = [image[i*192:i*192+192, j*192:j*192+192] for i in range(h) for j in range(w)]
                overview = image[h*192:, :256]
            expected = infer(weights, tiles, overview)
            np.testing.assert_allclose(check_ocr.QueryReader(c, weights).page(image), expected, atol=1e-9)
            for bits in (8, 16):
                path = self.folder/"eye.tflite"
                path.write_bytes(b"".join(ocr_graph.encoder(replace(c, bits=bits), weights).graph()))
                got = check_ocr.opened([path], 1, lambda _, run: run(images=image[None].astype("f4"))["features"][0])
                self.assertEqual(got.shape, expected.shape)
                error = np.linalg.norm(got-expected) / np.linalg.norm(expected)
                print(c.grid, bits, "bits, relative difference from the line by line computation", error)
                self.assertLess(error, .05 if bits == 8 else .002)

    def test_grids(self):
        _, weights, eye = checkpoint(self.folder)
        for grid in ((1, 1), (2, 2), (3, 2), (2, 3), (2, 1)):
            for prepared in (False, True) if math.prod(grid) > 1 else (False,):
                c = laid(eye, grid, prepared=prepared, bits=16 if grid == (2, 2) else 8) if math.prod(grid) > 1 else eye
                rows = self.verify(c, weights, weights)
                self.assertEqual(len(rows), 1 + c.grid[0]*c.grid[1])
                print(grid, prepared, c.bits, max(r["encoder"] for r in rows), max(r["unexplained"] for r in rows))

    def test_memory(self):
        """The estimate agrees with a walk through the graph and through its constants."""
        _, weights, eye = checkpoint(self.folder)
        for c in (eye, laid(eye, (3, 2)), laid(eye, (2, 1))):
            data = b"".join(ocr_graph.encoder(c, weights).graph())
            model = Model(Source(data))
            estimate, actual = pictures.memory(c), walk(model)
            for key in ("largest_bytes", "attention_bytes", "live_bytes", "expanded_bytes"):
                self.assertEqual(estimate[key], actual[key], key)
            self.assertEqual(len(model.signature("serving_default").graph.operators), estimate["operators"])
            self.assertLess(abs(estimate["stored_bytes"] / actual["stored_bytes"] - 1), .1)

    def test_operators(self):
        """A layer of the second transformer, at any number of views: one matrix for q, k and v, two products and one softmax."""
        _, weights, eye = checkpoint(self.folder)
        for cells in (256, 1120):
            kinds = []
            for count in (1, 2):
                c = replace(eye if cells == 256 else laid(eye, (3, 2), prepared=False), query_layers=count)
                graph = Model(Source(b"".join(ocr_graph.encoder(c, weights).graph()))).signature("serving_default").graph
                kinds.append(Counter(op.kind for op in graph.operators if op.kind != "RESHAPE"))
                self.assertLessEqual(max(len(t.shape) for t in graph.tensors), 4)
            more = kinds[1] - kinds[0]
            views = 1 if cells == 256 else 2  # the tiles are one batch
            self.assertEqual({k: n // views for k, n in more.items()}, {
                "odml.rms_norm": 2, "FULLY_CONNECTED": 5, "DEQUANTIZE": 5, "BATCH_MATMUL": 2, "SOFTMAX": 1, "TRANSPOSE": 2,
                "SLICE": 7, "CONCATENATION": 2, "LOGISTIC": 1, "MUL": 6, "ADD": 6} | ({} if cells == 256 else {"DEQUANTIZE": 2}))

    def test_faults(self):
        """A mask, an order, a place or a pairing that differs from the original program changes the page and is seen."""
        _, weights, eye = checkpoint(self.folder)
        eye = laid(eye, (2, 2))
        self.assertLess(max(r["unexplained"] for r in self.verify(eye, weights, weights)), 1e-4)

        def fails(name, other, why="cells"):
            with self.subTest(getattr(other, "__name__", name)), patch.object(ocr_graph, name, other), self.assertRaisesRegex(Refused, why):
                self.verify(eye, weights, weights)

        def triangle(n):
            return np.tri(2*n, dtype=bool)

        def everything(n):
            return np.ones((2*n, 2*n), bool)

        def no_later_cells(n):
            return ocr_graph_visible(n) & ~(np.eye(2*n, k=1, dtype=bool) & (np.arange(2*n) < n))

        def cells_read_queries(n):
            return ocr_graph_visible(n) | (np.arange(2*n)[:, None] < n)

        def one_query_ahead(n):
            return ocr_graph_visible(n) | (np.arange(2*n) <= np.arange(2*n)[:, None]+1)

        def not_itself(n):
            return ocr_graph_visible(n) & ~np.diag(np.arange(2*n) >= n)

        def queries_alone(n):
            row, key = np.indices((2*n, 2*n)) >= n
            return ocr_graph_visible(n) & (row == key)

        ocr_graph_visible = ocr_graph.visible
        for mask in (triangle, everything, no_later_cells, cells_read_queries, one_query_ahead, not_itself, queries_alone):
            fails("visible", mask)

        tables = ocr_graph.query_tables

        def changed(g, tensor, change):
            data = g.model.schema.buffers[g.sub.tensors[tensor].buffer].data
            return g.constant(change(np.frombuffer(bytes(data), "f4").reshape(g.shapes[tensor])), g.shapes[tensor])

        def places_again(g, c, n):
            """The queries count their places from zero."""
            *turns, mask = tables(g, c, n)
            return *(changed(g, t, lambda x: np.concatenate([x[:, :, :n]]*2, 2)) for t in turns), mask

        def turned_back(g, c, n):
            cos, sin, mask = tables(g, c, n)
            return cos, changed(g, sin, np.negative), mask

        fails("query_tables", places_again)
        fails("query_tables", turned_back)

        attention = ocr_graph.query_attention

        def heads_in_turn(g, c, w, x, layer, tables):
            """Query heads 0, 2 read key head 0, and heads 1, 3 key head 1."""
            transpose, d = g.transpose, c.head

            def other(rows, order):
                result = transpose(rows, order)
                if g.shapes[result][1] == c.query_heads + 2*c.key_heads:
                    return g.gather(result, g.integers([0, 2, 1, 3, 4, 5, 6, 7]), 1)
                return result

            with patch.object(g, "transpose", other):
                return attention(g, c, w, x, layer, tables)

        fails("query_attention", heads_in_turn)

        def columns_first(g, c, w, cells):
            return queried(g, c, w, g.transpose(cells, [0, 2, 1, 3]))

        def without_last_norm(g, c, w, cells):
            norm = picture_graph.norm
            with patch.object(picture_graph, "norm", lambda g, x, gain, eps: x if gain is last else norm(g, x, gain, eps)):
                return queried(g, c, w, cells)

        queried, last = ocr_graph.queried, weights[ocr_eye.QUERY_NORM]
        fails("queried", columns_first)
        fails("queried", without_last_norm)

        blocks = ocr_graph.blocks

        def down_first(g, x, side):
            result = blocks(g, x, side)
            return g.gather(result, g.integers([0, 2, 1, 3])) if side == eye.tile else result

        fails("blocks", down_first)
        concat = Graph.concat

        def overview_first(g, parts, axis):
            return concat(g, [parts[1], parts[0], parts[2]] if len(parts) == 3 and axis == 1 else parts, axis)

        with patch.object(Graph, "concat", overview_first), self.assertRaisesRegex(Refused, "cells"):
            self.verify(eye, weights, weights)
        for name in (ocr_eye.TILE, ocr_eye.OVERVIEW, ocr_eye.QUERY_LAYERS+"1.self_attn.k_proj.bias"):
            with self.subTest(name), self.assertRaisesRegex(Refused, "cells"):
                self.verify(eye, weights | {name: weights[name][::-1]}, weights)
        with self.assertRaisesRegex(Refused, "view separator"):
            self.verify(eye, weights | {ocr_eye.END: -weights[ocr_eye.END]}, weights)

    def test_head_groups(self):
        """A GPU with narrower textures gets the key heads in groups, each with the rows of its own query heads."""
        _, weights, eye = checkpoint(self.folder)
        c = laid(eye, (2, 2))
        with patch.object(picture_graph.textures, "LIMIT", 24):
            self.assertLess(max(r["unexplained"] for r in self.verify(c, weights, weights)), 1e-4)
        graph = Model(Source(self.folder/"eye.tflite")).signature("serving_default").graph
        maps = Counter(op.outputs[0].shape for op in graph.operators if op.kind == "SOFTMAX")
        # Rows and keys: 2 x 32 and 32 in the overview, 2 x 18 and 18 in the four tiles with their eight key heads.
        self.assertEqual({s: n for s, n in maps.items() if s[2] == 2*s[3]}, {(1, 2, 64, 32): 2, (1, 4, 36, 18): 4})

    def test_hidden_exponent(self):
        _, weights, c = checkpoint(self.folder)
        name = ocr_eye.QUERY_LAYERS + "0.self_attn."
        reader = check_ocr.QueryReader(c, weights)
        x = np.eye(c.clip)[:2]
        for side in "qk":
            weights[name+side+"_proj.bias"][:] = 0
            matrix = weights[name+side+"_proj.weight"]
            matrix[:] = 0
            matrix[0, int(side == "k")] = 80
        with np.errstate(over="raise"):
            self.assertTrue(np.isfinite(reader.read(x, name)).all())

    def test_mask_cancellation(self):
        _, weights, c = checkpoint(self.folder)
        # A weak last projection hides the wrong entry in the page average.
        weights[ocr_eye.QUERY_LAYERS + "1.self_attn.o_proj.weight"] *= .01
        add = Graph.add

        def cancel(g, scores, mask):
            nonlocal layer
            if g.shapes[mask] == [1, 1, 64, 32] and g.shapes[scores] == [1, 2, 64, 32]:
                layer += 1
                if layer == 2:
                    bias = np.zeros(g.shapes[scores])
                    bias[0, 0, row, col] = 10000
                    scores = add(g, scores, g.constant(bias, bias.shape))
            return add(g, scores, mask)

        for row, col in ((30, 31), (0, 16)):
            layer = 0
            with self.subTest(row=row), patch.object(Graph, "add", cancel), self.assertRaisesRegex(Refused, "query-key"):
                self.verify(c, weights, weights)

    def test_scores_beside_the_mask(self):
        """A hidden score of more than 10,000 would come through the mask."""
        _, weights, eye = checkpoint(self.folder)
        larger = {k: w*400 if k.endswith(("layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight")) and "qwen2" in k else w
                  for k, w in weights.items()}
        with self.assertRaisesRegex(Refused, "mask of -10,000"):
            self.verify(eye, larger, larger)

    def test_one_wrong_entry(self):
        """At the published sizes, one key too few changes a page by less than the numbers are allowed to differ. The mask itself shows it."""
        for cells in (1, 2, 144, 256):
            np.testing.assert_array_equal(check_ocr.hidden_keys(cells), infer_mask(cells) != 0)
        _, weights, eye = checkpoint(self.folder)
        visible = ocr_graph.visible

        def first_cell_hidden(n):
            mask = visible(n).copy()
            mask[n, 0] = False
            return mask

        def last_query_seen(n):
            mask = visible(n).copy()
            mask[2*n-2, 2*n-1] = True
            return mask

        for c in (eye, laid(eye, (2, 2))):
            for fault in (first_cell_hidden, last_query_seen):
                with self.subTest(fault.__name__), patch.object(ocr_graph, "visible", fault):
                    with self.assertRaisesRegex(Refused, "the mask of the learned queries"):
                        self.verify(c, weights, weights)
        # A mask for one of the three entries that the heads of a key head share, and a product without a mask.
        tables = ocr_graph.query_tables

        def one_head(g, c, n):
            cos, sin, mask = tables(g, c, n)
            data = np.frombuffer(bytes(g.model.schema.buffers[g.sub.tensors[mask].buffer].data), "f4").reshape(g.shapes[mask]).copy()
            data[0, 0, 2*n + n, 0] = -10000
            return cos, sin, g.constant(data, data.shape)

        with patch.object(ocr_graph, "query_tables", one_head), self.assertRaisesRegex(Refused, "the mask of the learned queries"):
            self.verify(eye, weights, weights)
        path = self.folder/"eye.tflite"
        path.write_bytes(b"".join(ocr_graph.encoder(eye, weights).graph()))
        check_ocr.compare_masks(eye, Model(Source(path)))
        with self.assertRaisesRegex(Refused, "number of masks"):
            check_ocr.compare_masks(replace(eye, query_layers=3), Model(Source(path)))

    def test_the_grid_of_a_page(self):
        """The choice of dynamic_preprocess and infer, for sizes of every shape, and at the same distance from two grids."""
        rng = np.random.default_rng(11)
        sizes = [(768, 768), (768, 769), (769, 768), (1240, 1754), (1754, 1240), (1000, 1000), (1080, 1920), (600, 4000), (4000, 600), (500, 1000),
                 *((int(w*k), int(h*k)) for w, h in ((5, 4), (7, 4), (5, 2), (7, 2)) for k in (180, 250, 300, 400, 700)),
                 *rng.integers(200, 4000, (400, 2)).tolist()]
        seen = set()
        for width, height in sizes:
            wanted = infer_grid(width, height)
            self.assertEqual(ocr_eye.page_grid(width, height), wanted, (width, height))
            seen.add(wanted)
        self.assertEqual(seen, set(ocr_eye.query_grids()))
        # The range that the command prints holds for the shapes inside it.
        for rows, cols in ocr_eye.query_grids()[1:]:
            low, _, _, _, high, *_ = ocr_eye.shapes_for((rows, cols), 768, 6, 2).split()
            for ratio in (float(low)*1.001 + .001, min(float(high), 9)*.999):
                self.assertEqual(ocr_eye.page_grid(round(3000*ratio), 3000), (rows, cols), ratio)

    @patch.dict("sys.modules", PIL=None)
    def test_prepared_page(self):
        """The tiles from one resized page, and the page in its own shape on a grey square below them."""
        rng = np.random.default_rng(3)
        for (height, width), cells, grid in (((350, 250), 1120, (3, 2)), ((250, 350), (2, 3), (2, 3)), ((300, 310), 832, (2, 2)), ((400, 200), (2, 1), (2, 1))):
            image = rng.integers(256, size=(height, width, 3), dtype="u1")
            rows, cols = grid
            page = ocr_eye.prepare_page(image, cells, 256)
            self.assertEqual(page.shape, (rows*192+256, max(cols*192, 256), 3))
            np.testing.assert_array_equal(page[:rows*192, :cols*192], ocr_eye._resize(image, rows*192, cols*192))
            np.testing.assert_array_equal(page[rows*192:, :256], ocr_eye.pad_page(image, 256))
            np.testing.assert_array_equal(page[rows*192:, 256:], 127)
            np.testing.assert_array_equal(page[:rows*192, cols*192:], 127)
            # The same page belongs to no other grid, and is not stretched in silence.
            for other in ocr_eye.query_grids()[1:]:
                if other != grid:
                    with self.assertRaisesRegex(ValueError, f"{width} by {height} pixels with the grid {rows}x{cols}, and this file has {other[0]}x{other[1]}"):
                        ocr_eye.prepare_page(image, other, 256)
            self.assertEqual(ocr_eye.prepare_page(image, (1, 4), 256, stretch=True).shape, (192+256, 4*192, 3))
            with self.assertWarnsRegex(UserWarning, f"grid {rows}x{cols}, and this file has 1x1"):
                np.testing.assert_array_equal(ocr_eye.prepare_page(image, (1, 1), 256), ocr_eye.pad_page(image, 256))
        small = rng.integers(256, size=(190, 120, 3), dtype="u1")
        with self.assertRaisesRegex(ValueError, "with the grid 1x1"):
            ocr_eye.prepare_page(small, 1120, 256)
        # A matching grid needs no warning beyond the missing Pillow dependency.
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            page = ocr_eye.prepare_page(small, (1, 1), 256)
            np.testing.assert_array_equal(page, ocr_eye.pad_page(small, 256))
        self.assertEqual(len(seen), 1)
        self.assertIn("Install Pillow", str(seen[0].message))
        self.assertTrue((page[:, :40] == 127).all() and (page[:, 60:200] != 127).any())
        for cells in (257, 700, (7, 1), [4, 2]):
            with self.assertRaisesRegex(ValueError, "832 or 1120"):
                ocr_eye.prepare_page(small, cells)

    def test_pillow(self):
        """Pillow chooses the order of the resize passes and the width of very narrow pages."""
        try:
            from PIL import Image, ImageOps
        except ImportError:
            self.skipTest("Pillow is not installed")
        rng = np.random.default_rng(3)
        for width, height in ((1240, 1754), (1754, 1240), (1000, 1000), (900, 2000), (431, 1777), (2000, 333), (640, 701),
                              (1400, 2400), (3, 2048), (1, 2070)):
            blocks = rng.integers(256, size=(height//16+1, width//16+1, 3), dtype="u1")
            rgb = blocks.repeat(16, 0).repeat(16, 1)[:height, :width]
            image = Image.fromarray(rgb)
            grid = ocr_eye.page_grid(width, height)
            padded = ImageOps.pad(image, (1024, 1024), color=(127, 127, 127))
            cases = [(grid, grid, 768)]
            if (width, height) in ((1400, 2400), (1, 2070)):
                cases.extend([(856, (3, 2), 640), (256, (1, 1), 0)])
            for cells, (rows, cols), tile in cases:
                with self.subTest(width=width, height=height, cells=cells):
                    page = ocr_eye.prepare_page(rgb, cells)
                    np.testing.assert_array_equal(page[-1024:, :1024], padded)
                    if rows*cols > 1:
                        w, h = cols*tile, rows*tile
                        np.testing.assert_array_equal(page[:h, :w], image.resize((w, h)))

    @patch.dict("os.environ", COLUMNS="80")
    def test_picture_help(self):
        with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit):
            run_model("--help")
        help_text = out.getvalue().split("\n  --picture-mode ", 1)[1]
        mode, grid = help_text.split("\n  --picture-grid ")
        for section, families in ((mode, ("MiniCPM", "DeepSeek-OCR", "Unlimited-OCR", "InternVL")),
                                  (grid.split("\n  --pictures ")[0], ("DeepSeek-OCR-2", "Kimi-VL", "MiniCPM", "Granite", "InternVL", "LLaVA", "Idefics3"))):
            lines = section.splitlines()[1:]
            self.assertEqual(len(lines), len(families))
            for line, family in zip(lines, families):
                self.assertTrue(line.strip().startswith(family), line)

    def test_repetition(self):
        checkpoint(self.folder)
        config = read_hf.read_settings(self.folder)[2]
        for generation in ({}, dict(no_repeat_ngram_size=0)):
            write(self.folder, "generation_config", generation)
            notes = metadata.describe(self.folder, config)[1]
            self.assertIn(ocr.NO_REPEATS, notes)
            self.assertIn("20 tokens in the example", ocr.NO_REPEATS)
            self.assertIn("35 in the evaluation", ocr.NO_REPEATS)
        write(self.folder, "generation_config", dict(no_repeat_ngram_size=7))
        notes = metadata.describe(self.folder, config)[1]
        self.assertTrue(any("no_repeat_ngram_size" in note for note in notes), notes)

    def test_prepared_file(self):
        checkpoint(self.folder)

        def written(name, *options):
            code, log = run_model(self.folder, self.folder/(name+".litertlm"), "--pictures", "--bits", 8, "--threads", 1, "--context", 512, *options)
            self.assertEqual(code, 0, log)
            self.assertIn(ocr.NO_REPEATS, log)
            self.assertIn("subtracts 10,000", log)
            self.assertIn("only on this test page", log)
            return log

        log = written("tall", "--picture-mode", "prepared", "--picture-cells", 1120)
        for words in ("384 by 832 RGB pixels, 8-bit matrices, 71 tokens", "ocr_eye.prepare_page(rgb, (3, 2), size=256)", "with a grey border",
                      "3x2 tiles, then the whole page", "0.583333 < width/height < 0.833333", "approximate", "ocr_eye.page_grid",
                      "7 views of one page, largest relative errors over the views"):
            self.assertIn(words, log)
        log = written("wide", "--picture-mode", "prepared", "--picture-grid", "2x3")
        self.assertIn("576 by 640 RGB pixels, 8-bit matrices, 71 tokens", log)
        self.assertIn("1.25 < width/height < 1.75", log)
        made = origin(self.folder/"wide.litertlm")
        self.assertIn("--picture-grid 2x3 --picture-mode prepared", made)
        self.assertNotIn("--picture-cells", made)
        log = written("stretched", "--picture-grid", "2x1")
        self.assertIn("This file stretches every page to 192 by 384 pixels", log)
        self.assertIn("Add --picture-mode prepared", log)
        write(self.folder, "generation_config", dict(no_repeat_ngram_size=0))
        log = written("one", "--picture-grid", "1x1", "--picture-default", 256)
        for words in ("ocr_eye.prepare_page(rgb, (1, 1), size=256)", "no side has more than 192 pixels", "1 view of one page"):
            self.assertIn(words, log)
        for why, options in (("--picture-grid .* or --picture-cells 832 or 1120", ["--picture-mode", "prepared"]), ("2 to 6 tiles", ["--picture-grid", "4x2"]),
                             ("4x1 has 832 cells", ["--picture-grid", "4x1", "--picture-cells", 1120]), ("--picture-mode 4x", ["--picture-mode", "4x"]),
                             ("picture-default 832", ["--picture-grid", "1x4", "--picture-default", 1120])):
            with self.assertRaisesRegex(Unusable, why):
                run_model(self.folder, self.folder/"none.litertlm", "--pictures", "--bits", 8, "--threads", 1, *options)

    def test_mask_of_the_finished_file(self):
        """A file whose encoder was exchanged after the proof does not keep its name."""
        checkpoint(self.folder)
        visible, encoder = ocr_graph.visible, ocr_graph.encoder

        def other(n):
            mask = visible(n).copy()
            mask[n, 0] = False
            return mask

        def wrong(c, weights):
            with patch.object(ocr_graph, "visible", other):
                return encoder(c, weights)

        new = self.folder/"new.litertlm"
        with patch.object(ocr_graph, "encoder", wrong), patch.object(check_ocr, "verify", return_value=[dict(encoder=0., unexplained=0., lowest_score=0.)]):
            with self.assertRaisesRegex(Refused, "the mask of the learned queries"):
                run_model(self.folder, new, "--pictures", "--bits", 8, "--threads", 1, "--context", 512)
        self.assertFalse(new.exists())

    def test_two_kinds_of_notes(self):
        """The first model gets neither the note on repeated runs nor the words on the grid."""
        ocr_model.checkpoint(self.folder, 128)
        code, log = run_model(self.folder, self.folder/"first.litertlm", "--pictures", "--bits", 8, "--threads", 1, "--context", 512)
        self.assertEqual(code, 0, log)
        self.assertNotIn("no_repeat_ngram_size", log)
        self.assertIn("Center the page on a square background", log)
        with self.assertRaisesRegex(Unusable, "--picture-grid"):
            run_model(self.folder, self.folder/"first2.litertlm", "--pictures", "--bits", 8, "--threads", 1, "--picture-grid", "2x2")

    def test_command(self):
        """The whole command with its checks, and a conversation: the rows that the decoder gets and the first words of the reply."""
        import litert_lm as lm

        _, weights, c = checkpoint(self.folder)
        with redirect_stdout(StringIO()) as log:
            status = command(self.folder, "page")
        self.assertEqual(status, 0, log.getvalue())
        print("\n".join(log.getvalue().replace(str(self.folder)+"/", "").splitlines()[-4:]))
        self.assertIn("17 tokens", log.getvalue())
        path = self.folder/"resultpage.litertlm"
        meta = metadata.LlmMetadata.FromString(bytes(Container(path).data(Container(path).sections[0])))
        self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens], [[1]])
        image = png(self.folder/"page.png", 256, 256)
        message = dict(role="user", content=[image, dict(type="text", text="<|grounding|>Convert the document to markdown. ")])
        asked = "\n<|grounding|>Convert the document to markdown."
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), runtime(path, self.folder) as engine:
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                self.assertEqual(talk.render_message_to_string(message), "<|image_pad|>"+asked)
                talk.send_message(message, max_output_tokens=4)
                trace = talk.get_debug_artifacts().trace_log_path
                ids = [t for line in trace.read_text().splitlines() for t in json.loads(line)["token_ids"][0]]
                words = engine.tokenize(asked)
                self.assertEqual(talk.token_count, 1+c.slots+len(words)+len(ids))
        rgb = np.broadcast_to(np.array([128, 255, 32])/255., (*c.image, 3))
        rows = infer({k: stored_bits(k, w) for k, w in weights.items()}, [], rgb)
        table = ocr_model.stored(File(path), read_hf.read_model(self.folder, 1024))
        prompt = np.vstack([table["model.embed_tokens.weight"][0], rows, table["model.embed_tokens.weight"][words]])
        expected = []
        for _ in ids:
            expected.append(int(ocr_model.logits(table, prompt)[-1].argmax()))
            prompt = np.vstack([prompt, table["model.embed_tokens.weight"][expected[-1]]])
        self.assertEqual(ids, expected)


def stored_bits(name, w):
    """The encoder keeps its matrices in 8 bits, one scale for each row."""
    if not name.endswith(".weight") or w.ndim < 2 or "query_" in name or not name.startswith(ocr.eyes(SOURCE["config"])):
        return w
    return rounded(w.reshape(len(w), -1), 8).reshape(w.shape)


def origin(path):
    """The command that the file names."""
    return Container(path).system["made_with"]


def infer_grid(width, height):
    """infer, dynamic_preprocess and find_closest_aspect_ratio of modeling_deepseekocr2.py. They name the columns first."""
    if width <= 768 and height <= 768:
        return 1, 1
    min_num, max_num, image_size = 2, 6, 768
    target_ratios = set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                        if i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    best_ratio_diff = float("inf")
    for ratio in target_ratios:
        ratio_diff = abs(width / height - ratio[0] / ratio[1])
        if ratio_diff < best_ratio_diff:
            best_ratio_diff, best_ratio = ratio_diff, ratio
        elif ratio_diff == best_ratio_diff and width * height > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio[1], best_ratio[0]


# The forward passes of deepencoderv2.py and modeling_deepseekocr2.py in their order and with their axes, in numpy.


def infer(weights, patches, image_ori):
    """`patches` and `image_ori` hold RGB from 0 to 1, as ToTensor leaves it. Returns the rows that replace the image tokens."""
    w = {k: np.asarray(x, "f8") for k, x in weights.items()}

    def features(image):
        x = (image.transpose(2, 0, 1)[None] - .5) / .5
        x = qwen2_decoder_as_encoder(w, sam_model(w, x))
        return x[0] @ w["model.projector.layers.weight"].T + w["model.projector.layers.bias"]

    local_features = [features(patch) for patch in patches]
    return np.concatenate([*local_features, features(image_ori), w["model.view_seperator"][None, :]], axis=0)


def conv2d(x, kernel, stride, padding):
    k = kernel.shape[2]
    x = np.pad(x[0], ((0, 0), (padding, padding), (padding, padding)))
    size = (x.shape[1]-k)//stride + 1
    out = np.empty((1, len(kernel), size, size))
    for i in range(size):
        for j in range(size):
            out[0, :, i, j] = np.tensordot(kernel, x[:, i*stride:i*stride+k, j*stride:j*stride+k], 3)
    return out


def resized(x, size, antialias):
    """F.interpolate along the first axis: bicubic with antialias, or linear. Half pixel centers in both."""
    scale = len(x)/size
    out = np.zeros((size, *x.shape[1:]))
    for i in range(size):
        center = (i+.5)*scale
        if antialias:
            total = 0
            for j in range(len(x)):
                t = abs(j+.5-center) / max(scale, 1)
                share = (1.5*t-2.5)*t*t+1 if t < 1 else ((-.5*t+2.5)*t-4)*t+2 if t < 2 else 0
                out[i] += share*x[j]
                total += share
            out[i] /= total
        else:
            at = max(center-.5, 0)
            low = min(int(at), len(x)-1)
            high = min(low+1, len(x)-1)
            out[i] = x[low]*(1-at+low) + x[high]*(at-low)
    return out


def layer_norm(x, weight, bias):
    return (x-x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True)+1e-6)*weight + bias


def softmax(x):
    x = np.exp(x-x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def sam_attention(w, p, x):
    _, high, wide, d = x.shape
    q, k, v = (x.reshape(-1, d) @ w[p+"qkv.weight"].T + w[p+"qkv.bias"]).reshape(high*wide, 3, 2, -1).transpose(1, 2, 0, 3)
    scores = q @ k.transpose(0, 2, 1) * (d//2)**-.5
    rel = {}
    for axis, size in (("h", high), ("w", wide)):
        table = w[p+"rel_pos_"+axis]
        rel[axis] = table if len(table) == 2*size-1 else resized(table, 2*size-1, False)
    for a in range(high*wide):
        for b in range(high*wide):
            by_row, by_column = a//wide - b//wide + high-1, a % wide - b % wide + wide-1
            scores[:, a, b] += q[:, a] @ (rel["h"][by_row] + rel["w"][by_column])
    out = (softmax(scores) @ v).transpose(1, 0, 2).reshape(x.shape)
    return out @ w[p+"proj.weight"].T + w[p+"proj.bias"]


def sam_model(w, x):
    s = "model.sam_model."
    x = conv2d(x, w[s+"patch_embed.proj.weight"], 16, 0) + w[s+"patch_embed.proj.bias"][:, None, None]
    x = x.transpose(0, 2, 3, 1)
    size = x.shape[1]
    table = w[s+"pos_embed"][0]
    if len(table) != size:
        table = resized(resized(table, size, True).swapaxes(0, 1), size, True).swapaxes(0, 1)
    x = x + table
    for i in range(2):
        p = s+f"blocks.{i}."
        y = layer_norm(x, w[p+"norm1.weight"], w[p+"norm1.bias"])
        if i == 0:  # the second block is global
            full = -(-size//14)*14
            y = np.pad(y, ((0, 0), (0, full-size), (0, full-size), (0, 0)))
            for row in range(0, full, 14):
                for column in range(0, full, 14):
                    window = y[:, row:row+14, column:column+14].copy()
                    y[:, row:row+14, column:column+14] = sam_attention(w, p+"attn.", window)
            y = y[:, :size, :size]
        else:
            y = sam_attention(w, p+"attn.", y)
        x = x + y
        y = layer_norm(x, w[p+"norm2.weight"], w[p+"norm2.bias"]) @ w[p+"mlp.lin1.weight"].T + w[p+"mlp.lin1.bias"]
        y = y*(1+np.vectorize(math.erf)(y/math.sqrt(2)))/2
        x = x + y @ w[p+"mlp.lin2.weight"].T + w[p+"mlp.lin2.bias"]
    x = x.transpose(0, 3, 1, 2)
    for i, padding in ((0, 0), (2, 1)):
        x = conv2d(x, w[s+f"neck.{i}.weight"], 1, padding).transpose(0, 2, 3, 1)
        x = layer_norm(x, w[s+f"neck.{i+1}.weight"], w[s+f"neck.{i+1}.bias"]).transpose(0, 3, 1, 2)
    return conv2d(conv2d(x, w[s+"net_2.weight"], 2, 1), w[s+"net_3.weight"], 2, 1)


def rms_norm(x, weight):
    return weight * (x / np.sqrt((x**2).mean(-1, keepdims=True)+1e-6))


def infer_mask(n_query):
    """_create_custom_4d_mask, for as many cells as queries."""
    token_type_ids = np.concatenate([np.zeros(n_query, int), np.ones(n_query, int)])
    mask = np.full((2*n_query, 2*n_query), -np.inf)
    image_positions, text_positions = np.nonzero(token_type_ids == 0)[0], np.nonzero(token_type_ids == 1)[0]
    mask[image_positions[:, None], image_positions] = 0
    for i, text_pos in enumerate(text_positions):
        mask[text_pos, image_positions] = 0
        mask[text_pos, text_positions[:i+1]] = 0
    return mask


def qwen2_decoder_as_encoder(w, x):
    """`x` holds the cells of one view, [1, channels, rows, columns]."""
    x = x.reshape(1, x.shape[1], -1).transpose(0, 2, 1)
    n_query = x.shape[1]
    param_img = w["model.qwen2_model.query_768.weight" if n_query == 9 else "model.qwen2_model.query_1024.weight"]
    x = np.concatenate([x, param_img[None]], axis=1)
    length, mask = 2*n_query, infer_mask(n_query)
    # Qwen2RotaryEmbedding
    heads, groups, width = 4, 2, 8
    inv_freq = 1 / 1000000.**(np.arange(0, width, 2)/width)
    freqs = np.arange(length)[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)

    def rotated(t):
        x1, x2 = t[..., :width//2], t[..., width//2:]
        return t*np.cos(emb) + np.concatenate([-x2, x1], axis=-1)*np.sin(emb)

    for i in range(2):
        p = LAYERS+f"layers.{i}."
        hidden = rms_norm(x, w[p+"input_layernorm.weight"])
        q, k, v = (hidden @ w[p+f"self_attn.{name}_proj.weight"].T + w[p+f"self_attn.{name}_proj.bias"] for name in "qkv")
        q = rotated(q.reshape(1, length, heads, width).transpose(0, 2, 1, 3))
        k = rotated(k.reshape(1, length, groups, width).transpose(0, 2, 1, 3))
        v = v.reshape(1, length, groups, width).transpose(0, 2, 1, 3)
        # repeat_kv
        k, v = (np.broadcast_to(t[:, :, None], (1, groups, heads//groups, length, width)).reshape(1, heads, length, width) for t in (k, v))
        out = softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(width) + mask) @ v
        x = x + out.transpose(0, 2, 1, 3).reshape(1, length, -1) @ w[p+"self_attn.o_proj.weight"].T
        hidden = rms_norm(x, w[p+"post_attention_layernorm.weight"])
        gate = hidden @ w[p+"mlp.gate_proj.weight"].T
        gate = gate / (1+np.exp(-gate))
        x = x + (gate * (hidden @ w[p+"mlp.up_proj.weight"].T)) @ w[p+"mlp.down_proj.weight"].T
    return rms_norm(x, w[LAYERS+"norm.weight"])[:, n_query:, :]

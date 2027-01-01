"""Compare two picture layouts in the released CPU runtime."""
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from fast import check_pictures, operators, pack, picture_graph as graph, pictures, pixtral, read_hf
from fast.check_file import File
from fast.check_weights import compare_weights
from fast.container import Container
from tests.picture_model import checkpoint
from tests.test_lighton import lighton
from tests.test_original import Folder, run_model
from tests.test_pictures import png


def separate(folder, path, source, marks, bits=16):
    """The two signatures with flags behind the patches and a half precision projector."""
    c = pixtral.settings(folder, read_hf.read_settings(folder)[2], 12, bits)
    weights = pixtral.Weights(c, read_hf.read_tensors(folder))
    k, d = c.slots, c.hidden
    g = graph.Model().graph("serving_default")
    images = g.tensor([1, k, c.pixels], name="images")
    xy = g.tensor([1, k, 2], graph.INT32, "positions_xy")
    rows, mask, line, end = graph.tower(g, c, weights, images, xy)
    features = g.concat([rows, g.reshape(line, [1, k, 1]), g.reshape(end, [1, k, 1])], 2)
    graph.signed(g, {"images": images, "positions_xy": xy}, {"features": features, "mask": mask})
    encoder = graph.bound([g], c, weights, bits, graph.pixtral_matrix)

    g = graph.Model().graph("serving_default")
    x = g.tensor([1, k, 4*d + 2], name="args_0")
    cells = g.slice(x, [0, 0, 0], [1, k, 4*d])
    patches = graph.norm(g, g.reshape(cells, [1, 4*k, d]), weights[pixtral.PROJECTOR + "norm.weight"], c.projector_eps)
    merged = graph.linear(g, g.reshape(patches, [1, k, 4*d]), pixtral.MERGE, d)
    hidden = graph.linear(g, merged, pixtral.PROJECTOR + "linear_1.weight", c.text)
    result = graph.linear(g, operators.activated(g, hidden, "gelu"), pixtral.PROJECTOR + "linear_2.weight", c.text)
    for i, vector in enumerate(marks):
        flag = g.slice(x, [0, 0, 4*d+i], [1, k, 1])
        row = g.op(graph.OP.MUL, [flag, g.constant(vector, [1, 1, c.text])], [1, k, c.text])
        result = g.add(result, row)
    graph.signed(g, {"args_0": x}, {"output_0": result})
    adapter = graph.bound([g], c, weights, 16, graph.pixtral_matrix)

    box = Container(source)
    parts = [(s.kind, s.items, lambda s=s: [box.data(s)]) for s in box.sections if s.model_type not in (pictures.ENCODER, pictures.ADAPTER)]
    parts += [("TFLiteModel", dict(model_type=pictures.ENCODER, backend_constraint="gpu, cpu"), encoder.graph),
              ("TFLiteModel", dict(model_type=pictures.ADAPTER, backend_constraint="cpu"), adapter.graph)]
    pack.write_sections(path, parts, box.system)


def embeddings(path):
    data = path.read_bytes()
    start = 8 + int.from_bytes(data[:8], "little")
    return np.frombuffer(data, "<f4", offset=start)


def replies(path, message):
    import litert_lm as lm

    cpu = lm.Backend.CPU(thread_count=1)
    results = {}
    with TemporaryDirectory() as cache, patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
            str(path), backend=cpu, vision_backend=cpu, max_num_images=2, cache_dir=cache) as engine:
        for budget in (None, 4, 8):
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1), visual_token_budget=budget) as talk:
                talk.send_message(message, max_output_tokens=8)
                debug = talk.get_debug_artifacts()
                trace = debug.trace_log_path.read_text().splitlines()
                ids = [token for line in trace for token in json.loads(line)["token_ids"][0]]
                vectors = {p.name: embeddings(p) for p in debug.tensor_paths if "_pre_embeddings_" in p.name}
                results[budget] = talk.token_count, ids, vectors
    return results


class Pictures(Folder):
    def write(self, sizes, bits=16, prefix=""):
        path = self.folder / f"{prefix}{sizes}.litertlm"
        code, said = run_model(self.folder, path, "--pictures", "--picture-cells", sizes, "--picture-bits", bits,
                               "--bits", 8, "--threads", 1, "--context", 512)
        self.assertEqual(code, 0, said)
        return path

    def test_two_pictures(self):
        import litert_lm as lm

        images = [png(self.folder / "a.png", 112, 56), png(self.folder / "b.png", 28, 112)]
        message = dict(role="user", content=[*images, dict(type="text", text="Read")])
        for make in (checkpoint, lighton):
            with self.subTest(model=make.__name__):
                _, data = make(self.folder)
                marks = data["language_model.model.embed_tokens.weight"][1][[6, 4]]
                single, several = self.write("12", prefix=make.__name__), self.write("12,4,8", prefix=make.__name__)
                with lm.ModelInfo(str(several)) as info:
                    self.assertEqual(info.max_vision_token_budget, 12)
                    self.assertEqual(info.vision_signature_selection, [4, 8, 12])
                split = self.folder / f"{make.__name__}-separate.litertlm"
                separate(self.folder, split, single, marks)
                expected = replies(split, message)
                self.assertGreater(expected[None][0], expected[4][0])
                for path in (single, several):
                    found = replies(path, message)
                    for budget, (length, ids, vectors) in expected.items():
                        self.assertTrue(ids and vectors)
                        self.assertEqual(found[budget][:2], (length, ids))
                        self.assertEqual(found[budget][2].keys(), vectors.keys())
                        for name, raw in vectors.items():
                            np.testing.assert_allclose(raw, found[budget][2][name], atol=1e-6, rtol=1e-5, err_msg=name)
                    check = compare_weights(File(split), File(path), 1)
                    self.assertTrue(check.passed, check.sentence)

    def test_cost_of_rounding(self):
        from ai_edge_litert.interpreter import Interpreter

        projection = graph.Projection

        def mixed(c, name, shape, weights, bits, matrix):
            return projection(c, name, shape, weights, 16 if name.startswith(pixtral.PROJECTOR) else bits, matrix)

        for make in (checkpoint, lighton):
            _, data = make(self.folder)
            marks = data["language_model.model.embed_tokens.weight"][1][[6, 4]]
            c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 24, 8, (6, 12))
            weights = pixtral.Weights(c, read_hf.read_tensors(self.folder))

            def packed():
                return Interpreter(model_content=b"".join(graph.encoder(c, weights, marks).graph()), num_threads=1)

            with patch.object(graph, "Projection", mixed):
                half = packed()
            eight = packed()
            for name, size in c.graphs():
                for h, w in check_pictures.grids(size.cells):
                    rgb = check_pictures.pixels(size, h, w)
                    images, xy = check_pictures.inputs(size, rgb, h, w)
                    raster = check_pictures.reference(size, weights, rgb, False)
                    want = np.empty((h, w+1, c.text))
                    want[:, :w] = check_pictures.projector(size, weights, raster, False).reshape(h, w, c.text)
                    want[:-1, -1], want[-1, -1] = marks
                    errors = []
                    for engine in (half, eight):
                        got = engine.get_signature_runner(name)(images=images, positions_xy=xy)
                        used = got["features"].reshape(-1, c.text)[got["mask"][0]]
                        errors.append(check_pictures.error(used.reshape(want.shape), want))
                    self.assertLess(errors[1], 2*errors[0], (make.__name__, name, w, h, errors))

    def test_rounded_projector(self):
        _, data = checkpoint(self.folder)
        marks = data["language_model.model.embed_tokens.weight"][1][[6, 4]]
        joined = self.write("4,8,12", 8)
        for what, pair in (("right", marks), ("wrong", marks[::-1])):
            split = self.folder / f"{what}.litertlm"
            separate(self.folder, split, joined, pair, 8)
            check = compare_weights(File(split), File(joined), 1)
            self.assertEqual(check.passed, what == "right", check.sentence)

"""Small MiniCPM checkpoints with the published prompt templates."""
import json
import tempfile
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_minicpm, contract, minicpm_eye as eye, minicpm_graph as graph, minicpm_slices, picture_graph, pictures, read_hf
from fast.errors import Refused, Unusable
from fast.graph import OP
from tests.picture_model import save
from tests.test_original import Folder, run_model
from tests.test_pictures import png
from tests.test_qwen_pictures import small

def released():
    """Folders with the authors' settings and templates and the names and shapes of their tensors."""
    place = tempfile.TemporaryDirectory()
    for repo, files in json.loads(Path(__file__).with_name("minicpm_pictures.json").read_text()).items():
        folder = Path(place.name) / repo
        folder.mkdir()
        packed = files.pop("tensors")
        for name, text in files.items():
            (folder / name).write_text(text)
        tensors = {}
        for name, (kind, shape, layers) in packed.items():
            for i in range(layers) if isinstance(layers, int) else layers or [0]:
                tensors[name.replace("#", str(i))] = [kind, shape, "model.safetensors"]
        (folder / "tensors.json").write_text(json.dumps(tensors))
    return place


PLACE = released()
GIVEN = Path(PLACE.name)
V = "minicpmv4_7"
OCR = "minicpm_ocr"
SOURCES = {V: GIVEN / "openbmb__MiniCPM-V-4.7-1B", OCR: GIVEN / "openbmb__MiniCPM-OCR-1.0"}


def random_eye(c):
    rng = np.random.default_rng(358)
    return {key: rng.normal(1. if len(shape) == 1 and key.endswith("weight") else 0.,
                            .1 if len(shape) == 1 else .7/np.sqrt(np.prod(shape[1:])), shape).astype("f4")
            for key, shape in c.shapes()}


def settings(folder, cells=(6,), mode=None, grid=(), bits=8):
    a = Namespace(automatic_cells=not cells, picture_cells=cells, picture_mode=mode, picture_grid=grid,
                  picture_forms=frozenset(), picture_bits=bits)
    return eye.settings(folder, read_hf.read_settings(folder)[2], a, json.loads((folder/"config.json").read_text()))


def checkpoint(folder, kind=V):
    config, data = small(folder)
    source = SOURCES[kind]
    outer = json.loads((source/"config.json").read_text())
    text = config["text_config"]
    text["rope_parameters"] = text["rope_parameters"].copy()
    text["rope_parameters"]["mrope_section"] = [2, 1, 1]
    if kind == OCR:
        del text["rope_parameters"]["mrope_section"], text["rope_parameters"]["mrope_interleaved"]
    outer.update(text_config=text, tie_word_embeddings=True, image_token_id=5, video_token_id=7, insert_layer_id=1)
    outer["vision_config"].update(hidden_size=32, intermediate_size=48, image_size=56, num_attention_heads=2,
                                   num_hidden_layers=3, patch_size=4)
    path = folder / "tokenizer.json"
    tokens = json.loads(path.read_text())
    vocab = tokens["model"]["vocab"]
    for i, word in zip((6, 4, 8, 9, 7), (*eye.MARKS[:4], "<|video_pad|>")):
        token = tokens["added_tokens"][i]
        del vocab[token["content"]]
        token["content"], vocab[word] = word, i
    if kind == V:
        outer.update(image_start_id=6, image_end_id=4, slice_start_id=8, slice_end_id=9, newline_id=vocab["Ċ"])
    path.write_text(json.dumps(tokens))
    (folder/"config.json").write_text(json.dumps(outer))
    (folder/"processor_config.json").write_text((source/"processor_config.json").read_text())
    (folder/"preprocessor_config.json").write_text(json.dumps(dict(patch_size=4)))
    (folder/"chat_template.jinja").write_text((source/"chat_template.jinja").read_text())
    data = {k:v for k, v in data.items() if not k.startswith("model.visual.")}
    weights = random_eye(settings(folder, mode="16x"))
    data.update({"model."+key: ("F32", x) for key, x in weights.items()})
    save(folder, data)
    return weights, data["model.language_model.embed_tokens.weight"][1][[vocab[w] for w in eye.MARKS]]


class Graphs(Folder):
    def test_choice_in_the_picture_section(self):
        from fast import pack
        from fast.check_conditions import compare_conditions
        from fast.check_file import File
        from fast.graph import BOOL, Model
        from tests.test_contract import written

        model = Model()
        g = model.graph("serving_default")
        x = g.tensor([1, 2, 4])
        mask = g.tensor([1, 2, 1], BOOL)
        marker = g.constant(range(4), [1, 1, 4])
        y = g.op(OP.SELECT_V2, [mask, marker, x], g.shapes[x])
        model.signature(g, {"x": x, "mask": mask}, {"y": y})
        whole = model.serialize()
        model.schema.signatureDefs = []
        bare = model.serialize()
        for i, (backend, kind, data) in enumerate((("cpu", pictures.ENCODER, whole), ("gpu, cpu", pictures.ENCODER, whole),
                                                   ("GPU", pictures.ENCODER.upper(), whole), ("gpu", pictures.ENCODER, bare), (("UInt8", 3), pictures.ENCODER, whole))):
            path = self.folder / f"{i}.litertlm"
            notes = dict(model_type=kind, backend_constraint=backend)
            pack.write_sections(path, [
                ("TFLiteModel", dict(model_type="tf_lite_prefill_decode"), lambda: [written("max", (), 4)]),
                ("TFLiteModel", notes, lambda: [data]),
            ])
            if isinstance(backend, tuple):
                self.assertRaisesRegex(Unusable, "has to be text", compare_conditions, None, File(path))
                continue
            line = compare_conditions(None, File(path))
            if backend == "cpu":
                self.assertIsNone(line)
            else:
                self.assertFalse(line.passed)
                self.assertIn("SELECT_V2", line.sentence)

    def checked(self, c, weights, marks):
        packed = graph.encoder(c, weights, marks)
        for sub in packed.model.subgraphs:
            self.assertTrue(all(len(t.shape) <= 4 for t in sub.tensors))
            for op in sub.operators:
                if packed.model.operatorCodes[op.opcodeIndex].builtinCode == OP.SELECT_V2:
                    for i in op.inputs[1:]:
                        np.testing.assert_array_equal(sub.tensors[i].shape, sub.tensors[op.outputs[0]].shape)
        path, adapter = self.folder/"eye", self.folder/"adapter"
        path.write_bytes(b"".join(packed.graph()))
        adapter.write_bytes(graph.adapter(c))
        return check_minicpm.verify(c, weights, marks, [path, adapter], 1)

    def test_graphs(self):
        for kind in SOURCES:
            weights, marks = checkpoint(self.folder, kind)
            for mode in ("16x", "4x"):
                for grid in ((), (2, 2), (2, 3)):
                    with self.subTest(kind=kind, mode=mode, grid=grid):
                        c = settings(self.folder, (4, 6) if not grid else (4,), mode, grid, 8 if not grid else 16)
                        rows = self.checked(c, weights, marks)
                        self.assertLess(max(r["unexplained"] for r in rows), 1e-5)
                        self.assertLess(max(r["encoder"] for r in rows), .04 if c.bits == 8 else .003)


    def test_slice_groups(self):
        weights, marks = checkpoint(self.folder, OCR)
        c = settings(self.folder, (4,), grid=(3, 2))
        with patch.object(picture_graph.textures, "LIMIT", 20):
            rows = self.checked(c, weights, marks)
        self.assertLess(max(r["unexplained"] for r in rows), 1e-5)
        from fast.container import Source
        from fast.old_graph import Model
        ops = Model(Source(self.folder/"eye")).signature("serving_default").graph.operators
        lookups = [op for op in ops if op.kind == "GATHER" and op.inputs[0].shape[-1] in (3, 3*2*c.patch)]
        self.assertEqual([len(op.inputs[1].shape) for op in lookups], [1, 1])
        self.assertFalse(any(o.kind == "EMBEDDING_LOOKUP" for o in ops))
        self.assertTrue(all(o.outputs[0].shape[1] <= 5 for o in ops if o.kind == "SOFTMAX"))

    def test_raster(self):
        """Every grid that the runtime can send, wider and higher than the raster, against the nearest pixel."""
        from ai_edge_litert.interpreter import Interpreter

        from fast.graph import INT32, Model
        checkpoint(self.folder, OCR)
        c = settings(self.folder, (4,), grid=(3, 2))
        side, (height, width) = 2*c.patch, (6, 4)
        model = Model()
        g = model.graph("serving_default")
        x, size = g.tensor([1, c.cells, 3*side*side], name="images"), g.tensor([1, 2], INT32, "size")
        axes = None, None, g.slice(size, [0, 1], [1, 1]), g.slice(size, [0, 0], [1, 1])
        y = minicpm_slices.raster(g, c, x, axes, height*side, width*side)
        picture_graph.signed(g, {"images": x, "size": size}, {"raster": y})
        run = Interpreter(model_content=bytes(model.serialize()), num_threads=1).get_signature_runner("serving_default")
        seen = 0
        for h, w in ((h, w) for h in range(1, c.cells + 1) for w in range(1, c.cells // h + 1)):
            image = np.random.default_rng([h, w]).random((h*side, w*side, 3), "f4")
            cells = np.full((1, c.cells, 3*side*side), 7, "f4")
            cells[0, :h*w] = image.reshape(h, side, w, 3*side).swapaxes(1, 2).reshape(h*w, -1)
            got = run(images=cells, size=np.array([[h, w]], "i4"))["raster"]
            rows = (2*np.arange(height*side) + 1)*h // (2*height)
            columns = (2*np.arange(width*side) + 1)*w // (2*width)
            if w <= 4*width:
                np.testing.assert_array_equal(got[0], image[rows[:, None], columns], f"{h} by {w}")
                seen += 1
            else:
                self.assertLess(got.max(), 1, f"{h} by {w}")  # nothing that the runtime left unused
        self.assertGreater(seen, 60)

    def test_parts_and_sizes(self):
        weights, marks = checkpoint(self.folder)
        c = settings(self.folder, (1, 6))
        forms = frozenset(("picture_mask.in_scores", "picture_norm.mean_first"))
        with patch.object(picture_graph, "LARGEST_MAP", 5000):
            self.checked(replace(c, forms=forms), weights, marks)
        self.checked(settings(self.folder, (4,), grid=(3, 3)), weights, marks)

    def test_faults(self):
        weights, marks = checkpoint(self.folder)
        c = settings(self.folder, (4,), grid=(2, 2))
        tiles, build = minicpm_slices.tiles, graph.encoder

        def changed(**kw):
            return lambda c, w, m: build(replace(c, **kw), w, m)

        def order(g, pixels, rows, cols, side):
            x = tiles(g, pixels, rows, cols, side)
            if rows > 1:
                return g.gather(x, g.integers(np.arange(c.cells).reshape(4, -1)[::-1].ravel()), 1)
            return x

        def missing(g, pixels, rows, cols, side):
            x = tiles(g, pixels, rows, cols, side)
            return g.multiply(x, g.number(0, [1, 1, 1])) if rows == 1 else x

        sliced = minicpm_slices.sliced

        def omitted(g, c, *args):
            features, length = sliced(g, c, *args)
            # Drop the entire first view, including its two boundary tokens.
            size = np.prod(c.views[0])+2
            start = g.slice(features, [0, int(size), 0], [1, c.tokens-int(size), c.width])
            pad = g.constant(np.zeros((size, c.width)), [1, int(size), c.width])
            return g.concat([start, pad], 1), g.subtract(length, picture_graph.integer(g, size))

        def transposed(g, images, count, side):
            p = side//2
            x = g.reshape(images, [count, 2, p, 6*p])
            x = g.reshape(g.transpose(x, [0, 2, 1, 3]), [count, p, 4, 3*p])
            x = g.transpose(x, [0, 2, 1, 3])
            return g.gather(g.reshape(x, [1, 4*count, 3*p*p]),
                            g.integers((4*np.arange(count)[:, None]+[0, 2, 1, 3]).ravel()), 1)

        for fault, module, key, wrong, why in [
            ("late merger", graph, "encoder", changed(insert=2), "encoder"),
            ("window transpose", graph, "quadrants", transposed, "encoder"),
            ("no canvas", minicpm_slices, "layout", lambda c: np.zeros((c.tokens, 4)), "canvas"),
            ("slice order", minicpm_slices, "tiles", order, "encoder"),
            ("omitted overview", minicpm_slices, "sliced", omitted, "mask"),
            ("empty overview", minicpm_slices, "tiles", missing, "encoder"),
            ("wrong token", graph, "encoder", lambda c,w,m: build(c,w,m[[0, 1, 3, 2, 4]]), "special words"),
        ]:
            with self.subTest(fault), patch.object(module, key, wrong), self.assertRaisesRegex(Refused, why):
                self.checked(c, weights, marks)

    def test_real_headers(self):
        from fast import pixtral
        from fast.graph import Model
        for kind, folder in SOURCES.items():
            headers = json.loads((folder/"tensors.json").read_text())
            tensors = {k:(folder/file, dtype, shape, 0) for k,(dtype, shape, file) in headers.items()}
            with patch.object(read_hf, "read_tensors", return_value=tensors):
                self.assertEqual(read_hf.read_model(folder).config.hidden, 1024)
            for mode in (None, "4x" if kind == V else "16x"):
                c = settings(folder, (), mode)
                pixtral.Weights(c, tensors)
                self.assertEqual(4*c.patch*c.patch*c.cells, 448**2)
                self.assertEqual(c.canvas, kind == V)
                weights = {k:np.zeros(shape,"f4") for k, shape in c.shapes() if len(shape) == 1 or k == eye.TABLE}
                model = Model()
                g = graph.one_size(model.graph("serving_default"), c, weights, np.zeros((5, c.text), "f4"))
                self.assertTrue(all(len(s) <= 4 for s in g.shapes))
                largest = graph.statistics(model.schema)[0]["largest_bytes"]
                self.assertIs(type(largest), int)
                self.assertLessEqual(largest, 256 << 20)
            for grid in ((1, 2), (3, 2), (2, 4), (3, 3), (1, 9), (9, 1)):
                # WebGPU leaves out an operator whose result is wider, and then every page is read wrong
                c = settings(folder, (), grid=grid)
                weights = {k: np.zeros(shape, "f4") for k, shape in c.shapes() if len(shape) == 1 or k == eye.TABLE}
                model = Model()
                graph.one_size(model.graph("serving_default"), c, weights, np.zeros((5, c.text), "f4"))
                shapes = [tuple(s.tensors[i].shape) for s in model.schema.subgraphs for o in s.operators for i in o.outputs]
                self.assertIn((1, *(448*n for n in grid), 3), shapes)
                self.assertLessEqual(max(map(contract.batch_width, shapes)), contract.WIDEST // 2, grid)
                self.assertLessEqual(graph.statistics(model.schema)[0]["largest_bytes"], 256 << 20)


def plain(path, c, weights, marks, tokens, rgb):
    from fast import reading, reference
    from types import SimpleNamespace
    original, matrix, embed = reading.of_the_file(path)
    config = original.config

    def weight(name):
        if name in original.vectors:
            return np.frombuffer(original.vectors[name].codes(0, 1), "f4").astype("f8")
        return SimpleNamespace(times=lambda x: x @ matrix(name).astype("f8").T)

    views = []
    for crop in check_minicpm.crops(c, rgb):
        vectors = check_minicpm.reference(c, weights, crop, True)
        views.append(vectors.reshape(len(crop)//(2*c.patch), -1, c.text))
    picture, pos, _ = check_minicpm.expected(c, views, marks)
    left, right = tokens
    h = np.vstack((embed(left), picture, embed(right)))
    steps = np.arange(len(h))
    xyz = np.repeat(steps[:, None], 3, 1)
    xyz[len(left):len(left)+len(pos)] = pos+len(left)
    xyz[-len(right):] -= len(pos)-1-pos.max()
    given = None
    if c.canvas:
        angle = xyz[:, :, None] * (config.theta**(-np.arange(0, config.turned, 2)/config.turned))
        waves = angle[:, 0].copy()
        for i in (1, 2):
            waves[:, i::3] = angle[:, i, i::3]
        given = np.cos(waves), np.sin(waves)
    *_, logits = reference.decoder(config, weight, h, steps, steps, np.tri(len(h), dtype=bool), None, None,
                                   given=given, history=reference.before_a_text(config), last_only=True)
    return logits.ravel(), h


class Runtime(Folder):
    def test_cpu(self):
        import litert_lm as lm
        from fast.check_file import File, tables

        for kind in SOURCES:
            weights, marks = checkpoint(self.folder, kind)
            for grid in ((), (2, 2)):
                options = ("--picture-grid", "2x2") if grid else ()
                path = self.folder / (kind+str(len(options))+".litertlm")
                status, log = run_model(self.folder, path, "--pictures", "--bits", 4, "--threads", 1,
                                        "--context", 512, "--prompt-lengths", "16" if grid else "128,8", "--picture-cells", 4, *options)
                self.assertEqual(status, 0, log)
                c = settings(self.folder, (4,), grid=grid)
                # The weight check must only see the decoder's token table.
                self.assertEqual({m.rows for m in tables(File(path))}, {read_hf.read_settings(self.folder)[2].vocab})
                cpu = lm.Backend.CPU(thread_count=1)
                for length in ((16,) if grid else (128, 8)):
                    self.answer(lm, path, cpu, length, c, weights, marks)
                if not grid:
                    self.draft(path, kind)

    def answer(self, lm, path, cpu, length, c, weights, marks):
        cache = self.folder / (path.stem + "-" + str(length))
        cache.mkdir()
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
                str(path), backend=cpu, vision_backend=cpu, max_num_images=2, cache_dir=str(cache),
                selected_signatures=["decode", f"prefill_{length}"]) as engine:
            sampler = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
            with engine.create_conversation(sampler_config=sampler) as talk:
                n = (4 if c.grid else 2)*2*c.patch
                image = png(self.folder/"sample.png", n, n)
                message = dict(role="user", content=[image, dict(type="text", text="Hello")])
                prompt = talk.render_message_to_string(message)
                tokens = list(map(engine.tokenize, prompt.split("<|image_pad|>")))
                rgb = np.broadcast_to(np.array([128, 255, 32], "u1"), (n, n, 3))
                logits, h = plain(path, c, weights, marks, tokens, rgb)
                talk.send_message(message, max_output_tokens=1)
                trace = talk.get_debug_artifacts().trace_log_path
                ids = [t for line in trace.read_text().splitlines() for t in json.loads(line)["token_ids"][0]]
                self.assertEqual(ids, [int(logits.argmax())])
                self.assertEqual(talk.token_count, len(h)+1)
                def captured(name):
                    file = trace.parent/(name+".safetensors")
                    dtype, shape, offset = next(iter(read_hf.read_header(file).values()))
                    return np.fromfile(file, "f4" if dtype=="F32" else "i4", offset=offset).reshape(shape)

                batch = np.zeros_like(h)
                for i in range(0, len(h), length):
                    end = min(i+length, len(h))
                    rows = captured(f"prefill_{length}_pre_embeddings_step_{end}")
                    pos = captured(f"prefill_{length}_pre_input_pos_step_{end}").ravel()
                    for j, (index, row) in enumerate(zip(pos, rows[0])):
                        if 0 < index < len(h) or i == j == 0:
                            batch[index] = row[:c.text]
                # The last prompt token goes to decode. Its prefill slot is padding.
                error = np.linalg.norm(batch[:-1]-h[:-1])/np.linalg.norm(h[:-1])
                scores = captured(f"decode_post_logits_step_{len(h)}").ravel()
                gap = np.linalg.norm(scores-logits)/np.linalg.norm(logits)
                self.assertTrue(np.isfinite(scores).all())
                self.assertLess(error, .02)  # a CPU rounds the vectors before each product of the encoder to 8 bits
                self.assertLess(gap, .06)

    def draft(self, path, kind):
        from fast.read_lm import read
        from tests.draft_fixture import draft
        from tests.test_drafter import DSPARK, write_drafter
        from tests.test_picture_drafts import lent
        config = read(path).config
        source = write_drafter(self.folder/(kind+"-dspark"), DSPARK | dict(vocab_size=config.vocab), config)
        output = self.folder/(kind+"-draft.litertlm")
        result = draft(self.folder, path, source, output, "--no-test", "--drafts", 3)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(lent(path), lent(output))
        from fast.container import Container
        def sections(file):
            box = Container(file)
            return {s.model_type: bytes(box.data(s)) for s in box.sections if s.model_type in (pictures.ENCODER, pictures.ADAPTER)}
        self.assertEqual(sections(path), sections(output))


class Decoder(Folder):
    def test_positions_across_calls(self):
        from fast import prove_states
        from fast.container import Source
        from fast.drafted import write_drafted
        from fast.look_ahead import layer
        from fast.old_graph import Model
        from fast.prove_drafts import stand_ins
        from tests.test_late import weights
        from tests.test_picture_drafts import Greedy, QWEN

        for kind in SOURCES:
            tower, marks = checkpoint(self.folder, kind)
            c = settings(self.folder, (4,))
            decoder = QWEN if c.canvas else replace(QWEN, places=())
            d = layer(decoder, True)
            model = Model(Source(write_drafted(decoder, "max", (16, 4), d, 3)))
            rgb = check_minicpm.pixels(c, 2, 2)
            view = check_minicpm.reference(c, tower, rgb).reshape(2, 2, -1)
            vectors, positions, _ = check_minicpm.expected(c, [view], marks)
            for prompt in ("prefill_16", "prefill_4"):
                numbers = stand_ins(weights(decoder, True), d).quiet(decoder)
                for i in decoder.conv_layers:
                    numbers.made[f"{i}.rate"] = -np.exp(numbers(f"{i}.a_log"))
                run = Greedy(model, prompt, decoder, d, 3, numbers)
                pic = run.pictures = prove_states.Pictures(run, ())
                pic.cells.update(enumerate(vectors, 2))
                if c.canvas:
                    pic.rows[2:8, 0] = np.arange(6)
                    pic.rows[2:8, 1:3] = positions[:, 1:]
                    pic.rows[7, 3] = 3
                    pic.positions[2:8] = 2
                    pic.positions[8:] -= 3
                run.all_of_them()
                self.assertTrue(run.compared)
                self.assertLess(run.worst, 1.e-6)

"""Small Granite Docling checkpoints with the two published connector layouts."""
import json
import math
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_docling, docling_eye as eye, docling_graph as graph, metadata, model, pixtral, read_hf
from fast.errors import Refused, Unusable
from tests.picture_model import checkpoint as byte_model, save
from tests.test_original import Folder
from tests.test_picture_text import GRANITE, small

# Published configs, common chat template and BF16 picture headers. Repeated
# encoder layers of the same shape share one entry with # as the layer index.
RELEASED = json.loads(Path(__file__).with_suffix(".json").read_text())


def read(folder, name):
    return json.loads((folder / (name+".json")).read_text())


def settings(folder, grid=None):
    a = Namespace(automatic_cells=True, picture_grid=grid, picture_bits=8, picture_forms=frozenset())
    return eye.settings(folder, read_hf.read_settings(folder)[2], a, read(folder, "config"))


def checkpoint(folder, factor=2, *, fine=None):
    from copy import deepcopy

    source = deepcopy(RELEASED["2b" if factor == 2 else "500m"])
    outer = source["config"]
    v = outer["vision_config"]
    v.update(hidden_size=32, intermediate_size=48, image_size=32, patch_size=4, num_attention_heads=2,
             num_hidden_layers=5, deepstack_visual_indexes=[0, 2, 4], out_hidden_size=64)
    if fine is not None:
        v["use_fine_route"] = fine
        outer["density_router_hidden_size"] = 128 if fine else None
    processor = source["processor_config"]
    processor["image_processor"]["size"] = dict(height=32, width=32)
    processor["image_seq_len"] = (8//factor)**2
    names = dict(image_end_token="<global-img>", image_token="<image>", image_break_token="<fake_token_around_image>")
    byte_model(folder, processor=names, template=RELEASED["template"], static=False)
    tokens = read(folder, "tokenizer")
    vocab = tokens["model"]["vocab"]
    for word in ["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>", "<doclang>",
                 *(f"<row_{i+1}_col_{j+1}>" for i, j in np.ndindex(4, 4))]:
        tokens["added_tokens"].append(tokens["added_tokens"][0] | dict(id=len(vocab), content=word))
        vocab[word] = len(vocab)
    if factor == 2:
        vocab["ĊĊ"] = len(vocab)
        tokens["model"]["merges"] = ["Ċ Ċ"]
    (folder/"tokenizer.json").write_text(json.dumps(tokens))
    (folder/"tokenizer_config.json").write_text(json.dumps(dict(bos_token="<s>", eos_token="<|end_of_text|>", pad_token="<pad>")))
    config, text = small(GRANITE)
    inner = config["text_config"]
    inner.update(vocab_size=len(vocab), pad_token_id=3, eos_token_id=vocab["<|end_of_text|>"], max_position_embeddings=2048)
    outer.update(text_config=inner, image_token_id=5, pad_token_id=3)
    (folder/"config.json").write_text(json.dumps(outer))
    (folder/"processor_config.json").write_text(json.dumps(processor))
    rng = np.random.default_rng(358)
    for name in ("model.text_model.embed_tokens.weight", "lm_head.weight"):
        text[name] = rng.normal(0, .055, (len(vocab), 64)).astype("f4")
    data = {k: ("F32", x) for k, x in text.items() if not k.startswith("model.vision_model.")}
    c = settings(folder)
    weights = {k: rng.normal(1. if len(shape) == 1 and k.endswith("weight") else 0.,
                             .1 if len(shape) == 1 else .7/np.sqrt(np.prod(shape[1:])), shape).astype("f4")
               for k, shape in c.shapes()}
    data.update({"model."+k: ("F32", x) for k, x in weights.items()})
    if v["use_fine_route"]:
        data["model.density_router.fc1.weight"] = "F32", np.zeros((128, 32), "f4")
        data["model.vision_model.connector.fine.projection.weight"] = "F32", np.zeros((64, 32*(factor//2)**2), "f4")
    save(folder, data)
    return c, weights


def marked_page(folder, c):
    table = read_hf.read_model(folder).weights["embed"]
    tokenizer = metadata.Tokenizer(folder, table.shape[0])
    c, expected = check_docling.with_tokens(c, tokenizer)
    marks = {i: table.rows(i, 1)[0] for i in set(c.page) if i != c.image_id}
    return c, marks, expected


def plain(rgb, weights, factor):
    """The small checkpoint in full precision, with explicit patch and channel order."""
    w = {name.removeprefix("vision_model."): a.astype("f8") for name, a in weights.items()}

    def linear(x, layer):
        return x @ w[layer+".weight"].T + w.get(layer+".bias", 0)

    def norm(x, layer, eps=1e-5):
        y = x - x.mean(-1, keepdims=True)
        return y / np.sqrt(x.var(-1, keepdims=True)+eps) * w[layer+".weight"] + w[layer+".bias"]

    def gelu(x):
        return .5*x*(1+np.vectorize(math.erf)(x/np.sqrt(2)))

    def shuffle(x):
        patches = x.reshape(8, 8, 32)
        return np.array([patches[r:r+factor, s:s+factor].ravel()
                         for r in range(0, 8, factor) for s in range(0, 8, factor)])

    pixels = (rgb/255. - [.48145466, .4578275, .40821073]) / [.26862954, .26130258, .27577711]
    x = np.einsum("risjc,dcij->rsd", pixels.reshape(8, 4, 8, 4, 3), w["embeddings.patch_embedding.weight"])
    x = x.reshape(64, 32) + w["embeddings.patch_embedding.bias"] + w["embeddings.position_embedding.weight"]
    taps = []
    for i in range(5):
        name = f"encoder.layers.{i}."
        y = norm(x, name+"layer_norm1", 1e-6)
        q, k, v = (linear(y, name+"self_attn."+a+"_proj").reshape(64, 2, 16).swapaxes(0, 1) for a in "qkv")
        scores = q @ k.transpose(0, 2, 1) / 4
        p = np.exp(scores - scores.max(-1, keepdims=True))
        out = (p/p.sum(-1, keepdims=True)) @ v
        x = x + linear(out.swapaxes(0, 1).reshape(64, 32), name+"self_attn.out_proj")
        y = linear(norm(x, name+"layer_norm2", 1e-6), name+"mlp.fc1")
        y = .5*y*(1+np.tanh(np.sqrt(2/np.pi)*(y+.044715*y**3)))
        x = x + linear(y, name+"mlp.fc2")
        if i in (0, 2, 4):
            taps.append(x)
    x = norm(norm(x, "post_layernorm", 1e-6), "connector.ln_in")
    x = linear(shuffle(x), "connector.coarse.projection")
    for i, row in enumerate(x):
        r, s = divmod(i, 8//factor)
        for j in range(16):
            rate = 10000**(-j/16)
            row[j::16] += [math.sin(s*rate), math.cos(s*rate), math.sin(r*rate), math.cos(r*rate)]
    x = linear(gelu(norm(x, "connector.ln_mid")), "connector.mlp_fc2")
    result = [norm(x, "connector.ln_out")*12]
    for i, tap in enumerate(taps):
        name = f"connector.coarse.deepstack_mergers.{i}."
        y = norm(shuffle(tap), name+"layer_norm")
        result.append(linear(gelu(linear(y, name+"linear_1")), name+"linear_2"))
    return result


def command(folder, factor, *options):
    parser = ArgumentParser()
    model.add_model_command(parser.add_subparsers())
    path = folder / f"result{factor}.litertlm"
    args = parser.parse_args(["model", str(folder), str(path), "--pictures", *options, "--bits", "8",
                              "--threads", "1", "--path", "cpu", "--no-gpu", "--context", "1024", "--prompt-lengths", "64,8"])
    return args.run(args)


def pattern(path, swap=False):
    """Six RGB tiles at half the canvas height. Swap only the first two."""
    import struct
    import zlib

    def block(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 255, 255], [255, 0, 255]], "u1")
    if swap:
        colors[[0, 1]] = colors[[1, 0]]
    rgb = colors.reshape(3, 2, 3).repeat(16, 0).repeat(32, 1)
    rows = b"".join(b"\0" + row.tobytes() for row in rgb)
    size = struct.pack(">IIBBBBB", 64, 48, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + block(b"IHDR", size) + block(b"IDAT", zlib.compress(rows)) + block(b"IEND", b""))

    # At 2x height the two pixels beside a step mix 13/64 of the opposite
    # colour in linear light (Catmull-Rom at 1/4), then return to sRGB.
    canvas = rgb.repeat(2, 0)
    for y in (32, 64):
        for i, j in ((y-1, y+1), (y, y-2)):
            light = (51*canvas[i].astype(float) + 13.*canvas[j]) / (64*255)
            canvas[i] = np.rint(255*np.maximum(0, 1.055*light**(1/2.4)-.055))
    return dict(type="image", path=str(path)), canvas


def run_page(engine, picture, c):
    """Collect all prefill rows and the first decoder scores from one conversation."""
    import litert_lm as lm
    from tests.test_pixtral_runtime import embeddings

    message = dict(role="user", content=[picture, dict(type="text", text="<doclang>")])
    with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
        prompt = talk.render_message_to_string(message)
        left, right = map(engine.tokenize, prompt.split("<|image_pad|>"))
        talk.send_message(message, max_output_tokens=1)
        length = len(left)+c.slots+len(right)
        batch = np.zeros((length, c.width))
        files = talk.get_debug_artifacts().tensor_paths
        for file in files:
            if "_pre_embeddings_" in file.name:
                pos = file.with_name(file.name.replace("_embeddings_", "_input_pos_"))
                for i, row in zip(embeddings(pos).view("i4"), embeddings(file).reshape(-1, c.width)):
                    if 0 < i < length:
                        batch[i] = row
        scores, = [embeddings(p) for p in files if "_post_logits_" in p.name]
        return prompt, talk.token_count, length, batch[len(left):len(left)+c.slots], scores


def runtime(path, folder):
    import litert_lm as lm
    cpu = lm.Backend.CPU(thread_count=1)
    return lm.Engine(str(path), backend=cpu, vision_backend=cpu, max_num_images=1, cache_dir=str(folder),
                     selected_signatures=["decode", "prefill_64"])


def without_tap(path, c, weights, marks, index):
    """Keep the original decoder and zero one merger's output in a fresh encoder."""
    from fast import pack, pictures
    from fast.container import Container

    prefix = eye.COARSE + f"deepstack_mergers.{index}.linear_2."
    muted = {k: np.zeros_like(v) if k.startswith(prefix) else v for k, v in weights.items()}
    encoder = graph.encoder(c, muted, marks)
    box = Container(path)
    parts = [(s.kind, s.items, encoder.graph if s.model_type == pictures.ENCODER else lambda s=s: [box.data(s)])
             for s in box.sections]
    target = path.with_name(f"muted{index}.litertlm")
    pack.write_sections(target, parts, box.system)
    return target


class Docling(Folder):
    def test_command(self):
        for factor in (2, 4):
            with self.subTest(factor=factor):
                c, weights = checkpoint(self.folder, factor)
                c, marks, _ = marked_page(self.folder, c)
                with redirect_stdout(StringIO()) as log:
                    status = command(self.folder, factor)
                self.assertEqual(status, 0, log.getvalue())
                self.assertIn('--prompt "<doclang>"', log.getvalue())
                self.assertEqual("fine route" in log.getvalue(), factor == 4)
                self.assertIn(f"3x2 fixed grid, {7*c.cells} cells per page, other page shapes stretch", log.getvalue())
                self.assertIn("7 views of one page", log.getvalue())
                self.assertIn(f"{1024-c.slots:,} of 1,024 tokens left", log.getvalue())
                self.answer(self.folder/f"result{factor}.litertlm", c, weights, marks)

    def answer(self, path, c, weights, marks):
        """Check the prompt rows actually handed to the CPU decoder across calls."""
        import litert_lm as lm
        from fast.read_lm import read
        from tests.test_pictures import png

        decoder = read(path).config
        self.assertEqual(decoder.vectors_between, (0, 1, 2))
        self.assertEqual(decoder.places, (8, 0, 0))
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), runtime(path, self.folder) as engine:
            picture = png(self.folder/"sample.png", c.image[1], c.image[0])
            prompt, count, length, batch, _ = run_page(engine, picture, c)
            self.assertIn("<|image_pad|><doclang>", prompt)
            self.assertEqual(count, length+1)
            pictures = "<image>"*c.cells
            page = "".join("".join(f"<fake_token_around_image><row_{r}_col_{s}>{pictures}" for s in (1, 2))+"\n"
                           for r in (1, 2, 3))
            ids = engine.tokenize(page+f"\n<fake_token_around_image><global-img>{pictures}<fake_token_around_image>")
            self.assertEqual(tuple(ids), c.page)
            rgb = np.broadcast_to(np.array([128, 255, 32], "u1"), (*c.image, 3))
            self.check_rows(c, weights, rgb, batch)
            picture, canvas = pattern(self.folder/"pattern.png")
            _, _, _, rows, scores = run_page(engine, picture, c)
            self.check_rows(c, weights, canvas, rows)
            other, swapped = pattern(self.folder/"swapped.png", True)
            _, _, _, changed, after = run_page(engine, other, c)
            self.check_rows(c, weights, swapped, changed)
            self.assertGreater(np.max(np.abs(scores-after)), 1e-6)
        if c.factor == 2:
            for index in range(3):
                muted = without_tap(path, c, weights, marks, index)
                with patch.object(lm.ExperimentalFlags, "enable_debugger", True), runtime(muted, self.folder) as engine:
                    _, _, _, quiet, after = run_page(engine, picture, c)
                tap = slice((index+1)*c.text, (index+2)*c.text)
                self.assertTrue(rows[:, tap].any())
                self.assertFalse(quiet[:, tap].any())
                expected = rows.copy()
                expected[:, tap] = 0
                np.testing.assert_allclose(quiet, expected, atol=1e-4)
                self.assertGreater(np.max(np.abs(scores-after)), 1e-6)

    def check_rows(self, c, weights, canvas, rows, outside=False):
        table = read_hf.read_model(self.folder).weights["embed"]
        tiles = []
        for tile in check_docling.crops(c, canvas):
            main, *extra = check_docling.reference(c, weights, tile, True)
            tiles.append(np.hstack([main*12, *extra, np.zeros((c.cells, 4))]))
        cells = iter(np.vstack(tiles))
        expected = np.vstack([next(cells) if token == c.image_id else np.pad(table.rows(token, 1)[0], (0, c.width-c.text)) for token in c.page])
        if not outside:
            np.testing.assert_allclose(rows, expected, atol=1e-4)
            return
        # The CPU also quantizes the inputs of external matrix products.
        mask = np.array(c.page) == c.image_id
        np.testing.assert_array_equal(rows[~mask], expected[~mask])
        np.testing.assert_array_equal(rows[mask, -4:], expected[mask, -4:])
        for got, want in zip(np.split(rows[mask, :-4], c.views), np.split(expected[mask, :-4], c.views)):
            for a, b in zip(np.hsplit(got, 4), np.hsplit(want, 4)):
                self.assertLess(np.linalg.norm(a-b)/np.linalg.norm(b), .04)

    def test_outside_file(self):
        import litert_lm as lm
        from fast.container import Container
        from fast.pictures import ENCODER

        c, weights = checkpoint(self.folder, 4)
        c, _, _ = marked_page(self.folder, c)
        with redirect_stdout(StringIO()) as log:
            status = command(self.folder, 4, "--picture-grid", "3x2", "--picture-weights", "outside")
        self.assertEqual(status, 0, log.getvalue())
        path = self.folder/"result4.litertlm"
        self.assertEqual([s.kind for s in Container(path).sections if s.model_type == ENCODER], ["TFLiteModel", "TFLiteWeights"])
        picture, canvas = pattern(self.folder/"pattern.png")
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), runtime(path, self.folder) as engine:
            _, _, _, rows, _ = run_page(engine, picture, c)
        self.check_rows(c, weights, canvas, rows, outside=True)

    def verify(self, c, weights, marks, expected):
        packed = graph.encoder(c, weights, marks)
        path = self.folder/"encoder"
        path.write_bytes(b"".join(packed.graph()))
        table = read_hf.read_model(self.folder).weights["embed"]
        return check_docling.verify(c, weights, expected, table, [path], 1)[0]

    def test_graph(self):
        for factor in (2, 4):
            c, weights = checkpoint(self.folder, factor)
            for grid in ((1, 1), (3, 2), (4, 4)):
                with self.subTest(factor=factor, grid=grid):
                    config, marks, expected = marked_page(self.folder, replace(c, grid=grid))
                    row = self.verify(config, weights, marks, expected)
                    self.assertLess(row["unexplained"], 1e-5)
                    self.assertLess(row["encoder"], .04)

    def test_weight_placement(self):
        from fast.pictures import ENCODER, Pictures

        c, weights = checkpoint(self.folder, 4)
        c, marks, _ = marked_page(self.folder, c)
        media = Pictures(self.folder)
        path = self.folder/"encoder"
        path.write_bytes(b"".join(graph.encoder(c, weights, marks).graph()))
        media.graphs = {ENCODER: path}
        for backend, where, outside in [("cpu", None, False), ("cpu", "outside", True), ("gpu", "inside", False), ("gpu", None, True)]:
            part = media.parts(Namespace(path=backend, picture_weights=where))[ENCODER]
            self.assertEqual(part is not None, outside)
            if outside:
                self.assertTrue(part.rounds)

    def test_cells(self):
        from ai_edge_litert.interpreter import Interpreter

        for factor in (2, 4):
            c, weights = checkpoint(self.folder, factor)
            c, marks, _ = marked_page(self.folder, replace(c, grid=(1, 1)))
            packed = graph.encoder(c, weights, marks)
            run = Interpreter(model_content=b"".join(packed.graph()), num_threads=1).get_signature_runner()
            rgb = np.random.default_rng(358).integers(256, size=(32, 32, 3), dtype="u1")
            rows = run(images=rgb[None].astype("f4")/255)["features"][0]
            self.assertEqual(len(rows), c.cells+3)
            vocab = read(self.folder, "tokenizer")["model"]["vocab"]
            keys = ("<fake_token_around_image>", "<row_1_col_1>", "Ċ")
            np.testing.assert_array_equal(rows[[0, 1, -1], :64], [marks[vocab[k]] for k in keys])
            actual = np.hsplit(rows[2:-1, :-4], 4)
            original = check_docling.reference(c, weights, rgb)
            for i, want in enumerate(plain(rgb, weights, factor)):
                np.testing.assert_allclose(original[i]*(12 if i == 0 else 1), want, atol=1e-10)
                self.assertLess(np.linalg.norm(actual[i]-want)/np.linalg.norm(want), .04)

    def test_pil_tiles(self):
        from hashlib import sha256
        from ai_edge_litert.interpreter import Interpreter
        from fast.graph import Model

        # Row-major crops and a Pillow 13 bicubic overview of the seeded canvas.
        # Compare with explicit one-axis passes. At 8x4 and 16x2 height goes first.
        expected = {
            (1, 1): "acb0a4d936e1b45463f67cd9241ac40ca8784ec5315f899ac44b979d2d5b586c",
            (3, 2): "8ff409387f2a133045fdce1ee75ab94c3930e406be2d2b560145ce8d46a2a220",
            (2, 3): "7ca01cbabc9d93226e71b0f26dc01b1c3bcae31b565811869bdd27bd633b7e7d",
            (16, 2): "c97e37541efd5b84186f0460419f42cddeca4c613da37e5363cf2326317f0bb3",
            (8, 4): "9b982e32d81d5920b73ce92d42f4a182a34ee7e45688d43b52944c6122ffca8f",
            (1, 4): "c491a3cdfa76394285ff7d56fcd71da8e9379c737740f1430e3b29ce79441b53",
        }
        base, _ = checkpoint(self.folder)
        for grid, digest in expected.items():
            c = replace(base, grid=grid)
            rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
            g = Model().graph("serving_default")
            x = g.tensor([1, *c.image, 3])
            y = graph.tiles(g, c, x)
            g.model.signature(g, {"x": x}, {"tiles": y})
            run = Interpreter(model_content=bytes(g.model.serialize()), num_threads=1).get_signature_runner()
            found = run(x=rgb[None].astype("f4")/255)["tiles"]
            self.assertEqual(sha256(np.rint(found*255).astype("u1").tobytes()).hexdigest(), digest)
            self.assertEqual(sha256(np.stack(list(check_docling.crops(c, rgb))).tobytes()).hexdigest(), digest)

    def test_faults(self):
        c, weights = checkpoint(self.folder)
        c, marks, expected = marked_page(self.folder, c)
        positions, tiles, marked, shuffle = graph.positions, graph.tiles, graph.marked, graph.shuffle
        tower = graph.tower

        def exchanged(g, c, w, views):
            x = tower(g, c, w, views)
            columns = np.arange(c.width)
            columns[c.text:3*c.text] = np.roll(columns[c.text:3*c.text], c.text)
            return g.gather(x, g.integers(columns), 2)

        def first(g, c, images):
            return g.gather(tiles(g, c, images), g.integers(np.roll(np.arange(c.views), 1)))

        def missing(g, c, rows, marks):
            return g.slice(marked(g, c, rows, marks), [0, 1, 0], [1, c.slots-1, c.width])

        def transposed(g, c, x):
            y = shuffle(g, c, x)
            columns = np.arange(c.hidden*c.factor**2).reshape(c.factor, c.factor, -1)
            return g.gather(y, g.integers(columns.swapaxes(0, 1).ravel()), 2)

        def other_layer(g, c, w, views):
            return tower(g, replace(c, deepstack=(0, 1, 4)), w, views)

        def one_row(g, c, w, views):
            x = tower(g, c, w, views)
            scale = np.ones(g.shapes[x][1])
            scale[0] = 1.002
            return g.multiply(x, g.constant(scale, [1, len(scale), 1]))

        for fault, name, wrong, why in [
            ("one damaged row", "tower", one_row, "vector 0, row 0"),
            ("two taps exchanged", "tower", exchanged, "vector 1"),
            ("sine axes", "positions", lambda c: np.roll(positions(c), c.text//2, axis=1), "vector 0"),
            ("overview first", "tiles", first, "vector 0"),
            ("opening mark missing", "marked", missing, "page rows"),
            ("shuffle order", "shuffle", transposed, "vector 0"),
            ("tap layer", "tower", other_layer, "vector 2"),
        ]:
            with self.subTest(fault), patch.object(graph, name, wrong), self.assertRaisesRegex(Refused, why):
                self.verify(c, weights, marks, expected)

    def test_released_headers(self):
        from fast import contract
        from fast.minicpm_graph import statistics

        for name, cells in (("2b", 256), ("500m", 64)):
            folder = self.folder
            for key in ("config", "processor_config"):
                (folder/(key+".json")).write_text(json.dumps(RELEASED[name][key]))
            c = settings(folder)
            self.assertEqual((c.grid, c.cells, c.image), ((3, 2), cells, (1536, 1024)))
            entries = {key.replace("#", str(i)): (folder, "BF16", shape, 0)
                       for key, shape in RELEASED[name]["shapes"].items() for i in range(c.layers if "#" in key else 1)}
            pixtral.Weights(c, entries)
            weights = {k: np.zeros(shape, "f4") for k, shape in c.shapes() if len(shape) == 1 or k == eye.TABLE}
            if name == "2b":
                self.assertRaisesRegex(Unusable, "picture-grid", settings, folder, (4, 8))
            for grid in ((1, 1), (3, 2), (5, 6), (16, 2) if name == "500m" else (15, 2)):
                c = settings(folder, grid)
                # No tokenizer ships with the headers. Use one ID per mark and one per newline.
                words = {word: i for i, word in enumerate(dict.fromkeys(c.replacement()))}
                ids = [c.image_id if word.startswith("<image>") else words[word]
                       for word in c.replacement() for _ in range(c.cells if word.startswith("<image>") else 1)]
                c = replace(c, page=tuple(ids))
                marks = {i: np.zeros(c.text, "f4") for i in ids if i != c.image_id}
                g = graph.build(c, weights, marks)
                self.assertEqual(g.shapes[g.sub.outputs[0]], [1, c.slots, c.width])
                self.assertTrue(all(len(s) <= 4 for s in g.shapes))
                self.assertLessEqual(max(contract.batch_width(g.shapes[op.outputs[0]]) for op in g.sub.operators), contract.WIDEST//2)
                self.assertLessEqual(statistics(g.model.schema)[0]["largest_bytes"], 256 << 20)

    def test_page_context(self):
        # Use the release dimensions and cache with the small BPE, once for each newline rule.
        for name, cells, left in (("2b", 1792, 2221), ("500m", 448, 3565)):
            small, _ = checkpoint(self.folder)
            vocab = read_hf.read_settings(self.folder)[2].vocab
            for key in ("config", "processor_config"):
                (self.folder/(key+".json")).write_text(json.dumps(RELEASED[name][key]))
            room = read_hf.read_settings(self.folder)[2].cache
            self.assertEqual(room, 4032)
            c = replace(settings(self.folder), image_id=small.image_id)
            for joined in (True, False):
                tokenizer = read(self.folder, "tokenizer")
                if not joined:
                    tokenizer["model"]["merges"] = []
                    (self.folder/"tokenizer.json").write_text(json.dumps(tokenizer))
                config, _ = check_docling.with_tokens(c, metadata.Tokenizer(self.folder, vocab))
                self.assertEqual(config.page.count(c.image_id), cells)
                self.assertEqual(room-config.slots, left+int(joined))

    def test_coarse_settings(self):
        for factor, fine in ((2, True), (4, False)):
            _, weights = checkpoint(self.folder, factor, fine=fine)
            config = read(self.folder, "config")
            config["vision_config"].update(deepstack_visual_indexes=[2, 0, 4], attention_dropout=0)
            (self.folder/"config.json").write_text(json.dumps(config))
            processor = read(self.folder, "processor_config")
            processor["image_processor"]["resample"] = 3.0
            (self.folder/"processor_config.json").write_text(json.dumps(processor))
            c = settings(self.folder)
            self.assertEqual((c.deepstack, c.factor, c.has_fine), ((0, 2, 4), factor, fine))
            loaded = pixtral.Weights(c, read_hf.read_tensors(self.folder, keep_rotary=True))
            self.assertEqual(loaded.entries.keys(), weights.keys())
            for key, tensor in weights.items():
                np.testing.assert_array_equal(loaded[key], tensor)

    def test_tokenizer(self):
        c, weights = checkpoint(self.folder)
        tokens = read(self.folder, "tokenizer")
        tokens["model"]["merges"] = []
        path = self.folder/"tokenizer.json"
        path.write_text(json.dumps(tokens))
        config, marks, expected = marked_page(self.folder, c)
        vocab = tokens["model"]["vocab"]
        self.assertNotIn(vocab["ĊĊ"], config.page)
        self.assertEqual(config.page.count(vocab["Ċ"]), 4)
        self.assertEqual(config.slots, 7*c.cells+19)
        self.verify(config, weights, marks, expected)
        # A wrong mark of the same length must fail even when the image runs still fit.
        wrong = list(config.page)
        wrong[1] = vocab["<row_2_col_1>"]
        with self.assertRaisesRegex(Refused, "mark"):
            self.verify(replace(config, page=tuple(wrong)), weights, marks, expected)
        # Changing the complete replacement must not change the independent check.
        parts = list(c.replacement())
        parts[1] = "<row_2_col_1>"
        with patch.object(eye.Vision, "replacement", return_value=parts), self.assertRaisesRegex(Refused, "different page marks"):
            marked_page(self.folder, c)
        tokens["added_tokens"] = [t for t in tokens["added_tokens"] if t["content"] != "<image>"]
        path.write_text(json.dumps(tokens))
        with self.assertRaisesRegex(Refused, "runs of 16"):
            marked_page(self.folder, c)

    def test_settings(self):
        checkpoint(self.folder)
        for name, field, key, bad in [
            ("config", "vision_config", "deepstack_visual_indexes", [2, 0, 2]),
            ("config", "vision_config", "deepstack_visual_indexes", [2, 0, 5]),
            ("config", "vision_config", "deepstack_visual_indexes", [2, -1, 4]),
            ("config", "vision_config", "attention_dropout", False),
            ("config", "vision_config", "use_fine_route", 0),
            ("processor_config", "image_processor", "do_normalize", 1),
            ("config", "vision_config", "scale_factor", 3),
            ("config", "vision_config", "hidden_act", "gelu"),
            ("config", "vision_config", "unknown", True),
            ("processor_config", None, "image_seq_len", 17),
            ("processor_config", None, "unknown", None),
            ("processor_config", "image_processor", "fine_route", True),
            ("processor_config", "image_processor", "dense_max_scale", .8),
            ("processor_config", "image_processor", "do_normalize", False),
            ("processor_config", "image_processor", "unknown", 1),
        ]:
            path = self.folder/(name+".json")
            original = path.read_text()
            data = json.loads(original)
            (data[field] if field else data)[key] = bad
            path.write_text(json.dumps(data))
            with self.subTest(key), self.assertRaisesRegex(Refused, key):
                settings(self.folder)
            path.write_text(original)
        for grid in ((17, 1), (6, 6)):
            self.assertRaisesRegex(Unusable, "picture-grid", settings, self.folder, grid)

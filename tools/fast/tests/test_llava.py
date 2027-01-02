"""Small LLaVA checkpoints with the original templates and a byte tokenizer."""
import copy
import json
import math
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_docling, contract, docling_graph as graph, llava_eye as eye, model, pixtral, read_hf
from fast.errors import Refused, Unusable
from tests.picture_model import checkpoint as byte_model, save
from tests.test_docling_pictures import read, runtime
from tests.test_original import Folder, tensors
from tests.test_pictures import png

PUBLIC = json.loads(Path(__file__).with_name("llava.json").read_text())
KINDS = "llava_onevision", "llava_next", "llava"


def write(folder, name, data):
    (folder/(name+".json")).write_text(json.dumps(data))


def settings(folder, grid=None, context=None):
    a = Namespace(automatic_cells=True, picture_grid=grid, picture_bits=8, picture_forms=frozenset())
    return eye.settings(folder, read_hf.read_settings(folder, context)[2], a, read(folder, "config"))


def checkpoint(folder, kind):
    data = copy.deepcopy(PUBLIC[kind])
    outer, proc, image = (data[key] for key in ("config", "processor_config", "preprocessor_config"))
    one = kind == "llava_onevision"
    special = dict(image_end_token="<|im_end|>", image_token="<image>", image_break_token="<|im_start|>")
    byte_model(folder, processor=special, template=data["chat_template"]["chat_template"], static=False)
    if kind != "llava":
        (folder/"chat_template.jinja").unlink()
        write(folder, "chat_template", data["chat_template"])
    vocab = read(folder, "tokenizer")["model"]["vocab"]
    stop = "<|im_end|>" if one else "</s>"
    write(folder, "tokenizer_config", dict(bos_token="<s>", eos_token=stop, pad_token="<pad>"))
    write(folder, "generation_config", dict(bos_token_id=1, eos_token_id=vocab[stop]))
    outer.update(image_token_index=vocab["<image>"], vocab_size=len(vocab), pad_token_id=3)
    text = outer["text_config"]
    text.update(num_hidden_layers=4, hidden_size=64, intermediate_size=96, num_attention_heads=4,
                num_key_value_heads=2, vocab_size=len(vocab), max_position_embeddings=2048, eos_token_id=vocab[stop], bos_token_id=1)
    # The SigLIP crop has two spare pixels along both edges.
    vision = outer["vision_config"]
    old, size = vision["image_size"], 18 if one else 16
    vision.update(image_size=size, patch_size=4, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2)
    if kind != "llava":
        outer["image_grid_pinpoints"] = image["image_grid_pinpoints"] = [[n//old*size for n in p] for p in outer["image_grid_pinpoints"]]
    if one:
        proc.update(num_image_tokens=16)
        image.update(size=dict(height=size, width=size))
    else:
        proc.update(patch_size=4)
        image.update(size=dict(shortest_edge=size), crop_size=dict(height=size, width=size))
    for part in ("config", "processor_config", "preprocessor_config"):
        write(folder, part, data[part])
    c = settings(folder)
    rng = np.random.default_rng(358)
    text_weights = tensors(text["model_type"])
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        text_weights[key] = rng.normal(0, .055, (len(vocab), 64)).astype("f4")
    if one:
        del text_weights["lm_head.weight"]
    weights = {k: rng.normal(1. if len(shape) == 1 and k.endswith("weight") else 0.,
                             .1 if len(shape) == 1 else .7/np.sqrt(np.prod(shape[1:])), shape).astype("f4")
               for k, shape in c.shapes()}
    save(folder, {"language_model."+k: ("F32", x) for k, x in text_weights.items()} |
         {("vision_tower." if k.startswith("vision_model.") else "")+k: ("F32", x) for k, x in weights.items()})
    return c, weights


def command(folder, path, *options):
    parser = ArgumentParser()
    model.add_model_command(parser.add_subparsers())
    args = parser.parse_args(["model", str(folder), str(path), *options, "--bits", "8", "--threads", "1",
                              "--path", "cpu", "--no-gpu", "--context", "1024", "--prompt-lengths", "64,8"])
    return args.run(args)


class Llava(Folder):
    def test_processor_bos(self):
        from fast import check_text, metadata, pictures
        from fast.chat_template import render
        from fast.docling_eye import tokenize

        # Both processors tokenize the expanded prompt with special tokens. One <s> (ID 1) precedes USER or [INST].
        for kind, prefix in (("llava", [63, 61, 47, 60, 36, 231]), ("llava_next", [7, 231])):
            c, _ = checkpoint(self.folder, kind)
            config = read_hf.read_settings(self.folder)[2]
            write(self.folder, "tokenizer_config", read(self.folder, "tokenizer_config") | dict(add_bos_token=True))
            media = pictures.Pictures(self.folder)
            media.config, media.document, media.context, media.info = c, True, 1024, {}
            user = dict(role="user", content=[dict(type="image"), dict(type="text", text="Hello")])
            template = PUBLIC[kind]["chat_template"]["chat_template"]
            starts, prompts = [], []
            for start in ("", "{{ bos_token }}", "<s>"):
                sections, _, chat = metadata.describe(self.folder, config, start+template if start else None, media=media)
                starts.append(check_text.Vocabulary(sections=sections).beginning)
                prompts.extend(render(chat.template, [user], add_generation_prompt=True).split("<|image_pad|>"))
            ids = tokenize(metadata.Tokenizer(self.folder, config.vocab), prompts)
            for beginning, left, right in zip(starts, ids[::2], ids[1::2], strict=True):
                self.assertEqual(beginning + left, [1] + prefix)
                self.assertNotIn(1, right)

    def test_revision_is_a_remark(self):
        from fast import check_rounding

        checkpoint(self.folder, "llava")
        outer = read(self.folder, "config")
        expected = read_hf.read_model(self.folder).config
        outer["_commit_hash"] = "wrapper"
        outer["text_config"]["_commit_hash"] = "decoder"
        write(self.folder, "config", outer)
        self.assertEqual(read_hf.read_model(self.folder).config, expected)
        self.assertEqual(check_rounding._original(self.folder)[1], [])

    def test_explicit_grid(self):
        for kind in KINDS[:2]:
            c, _ = checkpoint(self.folder, kind)
            for name in ("config", "preprocessor_config"):
                data = read(self.folder, name)
                data["image_grid_pinpoints"] = [[3*c.size, c.size], [c.size, 2*c.size]]
                write(self.folder, name, data)
            for grid in ((3, 1), (1, 2)):
                self.assertEqual(settings(self.folder, grid).grid, grid)
            for grid in ((1, 1), (4, 1)):
                with self.assertRaisesRegex(Unusable, "from 1x2, 3x1"):
                    settings(self.folder, grid)

    def test_large_newline(self):
        for kind in KINDS[:2]:
            c, weights = checkpoint(self.folder, kind)
            weights[eye.LINE].fill(1e6)
            rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
            rows = check_docling.llava_page(c, weights, rgb, True)
            check_docling.check_llava(c, weights, rgb, rows, None)
            wrong = rows.copy()
            wrong[0] *= 1.002
            with self.subTest(kind), self.assertRaisesRegex(Refused, "picture cells"):
                check_docling.check_llava(c, weights, rgb, wrong, None)
            rows[[c.cells, c.cells+1]] = rows[[c.cells+1, c.cells]]
            self.assertRaisesRegex(Refused, "picture cells", check_docling.check_llava, c, weights, rgb, rows, None)

    def test_one_tile(self):
        for kind, tokens, minimum, default in [(eye.ONE, 1485, 1536, 4096), (eye.NEXT, 1176, 1280, 4032)]:
            for name in ("config", "preprocessor_config", "processor_config"):
                write(self.folder, name, PUBLIC[kind][name])
            self.assertEqual(read_hf.read_settings(self.folder)[2].cache, default)
            if kind == eye.NEXT:
                # Mistral's smallest pinpoint is 336x672. There is no 336x336 fallback.
                with self.assertRaisesRegex(Unusable, "picture-grid"):
                    settings(self.folder, (1, 1))
                with self.assertRaisesRegex(Unusable, "context"):
                    settings(self.folder, context=1208)
                for name in ("config", "preprocessor_config"):
                    data = read(self.folder, name)
                    data["image_grid_pinpoints"].append([336, 336])
                    write(self.folder, name, data)
            self.assertEqual(settings(self.folder, (1, 1)).slots, tokens)
            for grid in (None, (1, 1)):
                with self.subTest(kind=kind, grid=grid):
                    with self.assertRaisesRegex(Unusable, "context"):
                        settings(self.folder, grid, minimum-4)
                    c = settings(self.folder, grid, minimum)
                    self.assertEqual((c.grid, c.views, c.slots), ((1, 1), 2, tokens))
                    weights = {k: np.zeros(shape, "f4") for k, shape in c.shapes() if len(shape) == 1 or k == eye.TABLE}
                    g = graph.build(c, weights, {})
                    self.assertEqual(g.shapes[g.sub.outputs[0]], [1, tokens, c.text])

    def test_one_tile_faults(self):
        path = self.folder/"encoder"
        pack = graph.llava_rows

        def overview_only(g, c, weights, vectors):
            return g.concat([vectors, g.constant(weights[eye.LINE], [1, 1, c.text])], 1)

        def misplaced(g, c, weights, vectors):
            order = np.arange(c.slots)
            order[0], order[-1] = order[-1], order[0]
            return g.gather(pack(g, c, weights, vectors), g.integers(order), 1)

        for kind in KINDS[:2]:
            c, weights = checkpoint(self.folder, kind)
            c = replace(c, grid=(1, 1))
            with self.subTest(kind, fault="overview only"), patch.object(graph, "llava_rows", overview_only), \
                    patch.object(eye.Vision, "views", 1), patch.object(eye.Vision, "slots", c.cells+1):
                path.write_bytes(b"".join(graph.encoder(c, weights, {}).graph()))
                with self.assertRaisesRegex(Refused, "packed length"):
                    check_docling.verify(c, weights, (), None, [path], 1)
            with self.subTest(kind, fault="line end first"), patch.object(graph, "llava_rows", misplaced):
                path.write_bytes(b"".join(graph.encoder(c, weights, {}).graph()))
                with self.assertRaisesRegex(Refused, "image_newline"):
                    check_docling.verify(c, weights, (), None, [path], 1)

    def test_filter_faults(self):
        def nearest(source, target):
            return np.eye(source)[((np.arange(target)+.5)*source/target).astype(int)]

        def box(source, target):
            return np.eye(target).repeat(source//target, axis=1)*target/source

        path = self.folder/"encoder"
        self.addCleanup(setattr, graph.cubic, "__code__", graph.cubic.__code__)
        for kind in KINDS[:2]:
            c, weights = checkpoint(self.folder, kind)
            for kernel in (nearest, box):
                # Change the function itself so a second import sees the fault too.
                with self.subTest(kind, kernel=kernel.__name__):
                    graph.cubic.__code__ = kernel.__code__
                    path.write_bytes(b"".join(graph.encoder(c, weights, {}).graph()))
                    with self.assertRaisesRegex(Refused, "picture cells"):
                        check_docling.verify(c, weights, (), None, [path], 1)

    def test_image_spacing(self):
        from fast import metadata

        c, _ = checkpoint(self.folder, "llava")
        # AddedToken consumes the space before <image> with lstrip and the newline after it with rstrip.
        tokens = read(self.folder, "tokenizer")
        image = tokens["added_tokens"][5]
        for flag in ("lstrip", "rstrip"):
            tokens["added_tokens"][5] = image | {flag: True}
            write(self.folder, "tokenizer", tokens)
            with self.subTest(flag), self.assertRaisesRegex(Refused, "<image>"):
                check_docling.with_tokens(c, metadata.Tokenizer(self.folder, len(tokens["model"]["vocab"])))

    def test_one_picture_question(self):
        from fast import chat_template, metadata, pictures

        c, _ = checkpoint(self.folder, "llava_onevision")
        media = pictures.Pictures(self.folder)
        media.config, media.document, media.context, media.info = c, True, 1024, {}
        chat = metadata.describe(self.folder, read_hf.read_settings(self.folder)[2], media=media, one_question=True)[2]
        self.assertTrue(chat.media)
        for _, messages, context, expected in chat.media:
            self.assertEqual(sum(m["role"] == "user" for m in messages), 1)
            self.assertEqual(chat_template.render(chat.template, messages, add_generation_prompt=True, **context), expected)
        with self.assertRaisesRegex(chat_template.TemplateError, chat_template.ONE_QUESTION):
            chat_template.render(chat.template, media.talks()["a picture in both questions"])

    def test_bare_image(self):
        from fast import metadata, pictures
        from fast.chat_template import render

        c, _ = checkpoint(self.folder, "llava")
        media = pictures.Pictures(self.folder)
        media.config, media.document, media.context, media.info = c, True, 1024, {}
        template = PUBLIC["llava"]["chat_template"]["chat_template"].replace("{{ '<image>\n' }}", "<image>\n")
        chat = metadata.describe(self.folder, read_hf.read_settings(self.folder)[2], template, media=media)[2]
        msg = dict(role="user", content=[dict(type="image"), dict(type="text", text="Hello")])
        self.assertEqual(render(chat.template, [msg], add_generation_prompt=True), "USER: <|image_pad|>\nHello ASSISTANT:")

    def test_room_and_window(self):
        from fast import check_checkpoint

        for name in ("config", "preprocessor_config", "processor_config"):
            write(self.folder, name, PUBLIC[eye.ONE][name])
        self.assertLess(settings(self.folder, context=3700).slots, 3700-512)
        outer = read(self.folder, "config")
        text = outer["text_config"]
        text.update(num_key_value_heads=None)
        write(self.folder, "config", outer)
        self.assertEqual(read_hf.read_settings(self.folder)[0]["num_key_value_heads"], text["num_attention_heads"])
        text.update(use_sliding_window=True, max_window_layers=0)
        text.pop("sliding_window", None)
        write(self.folder, "config", outer)
        self.assertRaisesRegex(Unusable, "4096 positions", read_hf.read_settings, self.folder, 8192)
        self.assertEqual(check_checkpoint.decoder(outer)["sliding_window"], 4096)
        for left in (dict(sliding_window=None), dict(use_sliding_window=False)):  # no layer has a window
            with self.subTest(left):
                write(self.folder, "config", outer | {"text_config": text | left})
                self.assertEqual(read_hf.read_settings(self.folder, 8192)[2].cache, 8192)

    def test_room_for_text(self):
        for name in ("config", "preprocessor_config", "processor_config"):
            write(self.folder, name, PUBLIC[eye.NEXT][name])
        for context, grid in ((3184, (2, 2)), (3180, (2, 1))):  # 2,928 rows and the 256 for the text fit exactly
            self.assertEqual(settings(self.folder, context=context).grid, grid)
        for name in ("config", "preprocessor_config", "processor_config"):
            write(self.folder, name, PUBLIC["llava"][name])
        self.assertEqual(settings(self.folder, context=640).slots, 576)  # a single view needs no room of its own

    def test_names_and_defaults(self):
        from fast import metadata

        for kind in KINDS:
            c, _ = checkpoint(self.folder, kind)
            headers = read_hf.read_tensors(self.folder)
            modern = {k.replace("vision_tower.vision_model.", "model.vision_tower."): v for k, v in headers.items()}
            pixtral.Weights(c, modern)
            key = "vision_tower."+eye.TABLE
            self.assertRaisesRegex(Refused, "twice", pixtral.Weights, c, modern | {key: headers[key]})
            outer = read(self.folder, "config")
            outer["image_token_id"] = outer["image_token_index"]
            outer["rope_theta"] = outer["text_config"].get("rope_theta", 10000.)
            write(self.folder, "config", outer)
            self.assertEqual(settings(self.folder), c)
            del outer["image_token_index"]
            write(self.folder, "config", outer)
            self.assertEqual(settings(self.folder), c)
            write(self.folder, "config", dict(outer, image_token_index=1))
            self.assertRaisesRegex(Refused, "image_token", settings, self.folder)
            write(self.folder, "config", dict(outer, rope_theta=42.))
            self.assertRaisesRegex(Refused, "rope_theta", settings, self.folder)
        del outer["text_config"]["eos_token_id"]
        write(self.folder, "config", outer)
        (self.folder/"generation_config.json").unlink()
        sections, _, _ = metadata.describe(self.folder, read_hf.read_settings(self.folder)[2])
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertEqual([i for stop in meta.stop_tokens for i in stop.token_ids.ids], [2])

    def test_command(self):
        prompts = ("<|im_start|>user <|image_pad|>\nHello<|im_end|><|im_start|>assistant\n",
                   "[INST] <|image_pad|>\nHello [/INST]", "USER: <|image_pad|>\nHello ASSISTANT:")
        for kind, prompt in zip(KINDS, prompts):
            with self.subTest(kind):
                c, _ = checkpoint(self.folder, kind)
                path = self.folder/(kind+".litertlm")
                with redirect_stdout(StringIO()) as log:
                    status = command(self.folder, path, "--pictures")
                self.assertEqual(status, 0, log.getvalue())
                self.assertIn(f"{c.grid[0]}x{c.grid[1]} fixed grid, {c.slots} tokens per picture", log.getvalue())
                self.assertIn(f"{c.views} view{'s' if c.views > 1 else ''} of one page", log.getvalue())
                if kind != "llava":
                    self.assertIn("overview", log.getvalue())
                self.assertIn("stretch", log.getvalue())
                if kind == "llava_onevision":
                    self.assertIn("Video is left out.", log.getvalue())
                    self.assertIn("one picture per question", log.getvalue())
                picture = png(self.folder/"sample.png", c.image[1], c.image[0])
                message = dict(role="user", content=[picture, dict(type="text", text="Hello")])
                with runtime(path, self.folder) as engine, engine.create_conversation() as talk:
                    self.assertEqual(talk.render_message_to_string(message), prompt)
                    talk.send_message(message, max_output_tokens=1)
                    self.assertEqual(talk.token_count, len(engine.tokenize(prompt.replace("<|image_pad|>", "<image>"*c.slots)))+1)

    def test_text_only(self):
        for kind in KINDS:
            with self.subTest(kind):
                checkpoint(self.folder, kind)
                with redirect_stdout(StringIO()) as log:
                    status = command(self.folder, self.folder/(kind+".litertlm"))
                self.assertEqual(status, 0, log.getvalue())
                self.assertIn("language part only", log.getvalue())

    def test_reference_headers(self):
        from fast.container import Source
        from fast.minicpm_graph import statistics
        from fast.old_graph import Model

        for kind, expected in zip(KINDS, [(26, 3699), (23, 2928), (23, 576)]):
            with self.subTest(kind):
                data = PUBLIC[kind]
                for part in ("config", "preprocessor_config", "processor_config"):
                    write(self.folder, part, data[part])
                headers = {k.replace("*", str(i)): (self.folder, dtype, shape, 0)
                           for k, (dtype, shape, count) in data["tensors"].items() for i in range(count)}
                with patch.object(read_hf, "read_tensors", return_value=headers):
                    decoder = read_hf.read_model(self.folder)
                c = settings(self.folder)
                self.assertEqual((c.layers, c.slots), expected)
                self.assertEqual(c.text, decoder.config.hidden)
                pixtral.Weights(c, headers)
                compact = dict(data["config"])
                for key in ("vision_config", "vision_feature_layer", "vision_feature_select_strategy", "image_grid_pinpoints",
                            "projector_hidden_act", "image_token_index"):
                    compact.pop(key, None)
                write(self.folder, "config", compact)
                self.assertEqual(settings(self.folder), c)
                write(self.folder, "config", data["config"])
                if kind == "llava_onevision":
                    self.assertIs(decoder.weights["head"], decoder.weights["embed"])
                    self.assertEqual(settings(self.folder, context=2048).slots, 1485)
                    self.assertEqual(settings(self.folder, context=3072).grid, (2, 1))
                    c = settings(self.folder, context=8192)
                    self.assertEqual((c.grid, c.detail, c.slots), ((5, 4), (90, 72), 7299))
                weights = {k: np.zeros(shape, "f4") for k, shape in c.shapes() if len(shape) == 1 or k == eye.TABLE}
                g = graph.build(c, weights, {})
                self.assertEqual(g.shapes[g.sub.outputs[0]], [1, c.slots, c.text])
                self.assertLessEqual(max(contract.batch_width(g.shapes[op.outputs[0]]) for op in g.sub.operators), contract.WIDEST//2)
                self.assertLessEqual(statistics(g.model.schema)[0]["largest_bytes"], 256 << 20)
                self.assertNotIn(f"vision_model.encoder.layers.{c.layers}.mlp.fc1.weight", g.weights)
                model = Model(Source(g.model.serialize()))
                faults = [f for f in contract.gpu_inputs([(model, "picture ")]) if f.effect in (contract.REFUSED, contract.WRONG)]
                self.assertEqual(faults, [])

    def test_settings(self):
        checkpoint(self.folder, "llava_next")
        for file, section, key, value in [
            ("config", None, "new_projection", "after"),
            ("config", "text_config", "another_norm", "after"),
            ("config", "vision_config", "hidden_act", "gelu"),
            ("config", "vision_config", "another_factor", 3),
            ("config", None, "vision_feature_layer", [-2]),
            ("config", None, "vision_feature_layer", -5),
            ("config", None, "vision_feature_select_strategy", "full"),
            ("config", None, "projector_hidden_act", "silu"),
            ("config", None, "multimodal_projector_bias", False),
            ("config", None, "use_image_newline_parameter", False),
            ("config", None, "image_grid_pinpoints", [[16, 20]]),
            ("processor_config", None, "patch_size", 3),
            ("preprocessor_config", None, "resample", 1),
            ("preprocessor_config", None, "image_std", [0]*3),
        ]:
            with self.subTest(key):
                before = read(self.folder, file)
                data = copy.deepcopy(before)
                (data[section] if section else data)[key] = value
                write(self.folder, file, data)
                with self.assertRaisesRegex(Refused, key):
                    settings(self.folder)
                write(self.folder, file, before)
        outer = read(self.folder, "config")
        for index, depth in [(0, 0), (1, 1), (-1, 3), (-3, 1)]:
            write(self.folder, "config", outer | dict(vision_feature_layer=index))
            self.assertEqual(settings(self.folder).layers, depth)
        checkpoint(self.folder, "llava")
        with self.assertRaisesRegex(Unusable, "1x1"):
            settings(self.folder, (2, 2))

    def test_faults(self):
        c, weights = checkpoint(self.folder, "llava_next")
        path = self.folder/"encoder"
        tiles, rows, matrix, patches = graph.tiles, graph.llava_rows, graph.matrix, graph.patches

        def exchanged(g, c, images):
            return g.gather(tiles(g, c, images), g.integers([1, 0, 2, 3, 4]))

        def missing(g, c, w, vectors):
            return g.slice(rows(g, c, w, vectors), [0, 0, 0], [1, c.slots-1, c.text])

        def transposed(c, w, name):
            m = matrix(c, w, name)
            return m.T.copy() if name == "multi_modal_projector.linear_2.weight" else m

        def swapped(g, c, w, images):
            return patches(g, replace(c, mean=c.std, std=c.mean), w, images)

        for key, wrong, why in [("tiles", exchanged, "picture cells"), ("llava_rows", missing, "page rows"),
                                ("matrix", transposed, "picture cells"), ("patches", swapped, "picture cells")]:
            with self.subTest(key), patch.object(graph, key, wrong):
                path.write_bytes(b"".join(graph.encoder(c, weights, {}).graph()))
                with self.assertRaisesRegex(Refused, why):
                    check_docling.verify(c, weights, (), None, [path], 1)

    def test_cells(self):
        from ai_edge_litert.interpreter import Interpreter

        grids = {"llava_onevision": [(1, 1), (2, 2), (5, 4)], "llava_next": [(1, 1), (2, 2)], "llava": [(1, 1)]}
        for kind in KINDS:
            c, weights = checkpoint(self.folder, kind)
            for grid in grids[kind]:
                with self.subTest(kind=kind, grid=grid):
                    c = replace(c, grid=grid)
                    packed = graph.encoder(c, weights, {})
                    run = Interpreter(model_content=b"".join(packed.graph()), num_threads=1).get_signature_runner()
                    rgb = np.random.default_rng(358).integers(256, size=(*c.image, 3), dtype="u1")
                    rows = run(images=rgb[None].astype("f4")/255)["features"][0]
                    want = plain(rgb, weights, kind, grid)
                    np.testing.assert_allclose(check_docling.llava_page(c, weights, rgb), want, atol=1e-10)
                    self.assertLess(np.linalg.norm(rows-want)/np.linalg.norm(want), .04)
                    stored = check_docling.llava_page(c, weights, rgb, True)
                    np.testing.assert_allclose(rows, stored, atol=2e-5, rtol=2e-5)


def plain(rgb, weights, kind, grid):
    """CLIP or SigLIP, projector and pack_image_features in checkpoint order."""
    from fast.ocr_eye import _resize

    w = {k.removeprefix("vision_model."): v.astype("f8") for k, v in weights.items()}
    one = kind == "llava_onevision"
    image = PUBLIC[kind]["preprocessor_config"]

    def linear(x, layer):
        return x @ w[layer+".weight"].T + w[layer+".bias"]

    def norm(x, layer):
        y = x - x.mean(-1, keepdims=True)
        return y / np.sqrt(x.var(-1, keepdims=True)+(1e-6 if one else 1e-5)) * w[layer+".weight"] + w[layer+".bias"]

    def encode(tile):
        p = (tile/255. - image["image_mean"])/image["image_std"]
        patches = np.stack([p[i:i+4, j:j+4] for i in range(0, 16, 4) for j in range(0, 16, 4)])
        x = np.einsum("nijc,dcij->nd", patches, w["embeddings.patch_embedding.weight"])
        if one:
            x += w["embeddings.patch_embedding.bias"]
        else:
            x = np.vstack([w["embeddings.class_embedding"], x])
        x += w["embeddings.position_embedding.weight"]
        if not one:
            x = norm(x, "pre_layrnorm")
        for i in range(3 if one else 2):
            layer = f"encoder.layers.{i}."
            y = norm(x, layer+"layer_norm1")
            q, k, v = [linear(y, layer+"self_attn."+a+"_proj").reshape(len(x), 2, 16).swapaxes(0, 1) for a in "qkv"]
            scores = q @ k.swapaxes(1, 2) / 4
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            y = (probs / probs.sum(-1, keepdims=True)) @ v
            x += linear(y.swapaxes(0, 1).reshape(x.shape), layer+"self_attn.out_proj")
            y = linear(norm(x, layer+"layer_norm2"), layer+"mlp.fc1")
            if one:
                y = .5*y*(1+np.tanh(np.sqrt(2/np.pi)*(y + .044715*y**3)))
            else:
                y = y/(1+np.exp(-1.702*y))
            x += linear(y, layer+"mlp.fc2")
        y = linear(x if one else x[1:], "multi_modal_projector.linear_1")
        y = .5*y*(1+np.vectorize(math.erf)(y/np.sqrt(2)))
        return linear(y, "multi_modal_projector.linear_2")

    if kind == "llava":
        return encode(rgb)
    size = 18 if one else 16
    overview = encode(_resize(rgb, size, size))
    detail = np.vstack([np.hstack([encode(tile).reshape(4, 4, 64) for tile in np.hsplit(strip, grid[1])])
                        for strip in np.vsplit(rgb, grid[0])])
    h, width, _ = detail.shape
    scale = math.sqrt(h*width/(9*16))
    if one and scale > 1.1:
        nh, nw = int(h//scale), int(width//scale)
        y, x = np.indices((nh, nw))
        y, x = (y+.5)*h/nh-.5, (x+.5)*width/nw-.5
        i, j = y.astype(int), x.astype(int)
        dy, dx = (y-i)[..., None], (x-j)[..., None]
        detail = ((1-dy)*((1-dx)*detail[i, j]+dx*detail[i, j+1]) +
                  dy*((1-dx)*detail[i+1, j]+dx*detail[i+1, j+1]))
    return np.vstack([overview, *[np.vstack([row, w["image_newline"]]) for row in detail]])

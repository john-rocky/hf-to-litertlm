"""Test the complete sheet, including every projected separator and the prompt around it."""
from argparse import Namespace
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest.mock import patch

import numpy as np

from fast import check_docling, docling_graph, llava_eye, phi3_eye, pixtral, read_hf
from fast import chat_template, metadata
from fast.errors import Refused, TemplateError, Unusable
from fast.pictures import Pictures as Media
from tests import picture_model
from tests.phi3_plain import plain
from tests.test_docling_pictures import read, runtime
from tests.test_llava import command, write
from tests.test_minicpm_pictures import random_eye, settings as mini_settings
from tests.test_original import Folder
from tests.test_pictures import png
from tests.vision_decoders import MINI, PHI, checkpoint, published


def small_clip():
    # The makers hard-code these sizes. Shrink the same constructor for the test only.
    return patch.object(llava_eye, "vision_settings", return_value=(32, 48, 2, 3, 16, 4, 1e-5))


def settings(folder, grid=None, context=1024):
    options = Namespace(picture_forms=frozenset(), picture_bits=16, automatic_cells=True, picture_grid=grid)
    return phi3_eye.settings(folder, read_hf.read_settings(folder, context)[2], options, read(folder, "config"))


def pictures(folder, name):
    _, decoder = checkpoint(folder, name)
    with small_clip():
        c = settings(folder)
    weights = {}
    for key, x in random_eye(c).items():
        path = "img_processor."+key if key.startswith("vision_model.") else key
        weights["model.vision_embed_tokens."+path] = x.astype("f2").astype("f4")
    picture_model.save(folder, {k: ("F32", v) for k, v in (weights | decoder).items()})
    return c, weights


class Pictures(Folder):
    def test_page(self):
        from ai_edge_litert.interpreter import Interpreter

        c, original = pictures(self.folder, PHI[1])
        image = read(self.folder, "preprocessor_config")
        weights = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        for grid in ((1, 1), (2, 1), (3, 2), (2, 4)):
            with self.subTest(grid=grid):
                c = replace(c, grid=grid)
                packed = docling_graph.encoder(c, weights, {})
                run = Interpreter(model_content=b"".join(packed.graph()), num_threads=1).get_signature_runner()
                rgb = np.random.default_rng(358).integers(256, size=(*c.image, 3), dtype="u1")
                rows = run(images=rgb[None].astype("f4")/255)["features"][0]
                want = plain(rgb, original, image)
                np.testing.assert_allclose(check_docling.llava_page(c, weights, rgb), want, atol=1e-10)
                np.testing.assert_allclose(rows, want, atol=2e-5, rtol=2e-5)

    def test_separator(self):
        c, _ = pictures(self.folder, PHI[0])
        weights = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        wrong = {key: weights[key] for key, _ in c.shapes()}
        wrong["glb_GN"] = wrong["sub_GN"][0]
        path = self.folder/"encoder.tflite"
        path.write_bytes(b"".join(docling_graph.encoder(c, wrong, {}).graph()))
        with self.assertRaisesRegex(Refused, "glb_GN"):
            check_docling.verify(c, weights, (), None, [path], 1)

    def test_large_separators(self):
        c, _ = pictures(self.folder, PHI[0])
        weights = random_eye(c)
        weights["glb_GN"] *= 1e6
        weights["sub_GN"] *= 1e6
        path = self.folder/"encoder"
        project = docling_graph.phi3_graph.project

        def verify():
            path.write_bytes(b"".join(docling_graph.encoder(c, weights, {}).graph()))
            check_docling.verify(c, weights, (), None, [path], 1)

        def blank(g, c, weights, vectors):
            return project(g, c, weights, g.multiply(vectors, g.number(0., [1]*3)))

        verify()
        with self.subTest("blank"), patch.object(docling_graph.phi3_graph, "project", blank):
            with self.assertRaisesRegex(Refused, "picture cells"):
                verify()

        for index, name in [(0, "picture cells"), (-1, "sub_GN")]:
            def scaled(g, c, weights, vectors):
                scale = np.ones(c.slots)
                scale[index] = 1.002
                return g.multiply(project(g, c, weights, vectors), g.constant(scale, [1, c.slots, 1]))

            with self.subTest(index=index), patch.object(docling_graph.phi3_graph, "project", scaled):
                with self.assertRaisesRegex(Refused, name):
                    verify()

    def test_processor(self):
        rgb = np.zeros((500, 352, 3), "u1")
        for limit, grid in ((4, (2, 2)), (16, (4, 3))):
            self.assertEqual(phi3_eye.grid_for(352, 500, limit), grid)
            page = phi3_eye.prepare_picture(rgb, grid)
            np.testing.assert_array_equal(page.transpose(1, 0, 2), phi3_eye.prepare_picture(rgb.transpose(1, 0, 2), grid[::-1]))
            w = int(336*grid[0]/(500/352))
            left = (336*grid[1]-w)//2
            self.assertTrue((page[:, :left] == 255).all() and (page[:, left+w:] == 255).all())
            self.assertFalse(page[:, left:left+w].any())
        self.assertRaises(Unusable, phi3_eye.prepare_picture, rgb, (4, 2))
        # A three-pixel ramp becomes 336 columns, with 56 white rows above and below.
        ramp = np.zeros((2, 3, 3), "u1")
        ramp[:, 1] = 255
        page = phi3_eye.prepare_picture(ramp, (1, 1))
        np.testing.assert_array_equal(page[56, [55, 56, 111, 112, 167, 168], 0], [0, 1, 126, 129, 254, 254])
        np.testing.assert_array_equal(page[[55, 56, 279, 280], 0, 0], [255, 0, 0, 255])

    def test_rgb(self):
        for name in PHI:
            published(self.folder, name)
            image = read(self.folder, "preprocessor_config")
            expected = settings(self.folder)
            write(self.folder, "preprocessor_config", dict(image, do_convert_rgb=False))
            self.assertEqual(settings(self.folder), expected)
            write(self.folder, "preprocessor_config", dict(image, do_convert_rgb=0))
            self.assertRaisesRegex(Refused, "do_convert_rgb", settings, self.folder)

    def test_slices(self):
        for name in MINI:
            outer = published(self.folder, name)
            image = read(self.folder, "preprocessor_config")
            for enabled in (False, True):
                write(self.folder, "config", dict(outer, slice_mode=enabled))
                write(self.folder, "preprocessor_config", dict(image, slice_mode=not enabled))
                with self.subTest(name=name, enabled=enabled), self.assertRaisesRegex(Refused, "slice_mode"):
                    mini_settings(self.folder, (), grid=(1, 1))
            write(self.folder, "config", dict(outer, slice_mode=False))
            self.assertEqual(mini_settings(self.folder, ()).grid, (1, 1))
            self.assertRaisesRegex(Refused, "slice_mode", mini_settings, self.folder, (), grid=(2, 2))

    def test_room(self):
        for name in MINI:
            published(self.folder, name)
            for grid, rows, least in ((None, 66, 112), ((2, 2), 331, 384)):  # whole calls of 16 or 128 tokens
                a = Namespace(automatic_cells=True, picture_cells=(196,), picture_grid=grid, picture_bits=8, picture_forms=frozenset())
                media = Media(self.folder)
                text, _, decoder = read_hf.read_settings(self.folder, least)
                media.configure(text, decoder, a)
                self.assertEqual(media.config.tokens, rows)
                with self.subTest(name=name, grid=grid), self.assertRaisesRegex(Unusable, f"--context {least}"):
                    media.configure(text, replace(decoder, cache=least-4), a)

    def test_video(self):
        for name in MINI:
            checkpoint(self.folder, name)
            media = Media(self.folder)
            media.config = mini_settings(self.folder, ())
            chat = metadata.describe(self.folder, read_hf.read_settings(self.folder)[2], media=media)[2]
            for part in (dict(type="video"), dict(video="clip")):
                message = dict(role="user", content=[part, dict(type="text", text="Hello")])
                with self.subTest(name=name, part=part), self.assertRaisesRegex(TemplateError, r"^Videos are not supported\.$"):
                    chat_template.render(chat.template, [message], add_generation_prompt=True)

    def test_limits(self):
        c = published(self.folder, PHI[0])
        self.assertRaises(Unusable, settings, self.folder, None, 256)
        self.assertRaises(Refused, settings, self.folder, (3, 2))
        self.assertEqual(settings(self.folder, context=512).grid, (1, 1))
        for section, key, value in (("img_processor", "layer_idx", -1), ("img_processor", "type_feature", "cls_patch"),
                                    ("embd_layer", "hd_transform_order", "glb_sub"), ("embd_layer", "use_hd_transform", False),
                                    ("img_processor", "model_name", "other"), ("embd_layer", "unknown", "flag")):
            write(self.folder, "config", c | {section: c[section] | {key: value}})
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                settings(self.folder)
        write(self.folder, "config", c)
        image = read(self.folder, "preprocessor_config")
        for key, value in (("num_crops", 0), ("do_resize", False), ("image_std", [0.]*3)):
            write(self.folder, "preprocessor_config", image | {key: value})
            self.assertRaisesRegex(Refused, key, settings, self.folder)

    def command(self, name="pictures"):
        out = self.folder/(name+".litertlm")
        with redirect_stdout(StringIO()) as log:
            code = command(self.folder, out, "--pictures", "--picture-grid", "2x2")
        self.assertEqual(code, 0, log.getvalue())
        self.log = log.getvalue()
        return out

    def test_runtime(self):
        c, _ = pictures(self.folder, PHI[0])
        write(self.folder, "tokenizer_config", dict(add_bos_token=True, bos_token="<s>", eos_token="</s>"))
        with small_clip():
            path = self.command()
        self.assertIn("one packed page", self.log)
        picture = png(self.folder/"sample.png", c.image[1], c.image[0])
        message = dict(role="user", content=[picture, dict(type="text", text="Hello")])
        with runtime(path, self.folder) as engine, engine.create_conversation() as talk:
            prompt = talk.render_message_to_string(message)
            self.assertEqual(prompt, "<|user|>\n<|image_pad|><s>\nHello<|end|>\n<|assistant|>\n")
            talk.send_message(message, max_output_tokens=1)
            text = sum(len(engine.tokenize(x)) for x in prompt.split("<|image_pad|>"))
            self.assertEqual(talk.token_count, text+c.slots+2)

    def test_resampler(self):
        """One 128-wide head on a nonsquare view, with horizontal positions first."""
        from ai_edge_litert.interpreter import Interpreter
        from fast import minicpm_graph, picture_graph
        from fast.graph import Model

        checkpoint(self.folder, MINI[0])
        c = mini_settings(self.folder, (), bits=16)
        weights = {k: v.astype("f2").astype("f4") for k, v in random_eye(c).items()}
        g = Model().graph("serving_default")
        x = g.tensor([1, 15, 32], name="patches")
        y = minicpm_graph.resampler(g, c, weights, x, (3, 5), 1)
        picture_graph.signed(g, {"patches": x}, {"rows": y})
        packed = picture_graph.bound([g], c, weights, 16, minicpm_graph.matrix)
        run = Interpreter(model_content=b"".join(packed.graph()), num_threads=1).get_signature_runner()
        patches = np.random.default_rng(59).normal(size=(15, 32))
        rows = run(patches=patches[None].astype("f4"))["rows"][0]
        w = {k.removeprefix("resampler."): v.astype("f8") for k, v in weights.items()}

        def norm(a, name):
            z = (a-a.mean(-1, keepdims=True))/np.sqrt(a.var(-1, keepdims=True)+1e-6)
            return z*w[name+".weight"] + w[name+".bias"]

        def position(i):
            theta = np.outer(i, 10000.**(-np.arange(32)/32))
            return np.hstack((np.sin(theta), np.cos(theta)))

        pos = np.hstack((position(np.arange(15)%5), position(np.arange(15)//5)))
        values = norm(patches @ w["kv_proj.weight"].T, "ln_kv")
        inputs = norm(w["query"], "ln_q"), values+pos, values
        q, k, v = [a @ m.T+b for a, m, b in zip(inputs, np.split(w["attn.in_proj_weight"], 3),
                                                  np.split(w["attn.in_proj_bias"], 3))]
        scores = q @ k.T / np.sqrt(128)
        prob = np.exp(scores-scores.max(1, keepdims=True))
        out = (prob/prob.sum(1, keepdims=True)) @ v @ w["attn.out_proj.weight"].T + w["attn.out_proj.bias"]
        np.testing.assert_allclose(rows, norm(out, "ln_post") @ w["proj"], atol=2e-5, rtol=2e-5)

    def test_minicpm(self):
        for name in MINI:
            with self.subTest(name=name):
                checkpoint(self.folder, name)
                bos = name == MINI[0]
                write(self.folder, "tokenizer_config", dict(add_bos_token=bos, bos_token="<s>", eos_token="</s>"))
                path = self.command(name)
                picture = png(self.folder/(name+".png"), 64, 64)
                message = dict(role="user", content=[picture, dict(type="text", text="Hello")])
                with runtime(path, self.folder) as engine, engine.create_conversation() as talk:
                    prompt = talk.render_message_to_string(message)
                    self.assertIn("<image_id>0</image_id><|image_pad|>\nHello", prompt)
                    talk.send_message(message, max_output_tokens=1)
                    text = sum(len(engine.tokenize(x)) for x in prompt.split("<|image_pad|>"))
                    self.assertEqual(talk.token_count, text + 5*(64+2) + 2 + bos)

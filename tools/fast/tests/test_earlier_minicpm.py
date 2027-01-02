"""Small full checkpoints and the published headers of the earlier MiniCPM models."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, contract, metadata, minicpm_eye as eye, minicpm_graph as graph, minicpm_slices, pixtral, read_hf
from fast.container import Container
from fast.errors import Refused
from fast.graph import Model
from fast.model_command import add_model_command
from tests import picture_model, test_minicpm_pictures as mini
from tests.test_original import Folder
from tests.test_pictures import png
from tests.test_qwen_pictures import small

RELEASES = json.loads(Path(__file__).with_name("earlier_minicpm.json").read_text())
V46 = "v-4.6"
TEXT = """{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"""


def write(folder, name, data):
    (folder / (name+".json")).write_text(json.dumps(data))


def headers(folder, files):
    result = {}
    for key, (kind, shape, layers) in files["tensors"].items():
        for i in range(layers) if isinstance(layers, int) else layers or [0]:
            result[key.replace("#", str(i))] = (folder/"weights", kind, shape, 0)
    return result


def checkpoint(folder, model):
    files = deepcopy(RELEASES[model])
    config, image = files["config"], files["preprocessor_config"]
    base, data = small(folder)
    path = folder / "tokenizer.json"
    tokens = json.loads(path.read_text())
    vocab = tokens["model"]["vocab"]
    for i, word in zip((6, 4, 8, 9, 7, 10, 1, 2), (*eye.MARKS[:4], "<image_id>", "</image_id>", "<|im_start|>", "<|im_end|>")):
        token = tokens["added_tokens"][i]
        del vocab[token["content"]]
        token["content"], vocab[word] = word, i
    write(folder, "tokenizer", tokens)
    write(folder, "tokenizer_config", dict(eos_token="<|im_end|>", pad_token="<pad>"))
    write(folder, "processor_config", {})
    (folder/"chat_template.jinja").write_text(files.get("template", TEXT))
    config["vision_config"].update(hidden_size=32, intermediate_size=48, image_size=56, num_attention_heads=2,
                                   num_hidden_layers=3, patch_size=4)
    image.update(patch_size=4, scale_resolution=32)
    config.update(eos_token_id=2, bos_token_id=1)
    if model == V46:
        text = deepcopy(base["text_config"])
        for key in ("mrope_section", "mrope_interleaved"):
            text["rope_parameters"].pop(key, None)
        config.update(text_config=text, image_token_id=5, video_token_id=7, insert_layer_id=1)
        data = {k: v for k, v in data.items() if not k.startswith("model.visual.")}
        embed = data["model.language_model.embed_tokens.weight"][1]
    else:
        config["slice_config"].update(patch_size=4, scale_resolution=32)
        config.update(patch_size=4, hidden_size=128, intermediate_size=192, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_window_layers=2, vocab_size=len(vocab))
        if "head_dim" in config:
            config["head_dim"] = 32
        rng = np.random.default_rng(349)
        original = RELEASES[model]["config"]
        sizes = {original["vocab_size"]: len(vocab), original["hidden_size"]: 128,
                 original["intermediate_size"]: 192, original["num_key_value_heads"]*128: 64, 128: 32}
        data = {}
        for key, (_, _, shape, _) in headers(folder, files).items():
            if key.startswith("llm.") and ("layers" not in key or ".layers.0." in key or ".layers.1." in key):
                dims = tuple(sizes[n] for n in shape)
                x = rng.normal(1. if key.endswith("norm.weight") else 0., .06, dims)
                data[key] = "F32", x.astype("f4")
        embed = data["llm.model.embed_tokens.weight"][1]
        if model.startswith("o"):
            for name in ("apm.", "audio_projection_layer.", "tts."):
                data[name+"weight"] = "F32", np.zeros(2, "f4")
    write(folder, "config", config)
    write(folder, "preprocessor_config", image)
    write(folder, "generation_config", dict(eos_token_id=[2, 3]) if "generation_config" in files else {})
    weights = mini.random_eye(mini.settings(folder, ()))
    for key, x in weights.items():
        name = "model."+key if model == V46 else key.replace("vision_tower.", "vpm.")
        data[name] = "F32", x
    picture_model.save(folder, data)
    return weights, embed[[vocab[w] for w in eye.MARKS]]


class Earlier(Folder):
    def vision26(self, grid=()):
        # MiniCPM-V 2.6 uses the same SigLIP settings as MiniCPM-o 2.6.
        files = RELEASES["o-2.6"]
        outer = dict(files["config"], model_type="minicpmv")
        image = dict(files["preprocessor_config"], processor_class="MiniCPMVProcessor")
        del image["auto_map"]
        write(self.folder, "preprocessor_config", image)
        args = argparse.Namespace(automatic_cells=True, picture_cells=(196,), picture_grid=grid,
                                  picture_bits=8, picture_forms=frozenset())
        return eye.settings(self.folder, argparse.Namespace(hidden=3584), args, outer)

    def test_wide_strip(self):
        from ai_edge_litert.interpreter import Interpreter
        from fast import picture_graph
        from fast.graph import INT32

        c = self.vision26()
        g = Model().graph("serving_default")
        x = g.tensor([1, 64, 56*56*3])
        size = g.tensor([1, 2], INT32)
        axes = None, None, g.slice(size, [0, 1], [1, 1]), g.slice(size, [0, 0], [1, 1])
        pixels = minicpm_slices.raster(g, c, x, axes, 448, 448)
        picture_graph.signed(g, {"x": x, "size": size}, {"pixels": pixels})
        run = Interpreter(model_content=g.model.serialize(), num_threads=1).get_signature_runner()
        for width in (64, 37):
            cells = np.zeros((1, 64, 56*56*3), "f4")
            cells[0, :width:2], cells[0, 1:width:2] = -1, 1
            if width == 37:
                cells[0, :width, 2::3] = np.linspace(-1, 1, 56*56, dtype="f4")
            got = run(x=cells, size=np.array([[1, width]], "i4"))["pixels"]
            # Nearest pixel at each output center, with 56 pixels per cell.
            image = cells[0, :width].reshape(width, 56, 56, 3).swapaxes(0, 1).reshape(56, -1, 3)
            centers = lambda n: (2*np.arange(448)+1)*n//896
            np.testing.assert_array_equal(got[0], image[centers(56)[:, None], centers(width*56)])

    def test_rgb_overview(self):
        from ai_edge_litert.interpreter import Interpreter
        from fast import check_minicpm

        c = replace(self.vision26((2, 2)), unit=2, cells=4)
        rgb = np.random.default_rng(42).integers(256, size=(16, 16, 3), dtype="u1")
        rgb[:, :, 0] = 255*(np.arange(16) >= 8)
        rgb[:, :, 1] = rgb[:, :, 0].T

        # At half size, Pillow's bicubic kernel samples distances 1/4, 3/4, 5/4 and 7/4.
        # Renormalize at the ends, keep 22 fractional bits and write bytes after each pass.
        taps = np.zeros((8, 22))
        for i in range(8):
            taps[i, 2*i:2*i+8] = [-3, -9, 29, 111, 111, 29, -9, -3]
        taps = taps[:, 3:-3]
        taps = np.rint(taps / taps.sum(1, keepdims=True) * 2**22).astype("i8")

        def half(x):
            return ((np.tensordot(taps, x, axes=1) + 2**21) >> 22).clip(0, 255)

        expected = half(half(rgb.swapaxes(0, 1)).swapaxes(0, 1))

        g = Model().graph("serving_default")
        x = g.tensor([1, 16, 16, 3])
        with patch.object(minicpm_slices, "raster", return_value=x):
            with patch.object(minicpm_slices, "tiles", side_effect=StopIteration) as tiles, self.assertRaises(StopIteration):
                minicpm_slices.sliced(g, c, None, None, None, None)
        g.model.signature(g, {"x": x}, {"overview": tiles.call_args.args[1]})
        run = Interpreter(model_content=g.model.serialize(), num_threads=1).get_signature_runner()
        got = run(x=rgb[None].astype("f4")/127.5-1)["overview"][0]
        with self.subTest(path="graph"):
            np.testing.assert_allclose((got+1)*127.5, expected, atol=3e-5)
        with self.subTest(path="checker"):
            np.testing.assert_array_equal(check_minicpm.crops(c, rgb)[0], expected)

    def test_tensor_positions(self):
        from fast import check_minicpm

        c = self.vision26((1, 3))
        self.assertEqual(c.views[0], (18, 55))
        # torch.bucketize(arange(0, 1-1e-6, 1/torch.tensor(55)),
        #                 arange(1/70, 1, 1/70), right=True). Column 44 falls just below 56/70.
        expected = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 19, 20, 21, 22,
                    24, 25, 26, 27, 29, 30, 31, 33, 34, 35, 36, 38, 39, 40, 41, 43, 44, 45,
                    47, 48, 49, 50, 52, 53, 54, 55, 57, 58, 59, 61, 62, 63, 64, 66, 67, 68]

        class Table:
            def __getitem__(self, ids):
                self.ids = ids
                raise StopIteration

        table = Table()
        with self.assertRaises(StopIteration):
            graph.tower(Model().graph("view"), c, {eye.TABLE: table}, None, (18, 55))
        with self.subTest(path="graph"):
            np.testing.assert_array_equal(table.ids[0], expected)
        with self.subTest(path="checker"):
            np.testing.assert_array_equal(check_minicpm.position_ids(c, 18, 55)[0], expected)

    def test_float_positions(self):
        from fast import check_minicpm

        # CPU torch.bucketize on the two float32 arange calls of the SigLIP tower.
        expected = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 19, 20, 21, 22,
                    24, 25, 26, 27, 29, 30, 31, 33, 34, 35, 36, 38, 39, 40, 41, 43, 44, 45,
                    47, 48, 49, 50, 52, 53, 54, 56, 57, 58, 59, 61, 62, 63, 64, 66, 67, 68]
        checkpoint(self.folder, "v-4.5")
        c = replace(mini.settings(self.folder, ()), side=70)
        weights = mini.random_eye(c)

        class Table:
            def __getitem__(self, ids):
                self.ids = ids
                raise StopIteration

        # Inspect the actual lookup in both paths before any attention layers run.
        table = weights[eye.TABLE] = Table()
        for h, w in ((18, 55), (55, 18)):
            rgb = np.zeros((h*c.unit, w*c.unit, 3), "u1")
            for build, args in ((graph.tower, (Model().graph("view"), c, weights, None, (h, w))),
                                (check_minicpm.reference, (c, weights, rgb))):
                with self.subTest(shape=(h, w), path=build.__name__):
                    with self.assertRaises(StopIteration):
                        build(*args)
                    ids = table.ids.reshape(h, w)
                    if w == 55:
                        np.testing.assert_array_equal(ids[0], expected)
                    else:
                        np.testing.assert_array_equal(ids[:, 0], np.multiply(expected, 70))

    def test_window_positions(self):
        from fast import check_minicpm

        _, marks = checkpoint(self.folder, V46)
        c = replace(mini.settings(self.folder, (7,)), side=28)
        self.assertEqual(check_minicpm.position_ids(c, 4, 28)[0, 19], 18)
        mini.Graphs.checked(self, c, mini.random_eye(c), marks)

    def test_later_audio(self):
        from fast import pictures
        from tests.test_mixed import Parts

        vision = dict(model_type="minicpmv4_7_vision", hidden_size=32, intermediate_size=48,
                      image_size=56, num_attention_heads=2, num_hidden_layers=3, patch_size=4)
        Parts.write(self, "minicpmo", "qwen3_5_moe_text", version="5.5", vision_config=vision,
                    downsample_mode="16x", insert_layer_id=1)
        text, _, decoder = read_hf.read_settings(self.folder)
        self.assertEqual(read_hf.read_model(self.folder).config, decoder)
        media = pictures.Pictures(self.folder)
        args = argparse.Namespace(picture_cells=(4,), picture_grid=(2, 2), picture_bits=8, picture_forms=frozenset())
        media.configure(text, decoder, args)
        c = media.config
        self.assertEqual((c.queries, c.insert, c.grid), (0, 1, (2, 2)))
        self.assertEqual(c.short("vpm.embeddings.position_embedding.weight"), eye.TABLE)
        self.assertEqual(c.short("resampler.mlp.0.pre_norm.bias"), eye.LAST+"pre_norm.bias")
        mini.Graphs.checked(self, c, mini.random_eye(c), np.zeros((5, c.text), "f4"))

    def test_decoder(self):
        for model in ("v-4.5", "o-4.5", "o-2.6"):
            files = RELEASES[model]
            config = dict(files["config"])
            del config["version"]
            kind = "qwen2" if model == "o-2.6" else "qwen3"
            for outer in (config, dict(config, text_model_type=kind)):
                write(self.folder, "config", outer)
                self.assertEqual(read_hf.read_settings(self.folder)[0]["model_type"], kind)
                self.assertEqual(check_checkpoint.decoder(outer)["model_type"], kind)
            bad = dict(files["config"], text_model_type="qwen3_5_text")
            write(self.folder, "config", bad)
            self.assertRaises(Refused, read_hf.read_settings, self.folder)
            self.assertRaises(Refused, check_checkpoint.decoder, bad)
            write(self.folder, "config", config)
            tensors = headers(self.folder, files)
            key = "q_proj.bias" if kind == "qwen3" else "q_norm.weight"
            tensors["llm.model.layers.0.self_attn."+key] = (self.folder/"weights", "F32", [128], 0)
            with patch.object(read_hf, "read_tensors", return_value=tensors):
                self.assertRaisesRegex(Refused, "attention", read_hf.read_model, self.folder)
                self.assertRaisesRegex(Refused, "attention", check_checkpoint.tensors_of, self.folder)

    def test_history(self):
        from fast import chat_template, pictures

        checkpoint(self.folder, V46)
        media = pictures.Pictures(self.folder)
        media.config = mini.settings(self.folder, ())
        chat = metadata.describe(self.folder, read_hf.read_settings(self.folder)[2], media=media)[2]
        text = lambda value: dict(type="text", text=value)
        image = dict(type="image")
        messages = [dict(role="system", content=[text("A"), text("B")]),
                    dict(role="user", content=[image, text("C")]),
                    dict(role="assistant", content=[text("D"), text("E"), image]),
                    dict(role="user", content=[image, text("F")])]
        for think in (True, False):
            args = dict(add_generation_prompt=True, enable_thinking=think)
            wanted = chat_template.render(RELEASES[V46]["template"], messages, **args)
            start, *parts = wanted.split("<|image_pad|>")
            self.assertEqual(len(parts), 3)
            wanted = start + "".join(f"<image_id>{i}</image_id><|image_pad|>{part}" for i, part in enumerate(parts))
            self.assertEqual(chat_template.render(chat.template, messages, **args), wanted)

    def test_thinking(self):
        from fast.chat_template import parts, render, USER

        for model in ("o-4.5", "v-4.5"):
            checkpoint(self.folder, model)
            template = TEXT + "{% if enable_thinking is not defined or enable_thinking %}think{% endif %}"
            for default in (False, True):
                write(self.folder, "generation_config", dict(chat_template_kwargs=dict(enable_thinking=default)))
                chat = metadata.describe(self.folder, read_hf.read_settings(self.folder)[2], template)[2]
                for args in ({}, dict(enable_thinking=True), dict(enable_thinking=False)):
                    prompt = render(chat.template, parts([USER]), add_generation_prompt=True, **args)
                    self.assertEqual(prompt.endswith("think"), args.get("enable_thinking", default))

    def test_defaults(self):
        checkpoint(self.folder, V46)
        c = mini.settings(self.folder, ())
        outer = json.loads((self.folder/"config.json").read_text())
        del outer["text_config"]["model_type"]
        outer.update(auto_map={"AutoModelForImageTextToText": "modeling_minicpmv4_6.MiniCPMV4_6ForConditionalGeneration"})
        write(self.folder, "config", outer)
        image = json.loads((self.folder/"preprocessor_config.json").read_text())
        write(self.folder, "preprocessor_config", dict(image, slice_mode=False))
        self.assertEqual(check_checkpoint.decoder(outer)["model_type"], "qwen3_5_text")
        self.assertEqual(mini.settings(self.folder, ()), c)
        self.assertRaisesRegex(Refused, "slice_mode", mini.settings, self.folder, (), grid=(2, 2))
        write(self.folder, "config", dict(outer, downsample_mode="4x"))
        self.assertRaisesRegex(Refused, "downsample_mode", mini.settings, self.folder, ())
        write(self.folder, "preprocessor_config", dict(image, downsample_mode="4x"))
        self.assertEqual(mini.settings(self.folder, ()).factor, 2)
        checkpoint(self.folder, "o-4.5")
        c = mini.settings(self.folder, ())
        outer = json.loads((self.folder/"config.json").read_text())
        write(self.folder, "config", dict(outer, slice_config=None))
        self.assertEqual(mini.settings(self.folder, ()), c)

    def test_front_with_thought_history(self):
        from fast import chat_template, picture_chat, pictures
        from fast.template_wrappers import FORGET, FRONT

        media = pictures.Pictures(self.folder)
        media.config = None
        chat = chat_template.Chat(TEXT, {}, front=FRONT)
        chat.template = chat.template.replace(FRONT, chat.with_lines(FORGET))
        self.assertNotIn(FRONT, chat.template)
        picture_chat.adapt(media, chat, "<image>")
        self.assertIn(FORGET, chat.template)
        prompt = chat_template.render(chat.template, [dict(role="user", content=[dict(type="image"), dict(type="text", text="Hello")])])
        self.assertIn("<|image_pad|>Hello", prompt)

    def test_published(self):
        for name, files in RELEASES.items():
            with self.subTest(model=name):
                for key in ("config", "preprocessor_config"):
                    write(self.folder, key, files[key])
                args = argparse.Namespace(automatic_cells=True, picture_cells=(196,))
                self.assertEqual(eye.budgets(args, files["config"], self.folder), (64,))
                tensors = headers(self.folder, files)
                with patch.object(read_hf, "read_tensors", return_value=tensors):
                    decoder = read_hf.read_model(self.folder)
                text = check_checkpoint.decoder(files["config"])
                self.assertEqual(decoder.config.hidden, text["hidden_size"])
                self.assertEqual(text["model_type"], read_hf.read_settings(self.folder)[0]["model_type"])
                c = mini.settings(self.folder, (), grid=(3, 2))
                pixtral.Weights(c, tensors)
                self.assertFalse(c.canvas)
                self.assertEqual(c.views[0], (10, 7) if name == V46 else (39, 26))
                self.assertEqual(c.tokens, 470 if name == V46 else 464)
                self.assertEqual(c.layers, 27)
                self.check_sizes(c)

    def check_sizes(self, c):
        constants = (eye.TABLE, "resampler.query", "resampler.attn.in_proj_weight")
        weights = {k: np.zeros(shape, "f4") for k, shape in c.shapes() if len(shape) == 1 or k in constants}
        model = Model()
        g = graph.one_size(model.graph("serving_default"), c, weights, np.zeros((5, c.text), "f4"))
        self.assertTrue(all(len(s) <= 4 for s in g.shapes))
        outputs = (g.shapes[i] for op in g.sub.operators for i in op.outputs)
        self.assertLessEqual(max(map(contract.batch_width, outputs)), contract.WIDEST//2)
        self.assertLessEqual(graph.statistics(model.schema)[0]["largest_bytes"], 256 << 20)

    def test_graphs(self):
        for model in RELEASES:
            weights, marks = checkpoint(self.folder, model)
            for grid in ((1, 1), (2, 2), (3, 2)):
                with self.subTest(model=model, grid=grid):
                    c = mini.settings(self.folder, (), grid=grid, bits=8 if grid != (2, 2) else 16)
                    result = mini.Graphs.checked(self, c, weights, marks)
                    self.assertLess(result[0]["unexplained"], 1e-5)
            if model == V46:
                for mode in ("4x", "16x"):
                    mini.Graphs.checked(self, mini.settings(self.folder, (), mode=mode), weights, marks)

    def test_multiple_heads(self):
        from fast import textures

        checkpoint(self.folder, "o-4.5")
        c = replace(mini.settings(self.folder, (4, 9), grid=(2, 3)), text=256)
        weights = mini.random_eye(c)
        marks = np.random.default_rng(42).normal(size=(5, c.text)).astype("f4")
        # A group can end between the two heads of one slice.
        with patch.object(textures, "LIMIT", 110):
            results = mini.Graphs.checked(self, c, weights, marks)
        self.assertEqual(len(results), 2)

    def test_commands(self):
        parser = argparse.ArgumentParser()
        add_model_command(parser.add_subparsers())
        for model in RELEASES:
            checkpoint(self.folder, model)
            for pictures in (True, False):
                with self.subTest(model=model, pictures=pictures):
                    dest = self.folder / f"{model}-{pictures}.litertlm"
                    words = ["model", str(self.folder), str(dest), "--bits", "8", "--threads", "1",
                             "--context", "512", "--prompt-lengths", "64", "--path", "cpu", "--no-gpu"]
                    if pictures:
                        words += ["--pictures", "--picture-grid", "2x2"]
                    args = parser.parse_args(words)
                    with redirect_stdout(StringIO()) as log:
                        status = args.run(args)
                    self.assertEqual(status, 0, log.getvalue())
                    box = Container(dest)
                    section = next(s for s in box.sections if s.kind == "LlmMetadataProto")
                    meta = metadata.LlmMetadata.FromString(bytes(box.data(section)))
                    stops = [i for stop in meta.stop_tokens for i in stop.token_ids.ids]
                    self.assertEqual(stops, [2] if model == "o-2.6" else [2, 3])
                    if pictures:
                        self.assertIn("stretch", log.getvalue())
                        self.picture(dest, model)
                    if model.startswith("o"):
                        self.assertIn("Sound and speech are left out", log.getvalue())

    def picture(self, dest, model):
        import litert_lm as lm

        cpu = lm.Backend.CPU(thread_count=1)
        with lm.Engine(str(dest), backend=cpu, vision_backend=cpu, max_num_images=1, cache_dir=str(self.folder)) as engine:
            with engine.create_conversation() as talk:
                message = dict(role="user", content=[png(self.folder/"sample.png", 64, 64), dict(type="text", text="Hello")])
                prompt = talk.render_message_to_string(message)
                self.assertIn("<image_id>0</image_id><|image_pad|>\nHello", prompt)
                if model == V46:
                    self.assertTrue(prompt.endswith("<think>\n\n</think>\n\n"))
                text = sum(len(engine.tokenize(x)) for x in prompt.split("<|image_pad|>"))
                talk.send_message(message, max_output_tokens=1)
                # Overview, four slices, opening and closing marks, one row break and a reply.
                self.assertEqual(talk.token_count, text + 5*((4 if model == V46 else 64)+2) + 2)

    def test_faults(self):
        weights, marks = checkpoint(self.folder, "v-4.5")
        c = mini.settings(self.folder, (), grid=(2, 2))
        tiles, matrix = minicpm_slices.tiles, graph.matrix

        def exchanged(g, pixels, rows, cols, size):
            x = tiles(g, pixels, rows, cols, size)
            if rows > 1:
                order = np.arange(g.shapes[x][1]).reshape(4, -1)[[0, 2, 1, 3]]
                x = g.gather(x, g.integers(order.ravel()), 1)
            return x

        def transposed(c, weights, name):
            return weights[name] if name == "resampler.proj" else matrix(c, weights, name)

        for module, name, wrong in ((minicpm_slices, "tiles", exchanged), (graph, "matrix", transposed)):
            with self.subTest(fault=name), patch.object(module, name, wrong), self.assertRaisesRegex(Refused, "encoder"):
                mini.Graphs.checked(self, c, weights, marks)

        ids = dict(metadata.Tokenizer(self.folder, read_hf.read_settings(self.folder)[2].vocab).ids)
        del ids["</slice>"]
        with self.assertRaisesRegex(Refused, "slice_end_id"):
            c.token_ids(argparse.Namespace(ids=ids))
        image = json.loads((self.folder/"preprocessor_config.json").read_text())
        # The published mean and deviation are equal. Use distinct values to expose a swap.
        image.update(norm_mean=[.2, .3, .4], norm_std=[.5]*3)
        image["norm_mean"], image["norm_std"] = image["norm_std"], image["norm_mean"]
        write(self.folder, "preprocessor_config", image)
        self.assertRaisesRegex(Refused, "norm_std", mini.settings, self.folder, ())

    def test_settings(self):
        checkpoint(self.folder, "o-4.5")
        original = json.loads((self.folder/"config.json").read_text())
        for change in (dict(version="4.6"), dict(version=None), dict(text_model_type="qwen2"),
                       dict(auto_map={"AutoModel": "other.Model"}), dict(scale_embeddings=3)):
            write(self.folder, "config", original | change)
            self.assertRaises(Refused, read_hf.read_settings, self.folder)
        for change in (dict(query_num=32), dict(vision_config=original["vision_config"] | dict(scale=3)),
                       dict(init_vision=False), dict(patch_size=8)):
            write(self.folder, "config", original | change)
            self.assertRaises(Refused, mini.settings, self.folder, ())
        del original["drop_vision_last_layer"]
        write(self.folder, "config", original)
        self.assertEqual(mini.settings(self.folder, ()).layers, 2)
        checkpoint(self.folder, V46)
        original = json.loads((self.folder/"config.json").read_text())
        write(self.folder, "config", original | dict(drop_vision_last_layer=True))
        self.assertEqual(mini.settings(self.folder, ()).layers, 3)

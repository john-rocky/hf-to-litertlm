"""Small InternVL checkpoints in both spellings, using the same random weights."""
import importlib.util
import json
import math
import unittest
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_docling, docling_graph as graph, internvl_eye as eye, metadata, model, pixtral, read_hf
from fast.container import Container
from fast.errors import Refused, Unusable
from tests.picture_model import checkpoint as byte_model, save
from tests.test_docling_pictures import marked_page, read, run_page, runtime
from tests.test_original import BASE, OWN, TYPES, Folder, tensors


TEMPLATE = """{% for message in messages %}{{'<|im_start|>' + message['role'] + '
'}}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' %}{{ '<IMG_CONTEXT>
' }}{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}{{'<|im_end|>
'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant
' }}{% endif %}"""


def tower():
    rng = np.random.default_rng(42)
    w = {}

    def array(*shape):
        return rng.normal(0, .7/math.sqrt(math.prod(shape[1:])), shape).astype("f4")

    def both(key, *shape):
        w[key+".weight"] = 1 + .1*array(*shape) if len(shape) == 1 else array(*shape)
        w[key+".bias"] = .1*array(shape[0])

    both("vision_model.embeddings.patch_embedding", 32, 3, 4, 4)
    w["vision_model.embeddings.class_embedding"] = array(1, 1, 32)
    w["vision_model.embeddings.position_embedding"] = .1*array(1, 65, 32)
    for i in range(2):
        layer = f"vision_model.encoder.layers.{i}."
        for k in ("1", "2"):
            both(layer+"norm"+k, 32)
            w[layer+"ls"+k] = rng.uniform(.1, .9, 32).astype("f4")
        both(layer+"attn.qkv", 96, 32)
        both(layer+"attn.proj", 32, 32)
        both(layer+"mlp.fc1", 48, 32)
        both(layer+"mlp.fc2", 32, 48)
    both("mlp1.0", 128)
    both("mlp1.1", 64, 128)
    both("mlp1.3", 64, 64)
    return w


def separate(weights):
    for name, value in weights.items():
        for old, new in (("vision_model.", "vision_tower."), ("class_embedding", "cls_token"),
                         ("patch_embedding.", "patch_embeddings.projection."), ("position_embedding", "position_embeddings"),
                         ("layers.", "layer."), ("norm1.", "layernorm_before."), ("norm2.", "layernorm_after."),
                         ("ls1", "lambda_1"), ("ls2", "lambda_2"), ("attn.proj.", "attention.projection_layer."),
                         ("mlp1.0.", "multi_modal_projector.layer_norm."), ("mlp1.1.", "multi_modal_projector.linear_1."),
                         ("mlp1.3.", "multi_modal_projector.linear_2.")):
            name = name.replace(old, new)
        if "attn.qkv" in name:
            for k, block in zip("qkv", np.split(value, 3)):
                yield name.replace("attn.qkv", f"attention.{k}_proj"), block
        else:
            yield name, value


def checkpoint(folder, joined, kind="qwen3", template="internvl2_5"):
    names = dict(image_token="<IMG_CONTEXT>", image_break_token="<img>", image_end_token="</img>")
    byte_model(folder, processor=names, template=TEMPLATE, static=False)
    tokens = read(folder, "tokenizer")
    vocab = tokens["model"]["vocab"]
    for word in ("<|im_start|>", "<|im_end|>"):
        tokens["added_tokens"].append(tokens["added_tokens"][0] | dict(id=len(vocab), content=word))
        vocab[word] = len(vocab)
    (folder/"tokenizer.json").write_text(json.dumps(tokens))
    (folder/"tokenizer_config.json").write_text(json.dumps(dict(bos_token="<s>", eos_token="<|im_end|>")))
    text = BASE | OWN.get(kind, {}) | dict(model_type=kind, architectures=[TYPES[kind].name],
                                         vocab_size=len(vocab), eos_token_id=vocab["<|im_end|>"])
    if kind == "qwen2":
        text["rope_scaling"] = dict(rope_type="dynamic", type="dynamic", factor=2.)
    vision = dict(hidden_size=32, intermediate_size=48, num_attention_heads=2, num_hidden_layers=2,
                  hidden_act="gelu", layer_norm_eps=1e-6, norm_type="layer_norm")
    if joined:
        vision.update(model_type="intern_vit_6b", image_size=32, patch_size=4, qkv_bias=True, qk_normalization=False)
        outer = dict(model_type="internvl_chat", architectures=["InternVLChatModel"], llm_config=text,
                     template=template, ps_version="v2", use_thumbnail=True, max_dynamic_patch=12)
        (folder/"chat_template.jinja").unlink()
    else:
        vision.update(model_type="internvl_vision", image_size=[32, 32], patch_size=[4, 4], attention_bias=True)
        outer = dict(model_type="internvl", architectures=["InternVLForConditionalGeneration"], text_config=text,
                     image_token_id=5, image_seq_length=16)
    outer.update(vision_config=vision, downsample_ratio=.5)
    (folder/"config.json").write_text(json.dumps(outer))
    (folder/"processor_config.json").write_text(json.dumps(dict(processor_class="InternVLProcessor", image_seq_length=16)))
    (folder/"preprocessor_config.json").write_text(json.dumps(dict(size=dict(width=32, height=32), max_patches=12)))
    rng = np.random.default_rng(358)
    data = {"language_model."+k: v for k, v in tensors(kind).items()}
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        data["language_model."+name] = rng.normal(0, .06, (len(vocab), 64)).astype("f4")
    w = tower()
    data.update(w if joined else separate(w))
    save(folder, {k: ("F32", v) for k, v in data.items()})
    return w


def settings(folder, context=1024, **options):
    a = Namespace(automatic_cells=True, picture_bits=8, picture_forms=frozenset(), **options)
    return eye.settings(folder, read_hf.read_settings(folder, context)[2], a, read(folder, "config"))


def command(folder, name, *options):
    parser = ArgumentParser()
    model.add_model_command(parser.add_subparsers())
    path = folder / (name+".litertlm")
    args = parser.parse_args(["model", str(folder), str(path), *options, "--bits", "8", "--threads", "1",
                              "--path", "cpu", "--no-gpu", "--context", "1024", "--prompt-lengths", "64,8"])
    with redirect_stdout(StringIO()) as log:
        status = args.run(args)
    if status != 0:
        raise AssertionError(log.getvalue())
    return path, log.getvalue()


def plain(rgb, w):
    """InternVisionModel and extract_feature on one view with the original packed qkv."""
    def linear(x, key):
        return x @ w[key+".weight"].T + w[key+".bias"]

    def norm(x, key, eps=1e-6):
        return (x-x.mean(-1, keepdims=True))/np.sqrt(x.var(-1, keepdims=True)+eps)*w[key+".weight"] + w[key+".bias"]

    def gelu(y):
        return .5*y*(1+np.vectorize(math.erf)(y/np.sqrt(2)))

    x = (rgb/255. - [.485, .456, .406])/[.229, .224, .225]
    prefix = "vision_model.embeddings."
    x = np.einsum("risjc,dcij->rsd", x.reshape(8, 4, 8, 4, 3), w[prefix+"patch_embedding.weight"])
    x = x.reshape(1, 64, 32) + w[prefix+"patch_embedding.bias"]
    x = np.concatenate((w[prefix+"class_embedding"], x), 1) + w[prefix+"position_embedding"]
    for i in range(2):
        layer = f"vision_model.encoder.layers.{i}."
        qkv = linear(norm(x, layer+"norm1"), layer+"attn.qkv")
        q, k, v = qkv.reshape(1, 65, 3, 2, 16).transpose(2, 0, 3, 1, 4)
        scores = (q/4) @ k.swapaxes(-2, -1)
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        out = (prob/prob.sum(-1, keepdims=True)) @ v
        x = x + linear(out.transpose(0, 2, 1, 3).reshape(x.shape), layer+"attn.proj")*w[layer+"ls1"]
        out = gelu(linear(norm(x, layer+"norm2"), layer+"mlp.fc1"))
        x = x + linear(out, layer+"mlp.fc2")*w[layer+"ls2"]
    x = x[:, 1:].reshape(1, 8, 8, 32)
    x = x.reshape(1, 8, 4, 64).transpose(0, 2, 1, 3)
    x = x.reshape(1, 4, 4, 128).transpose(0, 2, 1, 3)
    x = norm(x.reshape(16, 128), "mlp1.0", 1e-5)
    return linear(gelu(linear(x, "mlp1.1")), "mlp1.3")


def dynamic_preprocess(picture, size):
    """The example of the makers: the nearest grid, its tiles and the overview, each resized from the picture."""
    width, height = picture.size
    ratios = {(i, j) for n in range(1, 13) for i in range(1, n+1) for j in range(1, n+1) if i*j <= 12}
    distance = math.inf
    for i, j in sorted(ratios, key=math.prod):
        gap = abs(width/height-i/j)
        if gap < distance or gap == distance and width*height > .5*size*size*i*j:
            distance, cols, rows = gap, i, j

    image, whole = (np.asarray(picture.resize(shape, 3)) for shape in ((cols*size, rows*size), (size, size)))
    views = [image[y:y+size, x:x+size] for y in range(0, rows*size, size) for x in range(0, cols*size, size)]
    if len(views) > 1:
        views.append(whole)
    return (rows, cols), views


class InternVL(Folder):
    def test_internlm2_chat(self):
        from fast import pictures
        from fast.chat_template import render
        from tests import internlm_model

        internlm_model.checkpoint(self.folder, "intern-vl2")
        media = pictures.Pictures(self.folder)
        media.config, media.document, media.context, media.info = settings(self.folder, 256), True, 256, {}
        sections, _, _ = metadata.describe(self.folder, read_hf.read_settings(self.folder, 256)[2], media=media)
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        # InternVL2's internlm2-chat preset supplies the system turn. chat adds "<image>\n" before the question.
        system = "你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。"
        user = dict(role="user", content=[dict(type="image"), dict(type="text", text="Hello")])
        for messages, intro in (([user], system), ([dict(role="system", content="S"), user], "S")):
            prompt = render(meta.jinja_prompt_template, messages, add_generation_prompt=True)
            self.assertEqual(meta.start_token.token_str + prompt,
                             f"<s><|im_start|>system\n{intro}<|im_end|><|im_start|>user\n"
                             "<|image_pad|>\nHello<|im_end|><|im_start|>assistant\n")

    def test_grid_room(self):
        from tests import makers

        # Six tiles and the thumbnail take 7*256 rows, plus <img>, </img> and 32 for the question. The last prompt call fills 128 places.
        folder = makers.folders()["intern-vl2"]
        for context, grid in ((1792, (2, 1)), (1800, (2, 1)), (1916, (2, 1)), (1920, (3, 2))):
            with self.subTest(context=context):
                self.assertEqual(settings(folder, context).grid, grid)

    def test_decoder_generation(self):
        from tests import internlm_model, makers

        # Without generation_config.json, Transformers takes generation settings from the decoder.
        internlm_model.tokenizer(self.folder, makers.folders()["intern-vl2"], template=False)
        (self.folder/"generation_config.json").unlink()
        outer = read(makers.folders()["intern-vl25"], "config")
        outer["llm_config"].update(suppress_tokens=[100], do_sample=True, top_k=9, temperature=.5, top_p=.75,
                                   repetition_penalty=1.2, no_repeat_ngram_size=3)
        (self.folder/"config.json").write_text(json.dumps(outer))
        config = read_hf.read_settings(self.folder, 1024)[2]
        sections, notes, _ = metadata.describe(self.folder, config)
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertEqual(list(meta.suppress_tokens.ids), [100])
        s = meta.sampler_params
        self.assertEqual((s.k, s.temperature, s.p), (9, .5, .75))
        warning, = [line for line in notes if "repetition_penalty" in line or "no_repeat_ngram_size" in line]
        self.assertIn("repetition_penalty = 1.2", warning)
        self.assertIn("no_repeat_ngram_size = 3", warning)
        (self.folder/"generation_config.json").write_text('{"suppress_tokens": [99]}')
        sections, notes, _ = metadata.describe(self.folder, config)
        self.assertEqual(list(metadata.LlmMetadata.FromString(sections[0][2]).suppress_tokens.ids), [99])
        self.assertNotIn("repetition_penalty", " ".join(notes))

    def test_missing_weights(self):
        from tests import makers

        # InternVL2-2B uses InternVisionModel and the mlp1 projector.
        with self.assertRaisesRegex(Refused, "InternVL checkpoint lacks mlp1"):
            pixtral.Weights(settings(makers.folders()["intern-vl2"]), {})

    def test_command(self):
        sections = []
        for joined in (True, False):
            with self.subTest(joined=joined):
                checkpoint(self.folder, joined)
                path, log = command(self.folder, str(joined), "--pictures")
                self.assertIn("3x2 fixed grid, 112 cells per picture", log)
                box = Container(path)
                values = []
                for s in box.sections:
                    data = box.data(s)
                    if s.kind == "LlmMetadataProto":
                        meta = metadata.LlmMetadata.FromString(data)
                        meta.ClearField("jinja_prompt_template")
                        data = meta.SerializeToString()
                    values.append((s.kind, s.model_type, data))
                sections.append(values)
                self.check_runtime(path, joined)
        if len(sections) == 2:
            self.assertEqual(sections[0], sections[1])

    def check_runtime(self, path, joined):
        import litert_lm as lm
        from tests.test_pictures import png

        c = settings(self.folder)
        c = replace(c, page=tuple([6]+[5]*112+[4]))
        picture = png(self.folder/"sample.png", c.image[1], c.image[0])
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), runtime(path, self.folder) as engine:
            prompt, count, length, rows, _ = run_page(engine, picture, c)
        self.assertIn("<|im_start|>user\n<|image_pad|>\n<doclang>", prompt)
        self.assertEqual(prompt.startswith("<|im_start|>system\n你是书生·万象"), joined)
        self.assertEqual(count, length+1)
        table = read_hf.read_model(self.folder).weights["embed"]
        np.testing.assert_array_equal(rows[[0, -1]], [table.rows(i, 1)[0] for i in (6, 4)])
        self.assertTrue(rows[1:-1].any())

    def test_text(self):
        for kind in ("llama", "qwen2", "qwen3", "qwen3_moe"):
            for joined in (True, False):
                with self.subTest(kind=kind, joined=joined):
                    checkpoint(self.folder, joined, kind, "Hermes-2")
                    self.assertEqual(read_hf.read_model(self.folder).config, check_checkpoint.original(self.folder, 4096).config)
                    if kind == "qwen2":
                        command(self.folder, "text"+str(joined))

    def test_cells(self):
        from ai_edge_litert.interpreter import Interpreter

        for joined in (True, False):
            w = checkpoint(self.folder, joined)
            c, marks, _ = marked_page(self.folder, settings(self.folder, picture_grid=(1, 1)))
            weights = pixtral.Weights(c, read_hf.read_tensors(self.folder))
            self.assertEqual((c.views, c.slots), (1, 18))
            rgb = np.random.default_rng(358).integers(256, size=(32, 32, 3), dtype="u1")
            expected = plain(rgb, w)
            np.testing.assert_allclose(check_docling.reference(c, weights, rgb)[0], expected, atol=1e-7)
            packed = graph.encoder(replace(c, bits=16), weights, marks)
            run = Interpreter(model_content=b"".join(packed.graph()), num_threads=1).get_signature_runner()
            rows = run(images=rgb[None].astype("f4")/255)["features"][0]
            np.testing.assert_array_equal(rows[[0, -1]], [marks[6], marks[4]])
            np.testing.assert_allclose(rows[1:-1], expected, atol=.002)

    def test_faults(self):
        from fast.graph import Graph

        checkpoint(self.folder, False)
        c, marks, expected = marked_page(self.folder, settings(self.folder))
        weights = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        table = read_hf.read_model(self.folder).weights["embed"]
        path = self.folder/"encoder"

        def verify(source=weights):
            path.write_bytes(b"".join(graph.encoder(c, source, marks).graph()))
            return check_docling.verify(c, weights, expected, table, [path], 1)

        self.assertLess(verify()[0]["unexplained"], 1e-5)
        shuffle, tiles, original = graph.shuffle, graph.tiles, Graph.slice

        def exchanged(g, c, x):
            y = shuffle(g, c, x)
            square = g.reshape(y, [c.views, 4, 4, 128])
            return g.reshape(g.transpose(square, [0, 2, 1, 3]), g.shapes[y])

        def kept(g, x, start, shape, *args, **kwargs):
            if start == [0, 0, 1, 0] and shape == [1, c.views, 64, 32]:
                start = [0]*4
            return original(g, x, start, shape, *args, **kwargs)

        with patch.object(graph, "shuffle", exchanged), self.assertRaisesRegex(Refused, "unexplained"):
            verify()
        with patch.object(Graph, "slice", kept), self.assertRaisesRegex(Refused, "unexplained"):
            verify()
        for order in ([1, 0, 2, 3, 4, 5, 6], [6, 0, 1, 2, 3, 4, 5]):
            def wrong(g, c, x):
                return g.gather(tiles(g, c, x), g.integers(order), 0)

            with patch.object(graph, "tiles", wrong), self.assertRaisesRegex(Refused, "unexplained"):
                verify()
        for key in ("ls1", "ls2"):
            wrong_weights = {name: weights[name] for name in weights.entries}
            wrong_weights[eye.EYE+"encoder.layers.0."+key] = np.ones(32, "f4")
            with self.assertRaisesRegex(Refused, "unexplained"):
                verify(wrong_weights)

    @unittest.skipIf(importlib.util.find_spec("PIL") is None, "needs Pillow")
    def test_tiles(self):
        from PIL import Image

        from fast.graph import Model
        from ai_edge_litert.interpreter import Interpreter

        checkpoint(self.folder, True)
        rng = np.random.default_rng(42)
        for h, w in ((29, 29), (129, 55), (73, 123)):
            rgb = rng.integers(256, size=(h, w, 3), dtype="u1")
            picture = Image.fromarray(rgb)
            grid, want = dynamic_preprocess(picture, 32)
            self.assertEqual(eye.grid_for(w, h, 32), grid)
            c = settings(self.folder, picture_grid=grid, picture_mode="prepared")
            canvas = np.asarray(eye.prepare_picture(picture, grid, 32))
            np.testing.assert_array_equal(list(check_docling.crops(c, canvas)), want)
            g = Model().graph("serving_default")
            x = g.tensor([1, *c.image, 3], name="images")
            y = graph.tiles(g, c, x)
            g.model.signature(g, {"images": x}, {"tiles": y})
            run = Interpreter(model_content=bytes(g.model.serialize()), num_threads=1).get_signature_runner()
            got = run(images=canvas[None].astype("f4")/255)["tiles"]
            np.testing.assert_array_equal(np.rint(got*255), want)

    def test_unused_vision_settings(self):
        from fast.library_names import REMARKS

        checkpoint(self.folder, False)
        base = settings(self.folder)
        config = read(self.folder, "config")
        vision = config["vision_config"]
        vision.update(dict.fromkeys(REMARKS - {"architectures"}, "other"))
        vision.update(dict.fromkeys(eye.UNREAD.split(), 7))
        for enabled in (False, True):
            vision.update(use_moe=enabled)
            (self.folder / "config.json").write_text(json.dumps(config))
            if enabled:
                with self.assertRaisesRegex(Refused, "use_moe"):
                    settings(self.folder)
            else:
                self.assertEqual(settings(self.folder), base)

    def test_limits(self):
        checkpoint(self.folder, True)
        self.assertEqual(eye.grid_for(1240, 1754, limit=6), (3, 2))
        self.assertLess(settings(self.folder, context=64).views*16+2, 64)
        with self.assertRaises(Unusable):
            settings(self.folder, picture_grid=(4, 4))
        outer = read(self.folder, "config")
        for key, value in (("ps_version", "v1"), ("select_layer", -2), ("downsample_ratio", .25)):
            (self.folder/"config.json").write_text(json.dumps(outer | {key: value}))
            with self.assertRaisesRegex(Refused, key):
                settings(self.folder)
        for key, value in (("norm_type", "rms_norm"), ("qk_normalization", True), ("other_gain", .5)):
            changed = outer | dict(vision_config=outer["vision_config"] | {key: value})
            (self.folder/"config.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(Refused, key):
                settings(self.folder)
        checkpoint(self.folder, False)
        inner = read(self.folder, "config")
        for name in ("InternVisionModel", "InternVLVisionModel"):  # the library and the published files of the same form
            (self.folder/"config.json").write_text(json.dumps(inner | dict(vision_config=inner["vision_config"] | dict(architectures=[name]))))
            settings(self.folder)
        outer["llm_config"]["model_type"] = "mistral"
        (self.folder/"config.json").write_text(json.dumps(outer))
        with self.assertRaisesRegex(Refused, "mistral"):
            read_hf.read_settings(self.folder)

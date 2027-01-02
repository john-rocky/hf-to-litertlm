"""One stretched page, a Qwen2 decoder and the two GOT-OCR tasks."""
import json
import math
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_ocr, metadata, ocr_eye, ocr_graph, pixtral, read_hf
from fast.container import Container
from fast.errors import Refused, Unusable
from tests.original_settings import BASE
from tests.picture_model import save
from tests.test_docling_pictures import command, read, runtime
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import Folder, run_model, tensors
from tests.test_pictures import png

# Each row holds the original BF16 name, the Transformers converter's
# spelling, the original shape and the layer indices that share the shape.
SOURCE = json.loads(Path(__file__).with_name("got_ocr2.json").read_text())
WORDS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<img>", "</img>", "<imgpad>"]


def write(folder, name, data):
    (folder / (name+".json")).write_text(json.dumps(data))


def settings(folder, bits=8):
    return ocr_eye.settings(folder, read_hf.read_settings(folder)[2], (), bits, frozenset())


def checkpoint(folder, size=256):
    added = [dict(id=i, content=word, special=True, single_word=False, normalized=False, lstrip=False, rstrip=False)
             for i, word in enumerate(WORDS)]
    write(folder, "tokenizer", dict(added_tokens=added[:3]))
    byte_tokenizer(folder/"tokenizer.json")
    tokenizer = read(folder, "tokenizer")
    tokenizer["added_tokens"] = added
    vocab = {s: i+3 for s, i in tokenizer["model"]["vocab"].items() if i >= 3}
    vocab.update({word: i for i, word in enumerate(WORDS)})
    tokenizer["model"]["vocab"] = vocab
    write(folder, "tokenizer", tokenizer)
    write(folder, "tokenizer_config", dict(bos_token=WORDS[0], eos_token=WORDS[0], pad_token=WORDS[0]))
    write(folder, "generation_config", dict(eos_token_id=0))
    text = BASE | dict(model_type="qwen2", vocab_size=len(vocab), tie_word_embeddings=True, eos_token_id=0, rope_theta=1e6)
    vision = dict(image_size=size, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                  output_channels=8, mlp_dim=64, global_attn_indexes=[1])
    write(folder, "config", SOURCE["converted_config"] | dict(text_config=text, vision_config=vision, image_token_index=5))
    write(folder, "preprocessor_config", SOURCE["preprocessor_config"] | dict(size=dict(height=size, width=size)))
    c = settings(folder)
    rng = np.random.default_rng(1284)
    data = {"language_model."+k: w for k, w in tensors("qwen2").items() if k != "lm_head.weight"}
    data["language_model.model.embed_tokens.weight"] = rng.normal(0, .06, (len(vocab), 64)).astype("f4")
    weights = {}
    for key, shape in c.shapes():
        gain = len(shape) == 1 and key.endswith(".weight")
        scale = .12 if len(shape) == 1 or "pos" in key else .62 / np.sqrt(np.prod(shape[1:]))
        weights[ocr_eye.got_name(key)] = rng.normal(float(gain), scale, shape).astype("f4")
    save(folder, {k: ("F32", a) for k, a in (data | weights).items()})
    return c, weights


class GotOcr(Folder):
    def test_command(self):
        c, _ = checkpoint(self.folder, 1024)
        with redirect_stdout(StringIO()) as log:
            status = command(self.folder, "got")
        self.assertEqual(status, 0, log.getvalue())
        self.assertIn('--attachment page.png --prompt "OCR: "', log.getvalue())
        self.assertIn('--attachment page.png --prompt "OCR with format: "', log.getvalue())
        print("\n".join(log.getvalue().replace(str(self.folder)+"/", "").splitlines()[-4:]))
        for line in ('"OCR: "', '"OCR with format: "', "stretches", "256 tokens"):
            self.assertIn(line, log.getvalue())
        path = self.folder/"resultgot.litertlm"
        box = Container(path)
        meta = metadata.LlmMetadata.FromString(bytes(box.data(box.sections[0])))
        self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens], [[2]])
        image = png(self.folder/"sample.png", 45, 80)
        start = ("<|im_start|>system\n        You should follow the instructions carefully and explain your answers in detail."
                 "<|im_end|><|im_start|>user\n<img>")
        with runtime(path, self.folder) as engine:
            for task in ("OCR: ", "OCR with format: "):
                end = "</img>\n"+task+"<|im_end|><|im_start|>assistant\n"
                message = dict(role="user", content=[image, dict(type="text", text=task)])
                with engine.create_conversation() as talk:
                    prompt = talk.render_message_to_string(message)
                    self.assertEqual(prompt, start+"<|image_pad|>"+end)
                    left, right = prompt.split("<|image_pad|>")
                    ids = engine.tokenize(left) + [5]*c.slots + engine.tokenize(right)
                    self.assertEqual(ids, engine.tokenize(start+"<imgpad>"*256+end))
                    talk.send_message(message, max_output_tokens=1)
                    self.assertEqual(talk.token_count, len(ids)+1)

    def test_text_only(self):
        checkpoint(self.folder)
        status, log = run_model(self.folder, self.folder/"text.litertlm", "--bits", 8, "--threads", 1, "--path", "cpu")
        self.assertEqual(status, 0, log)
        self.assertIn("language part only", log)

    def test_headers(self):
        write(self.folder, "config", SOURCE["config"])
        with self.assertRaisesRegex(Refused, "stepfun-ai/GOT-OCR-2.0-hf"):
            read_hf.read_model(self.folder)
        write(self.folder, "config", SOURCE["converted_config"])
        write(self.folder, "preprocessor_config", SOURCE["preprocessor_config"])
        c = settings(self.folder)
        self.assertEqual((c.image, c.slots, c.global_layers), ((1024, 1024), 256, (2, 5, 8, 11)))
        self.assertLessEqual(ocr_graph.costs(c)["largest_bytes"], 256 << 20)
        original, converted, names = {}, {}, {}
        for old, new, shape, layers in SOURCE["tensors"]:
            for index in layers or [""]:
                old_name, new_name = (name.replace("#", str(index)) for name in (old, new))
                names[old_name] = new_name
                original[old_name] = tuple(shape)
                converted[new_name] = (None, SOURCE["dtype"], shape, 0)
        self.assertEqual(len(original), 472)
        self.assertEqual(len(converted), 472)
        self.assertEqual(SOURCE["config"]["image_token_len"], c.slots)
        self.assertEqual(SOURCE["config"]["im_patch_token"], SOURCE["converted_config"]["image_token_index"])
        # A tied model saved by Transformers can omit the second copy.
        head = converted.pop("language_model.lm_head.weight")
        self.assertEqual(head, converted["language_model.model.embed_tokens.weight"])
        with patch.object(read_hf, "read_tensors", return_value=converted):
            decoder = read_hf.read_model(self.folder)
        self.assertIs(decoder.weights["head"], decoder.weights["embed"])
        for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "num_key_value_heads",
                    "intermediate_size", "vocab_size", "max_position_embeddings", "rope_theta", "rms_norm_eps"):
            self.assertEqual(read_hf.read_settings(self.folder)[0][key], SOURCE["config"][key])
        vision = pixtral.Weights(c, converted)
        self.assertEqual(len(vision.entries), 181)
        # Compare every original name and dimension with the tool's own
        # decoder and SAM definitions, including the duplicate output table.
        expected = {}
        sizes = read_hf.shapes(decoder.config)
        for role in sizes:
            key, _, shape, _ = read_hf.place(role, sizes, read_hf.DECODERS["qwen2"])
            expected[key] = shape
            self.assertEqual(names[key], "language_model."+key)
        for key, shape in c.shapes():
            field = key.replace(ocr_eye.SAM, "model.vision_tower_high.")
            field = field.replace(ocr_eye.PROJECT+"layers", "model.mm_projector_vary")
            expected[field] = shape
            self.assertEqual(c.short(names[field]), key)
        self.assertEqual(original, expected)

    def test_the_published_settings(self):
        """An empty model_type of the encoder and ignore_index, as they stand in the repository, and the names and shapes of its weights."""
        with open(Path(__file__).with_name("got_ocr2.json")) as f:
            published = json.load(f)["published"]
        for name in ("config", "preprocessor_config"):
            write(self.folder, name, published[name])
        decoder = read_hf.read_settings(self.folder)[2]
        c = ocr_eye.got_vision(self.folder, published["config"], decoder, (256,), 8, frozenset())
        self.assertEqual({ocr_eye.got_name(k): list(shape) for k, shape in c.shapes()}, published["tensors"])

    def test_settings(self):
        checkpoint(self.folder)
        for file, section, key, wrong in [
            ("config", None, "image_seq_length", 512),
            ("config", None, "new_projection", "other"),
            ("config", "text_config", "model_type", "llama"),
            ("config", "text_config", "new_norm", "after"),
            ("config", "text_config", "use_sliding_window", True),
            ("config", "vision_config", "patch_size", 32),
            ("config", "vision_config", "hidden_act", "silu"),
            ("config", "vision_config", "use_rel_pos", False),
            ("config", "vision_config", "global_attn_indexes", [2]),
            ("config", "vision_config", "layer_norm_eps", .1),
            ("config", "vision_config", "other_scale", .5),
            ("preprocessor_config", None, "crop_to_patches", True),
            ("preprocessor_config", None, "do_resize", False),
            ("preprocessor_config", None, "rescale_factor", 1.),
            ("preprocessor_config", None, "image_mean", SOURCE["preprocessor_config"]["image_std"]),
            ("preprocessor_config", None, "another_crop", True),
        ]:
            with self.subTest(key):
                before, changed = read(self.folder, file), read(self.folder, file)
                (changed[section] if section else changed)[key] = wrong
                write(self.folder, file, changed)
                with self.assertRaisesRegex(Refused, key):
                    settings(self.folder)
                write(self.folder, file, before)
        with self.assertRaisesRegex(Unusable, "picture-grid"):
            run_model(self.folder, self.folder/"grid.litertlm", "--pictures", "--picture-grid", "2x2", "--bits", 8)
        with self.assertRaisesRegex(Refused, "picture-cells"):
            ocr_eye.settings(self.folder, read_hf.read_settings(self.folder)[2], [656], 8, ())

    def test_missing_mark(self):
        checkpoint(self.folder)
        tokenizer = read(self.folder, "tokenizer")
        tokenizer["added_tokens"].pop(4)
        write(self.folder, "tokenizer", tokenizer)
        with self.assertRaisesRegex(Refused, "</img>"):
            metadata.describe(self.folder, read_hf.read_settings(self.folder)[2])

    def test_cells(self):
        from ai_edge_litert.interpreter import Interpreter

        c, weights = checkpoint(self.folder)
        w = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
        expected = plain(rgb, weights)
        np.testing.assert_allclose(check_ocr.Reader(c, w).page(rgb/255.), expected, atol=1e-10)
        for bits in (8, 16):
            c = settings(self.folder, bits)
            model = b"".join(ocr_graph.encoder(c, w).graph())
            runner = Interpreter(model_content=model, num_threads=1).get_signature_runner()
            features = runner(images=rgb[None].astype("f4")/255)["features"][0]
            self.assertEqual(features.shape, (16, 64))
            self.assertLess(np.linalg.norm(features-expected)/np.linalg.norm(expected), .04 if bits == 8 else .003)

    def test_faults(self):
        c, _ = checkpoint(self.folder)
        w = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        weights = {k: w[k] for k, _ in c.shapes()}
        path = self.folder/"encoder.tflite"

        def verify(changed):
            path.write_bytes(b"".join(ocr_graph.encoder(c, changed).graph()))
            return check_ocr.verify(c, weights, [path], 1)

        self.assertLess(verify(weights)[0]["unexplained"], .001)
        project = ocr_eye.PROJECT+"layers.weight"
        with self.assertRaisesRegex(Refused, "page cells"):
            verify(weights | {project: weights[project].T})
        with patch.multiple(type(c), mean=c.std, std=c.mean), self.assertRaisesRegex(Refused, "page cells"):
            verify(weights)
        partition = ocr_graph.blocks

        def swapped(g, x, side):
            tiles = partition(g, x, side)
            return g.gather(tiles, g.integers([1, 0, 2, 3]))

        with patch.object(ocr_graph, "blocks", swapped), self.assertRaisesRegex(Refused, "page cells"):
            verify(weights)


def plain(rgb, weights):
    """Two vision layers in checkpoint order, with explicit window and convolution indices."""
    w = {k: a.astype("f8") for k, a in weights.items()}

    def linear(x, key):
        return x @ w[key+".weight"].T + w[key+".bias"]

    def norm(x, key):
        y = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True)+1e-6)
        return y*w[key+".weight"] + w[key+".bias"]

    def conv(x, key, stride=1):
        filt = w[key+".weight"]
        k = filt.shape[2]
        n = len(x)//stride
        if k == 3:
            x = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        patches = np.array([[x[i:i+k, j:j+k] for j in range(0, n*stride, stride)] for i in range(0, n*stride, stride)])
        return np.einsum("xyijc,dcij->xyd", patches, filt) + w.get(key+".bias", 0)

    def attend(x, key):
        n = len(x)
        q, k, v = linear(x, key+".qkv").reshape(n*n, 3, 2, 8).transpose(1, 2, 0, 3)
        scores = (q / np.sqrt(8)) @ k.transpose(0, 2, 1)
        row, col = np.indices((n, n)).reshape(2, -1)
        for axis, pos in (("h", row), ("w", col)):
            table = w[key+".rel_pos_"+axis][pos[:, None]-pos[None, :]+n-1]
            scores += np.einsum("hqd,qkd->hqk", q, table)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        out = (probs / probs.sum(-1, keepdims=True)) @ v
        return linear(out.transpose(1, 0, 2).reshape(x.shape), key+".proj")

    rgb = (rgb/255. - [.48145466, .4578275, .40821073]) / [.26862954, .26130258, .27577711]
    x = conv(rgb, "vision_tower.patch_embed.projection", 16) + w["vision_tower.pos_embed"][0]
    for i in range(2):
        layer = f"vision_tower.layers.{i}."
        y = norm(x, layer+"layer_norm1")
        if i == 0:
            y = np.pad(y, ((0, 12), (0, 12), (0, 0)))
            windows = y.reshape(2, 14, 2, 14, 16).transpose(0, 2, 1, 3, 4)
            out = np.array([[attend(tile, layer+"attn") for tile in strip] for strip in windows])
            y = out.transpose(0, 2, 1, 3, 4).reshape(28, 28, 16)[:16, :16]
        else:
            y = attend(y, layer+"attn")
        x += y
        y = linear(norm(x, layer+"layer_norm2"), layer+"mlp.lin1")
        y = .5*y*(1+np.vectorize(math.erf)(y/np.sqrt(2)))
        x += linear(y, layer+"mlp.lin2")
    for i in (1, 2):
        x = norm(conv(x, f"vision_tower.neck.conv{i}"), f"vision_tower.neck.layer_norm{i}")
    x = conv(x, "multi_modal_projector.conv_upsampler1", 2)
    x = conv(x, "multi_modal_projector.conv_upsampler2", 2)
    return linear(x.reshape(16, 64), "multi_modal_projector.multimodal_projector")

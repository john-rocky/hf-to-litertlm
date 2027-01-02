"""dots.ocr: a Qwen2 decoder beside an encoder in which every patch sees the whole page, at the settings that its authors publish."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import copy
from dataclasses import replace
from io import StringIO
import json
from math import erf, sqrt
from pathlib import Path
import struct
from unittest.mock import patch
import zlib

import numpy as np

from fast import check_dots_eye, check_picture_numbers, check_pictures, dots_eye, dots_graph, metadata, picture_graph, pictures, pixtral, qwen_eye, read_hf
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.container import Container, Source
from fast.errors import Refused, Unusable
from fast.model_command import add_model_command
from fast.old_graph import Model
from fast.picture_numbers import ACCUM, HALF
from fast.template_render import parts, render
from tests.original_settings import BASE
from tests.picture_counts import COMMON
from tests.picture_model import save
from tests.qwen_memory import header, walk
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import Folder, run_model, tensors
from tests.test_picture_forms import MANY, NORM, packed, selected
from tests.test_pixtral_runtime import embeddings
from tests.test_qwen3_vl import graph_scores

PUBLIC = json.loads(Path(__file__).with_name("dots_ocr.json").read_text())
WORDS = [word for _, word in PUBLIC["special_tokens"]]
LAYERS, WIDTH, HEADS, HEAD = 3, 32, 2, 16
EYE = "vision_tower."
MEAN, STD = (np.array(PUBLIC["preprocessor_config"]["image_" + key]) for key in ("mean", "std"))


def write(folder, name, data):
    (folder / (name + ".json")).write_text(json.dumps(data))


def checkpoint(folder):
    """Small random weights under the published names, with the published template and special tokens."""
    added = [dict(id=i, content=word, special=True, single_word=False, normalized=False, lstrip=False, rstrip=False) for i, word in enumerate(WORDS)]
    write(folder, "tokenizer", dict(added_tokens=added[:3]))
    byte_tokenizer(folder / "tokenizer.json")
    tokenizer = json.loads((folder / "tokenizer.json").read_text())
    vocab = {s: i + len(WORDS) - 3 for s, i in tokenizer["model"]["vocab"].items() if i >= 3}
    vocab |= {word: i for i, word in enumerate(WORDS)}
    tokenizer["model"]["vocab"], tokenizer["added_tokens"] = vocab, added
    write(folder, "tokenizer", tokenizer)
    write(folder, "tokenizer_config", dict(eos_token=WORDS[0], chat_template=PUBLIC["text_template"]))
    write(folder, "chat_template", dict(chat_template=PUBLIC["chat_template"]))
    ends = {number: vocab[word] for number, word in PUBLIC["special_tokens"]}
    write(folder, "generation_config", PUBLIC["generation_config"] | dict(eos_token_id=[ends[n] for n in PUBLIC["generation_config"]["eos_token_id"]]))
    write(folder, "preprocessor_config", PUBLIC["preprocessor_config"])
    config = copy.deepcopy(PUBLIC["config"])
    config.update({key: BASE[key] for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers", "num_key_value_heads")},
                  vocab_size=len(vocab), max_position_embeddings=2048, **{key: ends[config[key]] for key in ("image_token_id", "video_token_id")})
    # Such a large epsilon shows in the result when a norm takes the wrong one.
    config["vision_config"].update(embed_dim=WIDTH, hidden_size=64, intermediate_size=48, num_hidden_layers=LAYERS, num_attention_heads=HEADS, rms_norm_eps=.01)
    write(folder, "config", config)
    rng = np.random.default_rng(1729)
    data = tensors("qwen2")
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        data[name] = rng.normal(0, .08, (len(vocab), 64)).astype("f4")
    c = settings(folder)
    weights = {}
    for name, shape in c.shapes():
        if len(shape) > 1:
            weights[name] = rng.normal(0, .8 / sqrt(np.prod(shape[1:])), shape).astype("f4")
        else:
            weights[name] = (rng.normal(0, .2, shape) if name.endswith("bias") else rng.uniform(.7, 1.3, shape)).astype("f4")
    data |= weights
    save(folder, {name: ("F32", x) for name, x in data.items()})
    return c, weights, data


def settings(folder, cells=30, bits=8, smaller=()):
    return dots_eye.settings(folder, read_hf.read_settings(folder)[2], cells, bits, smaller)


def patches(rgb):
    """The order of the author's processor: cell after cell, in each the four patches row by row, and in each patch one colour after the other."""
    image = (rgb / 255. - MEAN) / STD
    rows, places = [], []
    for top in range(0, len(rgb) // 14, 2):
        for left in range(0, rgb.shape[1] // 14, 2):
            for h, w in ((top, left), (top, left + 1), (top + 1, left), (top + 1, left + 1)):
                rows.append(image[14*h:14*h+14, 14*w:14*w+14].transpose(2, 0, 1).ravel())
                places.append((h, w))
    return np.array(rows), places


def softmax(scores):
    p = np.exp(scores - scores.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def rotated(x, cos, sin):
    first, last = np.split(x, 2, axis=-1)
    return x * cos + np.concatenate([-last, first], axis=-1) * sin


def vectors(weights, rgb, epsilon=.01):
    """The author's encoder step by step, with the names of the checkpoint."""
    w = {name.removeprefix(EYE): x.astype("f8") for name, x in weights.items() if name.startswith(EYE)}

    def rms(x, name):
        return x * (np.mean(x**2, axis=-1, keepdims=True) + epsilon)**-.5 * w[name + ".weight"]

    pixels, places = patches(rgb)
    x = rms(pixels @ w["patch_embed.patchifier.proj.weight"].reshape(WIDTH, -1).T + w["patch_embed.patchifier.proj.bias"], "patch_embed.patchifier.norm")
    rates = [1 / 10000**(j / (HEAD//2)) for j in range(0, HEAD//2, 2)]
    angle = np.array([[h*r for r in rates] + [v*r for r in rates] for h, v in places])
    cos, sin = np.tile(np.cos(angle), 2), np.tile(np.sin(angle), 2)
    for i in range(LAYERS):
        layer = f"blocks.{i}."
        joined = rms(x, layer + "norm1") @ w[layer + "attn.qkv.weight"].T
        out = np.empty_like(x)
        for h in range(HEADS):
            q, k, v = (joined[:, part*WIDTH + h*HEAD:part*WIDTH + (h+1)*HEAD] for part in range(3))
            scores = rotated(q, cos, sin) @ rotated(k, cos, sin).T / sqrt(HEAD)
            out[:, h*HEAD:(h+1)*HEAD] = softmax(scores) @ v
        x = x + out @ w[layer + "attn.proj.weight"].T
        a = rms(x, layer + "norm2")
        gate = a @ w[layer + "mlp.fc1.weight"].T
        x = x + (gate / (1 + np.exp(-gate)) * (a @ w[layer + "mlp.fc3.weight"].T)) @ w[layer + "mlp.fc2.weight"].T
    x = rms(x, "post_trunk_norm")
    x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6) * w["merger.ln_q.weight"] + w["merger.ln_q.bias"]
    y = x.reshape(-1, 4*WIDTH) @ w["merger.mlp.0.weight"].T + w["merger.mlp.0.bias"]
    return y * .5 * (1 + np.vectorize(erf)(y / sqrt(2))) @ w["merger.mlp.2.weight"].T + w["merger.mlp.2.bias"]


def logits(data, rows):
    """The Qwen2 decoder over rows of vectors. A row stands one position behind the one before it, in a picture too."""
    w = {name: x.astype("f8") for name, x in data.items() if not name.startswith(EYE)}
    rms = lambda x, name: x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6) * w[name + ".weight"]
    angle = np.outer(np.arange(len(rows)), 1e6**(-np.arange(8) / 8))
    cos, sin = np.tile(np.cos(angle), 2), np.tile(np.sin(angle), 2)
    x = rows
    for i in range(4):
        layer = f"model.layers.{i}."
        a = rms(x, layer + "input_layernorm")
        q, k, v = (a @ w[layer + f"self_attn.{key}_proj.weight"].T + w[layer + f"self_attn.{key}_proj.bias"] for key in "qkv")
        heads = []
        for h in range(4):
            own, shared = slice(16*h, 16*h + 16), slice(16*(h//2), 16*(h//2) + 16)
            scores = rotated(q[:, own], cos, sin) @ rotated(k[:, shared], cos, sin).T / 4
            heads.append(softmax(np.where(np.tri(len(x), dtype=bool), scores, -np.inf)) @ v[:, shared])
        x = x + np.hstack(heads) @ w[layer + "self_attn.o_proj.weight"].T
        a = rms(x, layer + "post_attention_layernorm")
        gate, up = (a @ w[layer + f"mlp.{key}_proj.weight"].T for key in ("gate", "up"))
        x = x + (gate / (1 + np.exp(-gate)) * up) @ w[layer + "mlp.down_proj.weight"].T
    return rms(x, "model.norm") @ w["lm_head.weight"].T


def png(path, rgb):
    def block(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\0" + row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + block(b"IHDR", struct.pack(">IIBBBBB", rgb.shape[1], rgb.shape[0], 8, 2, 0, 0, 0))
                     + block(b"IDAT", zlib.compress(rows)) + block(b"IEND", b""))
    return dict(type="image", path=str(path))


def text(words):
    return dict(type="text", text=words)


class Command(Folder):
    def call(self, name, *options):
        path = self.folder / name
        parser = ArgumentParser()
        add_model_command(parser.add_subparsers())
        args = parser.parse_args(["model", str(self.folder), str(path), "--bits", "8", "--threads", "1", "--no-gpu", "--path", "cpu", *options])
        with redirect_stdout(StringIO()) as output:
            result = args.run(args)
        self.assertEqual(result, 0, output.getvalue())
        return path, output.getvalue()

    def test_pictures(self):
        import litert_lm as lm

        _, weights, data = checkpoint(self.folder)
        path, said = self.call("page.litertlm", "--pictures", "--picture-bits", "16", "--picture-cells", "4,30", "--context", "2048")
        for line in ("4 or 30 cells of 28 by 28 pixels", "one per cell", "a picture takes up to 30 of 2,048 tokens and leaves 2,018",
                     "An A4 page at 200 dots per inch, as the model's authors advise, has 4,956 cells", "--context 16384 --picture-cells 4956",
                     "includes its picture encoder", "exactly 1,652 by 2,352 pixels",
                     "inline Transformers example on the model's page, not as in the vLLM set-up of its evaluation: first the page, then the text"):
            self.assertIn(line, said)
        box = Container(path)
        meta = metadata.LlmMetadata.FromString(bytes(next(box.data(s) for s in box.sections if s.kind == "LlmMetadataProto")))
        ids = {word: i for i, word in enumerate(WORDS)}
        self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens], [[ids["<|endoftext|>"]], [ids["<|endofassistant|>"]]])
        self.assertEqual({s.model_type for s in box.sections if s.kind == "TFLiteModel"}, {"tf_lite_prefill_decode", "tf_lite_embedder", pictures.ENCODER})

        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)

        rgb = np.random.default_rng(8).integers(256, size=(5*28, 6*28, 3), dtype="u1")
        page, mark = png(self.folder / "page.png", rgb), "<|img|><|image_pad|><|endofimg|>"
        cpu = lm.Backend.CPU(thread_count=1)
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
                str(path), backend=cpu, vision_backend=cpu, max_num_images=2, max_vision_tokens_per_image=30, cache_dir=str(self.folder)) as engine:
            for content, prompt in (([page, text("\n" + PUBLIC["prompt"])], f" {mark}\n{PUBLIC['prompt']}"),
                                    ([page, text("\n"), text(PUBLIC["prompt"])], f" {mark}\n{PUBLIC['prompt']}"),
                                    ([text(PUBLIC["prompt"]), page], f" {PUBLIC['prompt']}{mark}"),
                                    ([text("\n"), page, text("\n\nRead.\n")], f" \n{mark}\n\nRead.\n"),
                                    ([page], f" {mark}"), ([page, page, text("\n")], f" {mark}{mark}\n")):
                with self.subTest(prompt=prompt), engine.create_conversation(visual_token_budget=30, sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                    message = dict(role="user", content=content)
                    wanted = prompt + "<|assistant|>"
                    self.assertEqual(talk.render_message_to_string(message), wanted)
                    # The author's processor repeats its word for a cell before it asks the tokenizer.
                    whole = engine.tokenize(wanted.replace("<|image_pad|>", "<|imgpad|>"*30))
                    parts = [engine.tokenize(part) for part in wanted.split("<|image_pad|>")]
                    joined = parts[0]
                    for part in parts[1:]:
                        joined = joined + [ids["<|imgpad|>"]]*30 + part
                    self.assertEqual(whole, joined)
                    talk.send_message(message, max_output_tokens=1)
                    self.assertEqual(talk.token_count, len(whole) + 1)
                    self.check_rows(talk.get_debug_artifacts(), data, whole, vectors(weights, rgb))
            self.check_later_questions(engine, page, len(engine.tokenize("<|imgpad|>"*29)))
            # The budget is a limit. The author's program rounds this page to 5 by 6 cells, and the runtime rounds it down.
            small = png(self.folder / "small.png", rgb[:139, :167])
            with engine.create_conversation(visual_token_budget=30) as talk:
                talk.send_message(dict(role="user", content=[small]), max_output_tokens=1)
                self.assertEqual(talk.token_count, len(engine.tokenize(" <|img|>" + "<|imgpad|>"*24 + "<|endofimg|><|assistant|>")) + 1)
            # A question without a page has the marks of its role, as in the author's template.
            with engine.create_conversation() as talk:
                self.assertEqual(talk.render_message_to_string(dict(role="user", content="\nHello")), "<|user|>\nHello<|endofuser|><|assistant|>")

    def check_later_questions(self, engine, page, more):
        """Behind a page, every text is a list with one part for the runtime, and the author's template writes a space in front of a list."""
        import litert_lm as lm

        first = dict(role="user", content=[page, text("\nRead.")])
        begin = " <|img|><|image_pad|><|endofimg|>\nRead.<|assistant|>"
        for question in ("And now?", dict(role="user", content="And now?"), dict(role="user", content=[text("And now?")])):
            with engine.create_conversation(visual_token_budget=30, sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                talk.send_message(first, max_output_tokens=1)
                self.assertEqual(talk.render_message_to_string(question), "<|endofassistant|> And now?<|assistant|>")
            history = [first, dict(role="assistant", content="A list.")]
            with engine.create_conversation(messages=history, visual_token_budget=30, sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                talk.send_message(question, max_output_tokens=1)
                whole = begin + "A list.<|endofassistant|> And now?<|assistant|>"
                self.assertEqual(talk.token_count, len(engine.tokenize(whole)) + more + 1)

    def check_rows(self, debug, data, ids, cells):
        """The rows that the runtime gives to the decoder, and the first scores, against the plain calculation of the whole model."""
        expected = data["model.embed_tokens.weight"][ids].astype("f8")
        at = np.flatnonzero(np.array(ids) == WORDS.index("<|imgpad|>"))
        expected[at] = np.vstack([cells] * (len(at) // len(cells)))
        found = np.zeros_like(expected)
        for path in debug.tensor_paths:
            if "_pre_embeddings_" in path.name:
                places = embeddings(path.with_name(path.name.replace("_embeddings_", "_input_pos_"))).view("<i4")
                for i, (place, row) in enumerate(zip(places, embeddings(path).reshape(-1, 64))):
                    if place or i == 0 and not found[0].any():  # the other zeros are padding
                        found[place] = row
        # The last token of a prompt goes to the graph that writes the reply.
        self.assertLess(check_pictures.error(found[:-1], expected[:-1]), .01)
        scores, = [embeddings(p) for p in debug.tensor_paths if "_post_logits_" in p.name]
        self.assertLess(check_pictures.error(scores, logits(data, expected)[-1]), .03)

    def test_later_questions(self):
        """Every talk that is compared, against the author's template as it stands, which gets the lists of the runtime behind a page."""
        checkpoint(self.folder)
        code, said = run_model(self.folder, self.folder / "x.litertlm", "--pictures", "--picture-cells", 30, "--bits", 8, "--threads", 1, "--context", 256)
        self.assertEqual(code, 0, said)
        box = Container(self.folder / "x.litertlm")
        template = metadata.LlmMetadata.FromString(bytes(next(box.data(s) for s in box.sections if s.kind == "LlmMetadataProto"))).jinja_prompt_template
        page, answer = dict(type="image", path="/a file"), dict(role="assistant", content=[text("A list.")])
        asked = lambda *parts: dict(role="user", content=[text(p) if isinstance(p, str) else p for p in parts])
        mark, said = "<|img|><|image_pad|><|endofimg|>", "<|assistant|>A list.<|endofassistant|>"
        for talk, wanted in (([asked(page, "Read."), answer, asked("And now?")], f" {mark}Read.{said} And now?<|assistant|>"),
                             ([asked(page), answer, asked("And", "\nnow?"), answer, asked("More")], f" {mark}{said} And\nnow?{said} More<|assistant|>"),
                             ([asked("Hello"), answer, asked(page), answer, asked("More")], f"<|user|>Hello<|endofuser|>{said} {mark}{said} More<|assistant|>"),
                             ([asked("Hello"), answer, asked("More")], f"<|user|>Hello<|endofuser|>{said}<|user|>More<|endofuser|><|assistant|>")):
            self.assertEqual(render(template, parts(talk), add_generation_prompt=True), wanted)
            # Before the first page, a text stands for the string that the application gave.
            seen = [any(page in m["content"] for m in talk[:i+1]) for i in range(len(talk))]
            source = [m if behind and m is not answer else m | dict(content=m["content"][0]["text"]) for m, behind in zip(talk, seen)]
            self.assertEqual(render(PUBLIC["chat_template"], source, add_generation_prompt=True).replace("<|imgpad|>", "<|image_pad|>"), wanted)

    def test_advice_for_a_smaller_default(self):
        checkpoint(self.folder)
        with patch.object(dots_eye, "PAGE", 30):
            for cells, context, usual, wanted in (("12,30", 256, 12, "set max_vision_tokens_per_image=30 for the engine and visual_token_budget=30 for the conversation"),
                                                  ("12,20", 256, 12, "--context 16384 --picture-cells 30"), ("12,30", 256, 30, None)):
                with self.subTest(cells=cells, usual=usual):
                    path = self.folder / f"{cells}-{usual}.litertlm"
                    code, said = run_model(self.folder, path, "--pictures", "--picture-cells", cells, "--picture-default", usual, "--bits", 8, "--threads", 1, "--context", context)
                    self.assertEqual(code, 0, said)
                    self.assertEqual("as the model's authors advise" in said, wanted is not None)
                    self.assertIn(wanted or "each page to at most 30 cells", said)

    def test_text(self):
        checkpoint(self.folder)
        path, said = self.call("text.litertlm", "--context", "256")
        self.assertIn("The file holds its language part only.", said)
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)
        self.assertEqual({s.model_type for s in Container(path).sections if s.kind == "TFLiteModel"}, {"tf_lite_prefill_decode"})


class Proof(Folder):
    def setUp(self):
        super().setUp()
        self.c, self.weights, self.data = checkpoint(self.folder)

    def graph(self, c, weights=None):
        path = self.folder / "eye.tflite"
        path.write_bytes(packed(dots_graph, c, weights or self.weights))
        return path

    def test_numbers(self):
        for height, width in ((5, 6), (1, 7), (9, 2)):
            rgb = check_pictures.pixels(self.c, height, width)
            expected = vectors(self.weights, rgb)
            np.testing.assert_allclose(check_dots_eye.reference(self.c, self.weights, rgb, False), expected, atol=1e-6)
            images, xy = check_pictures.inputs(self.c, rgb, height, width)
            path = self.graph(replace(self.c, bits=16))
            got = check_pictures.opened([path], 1, lambda pool, run: run(images=images, positions_xy=xy))
            self.assertEqual(got["features"].shape, (1, 30, 64))
            self.assertEqual(int(got["mask"].sum()), height*width)
            self.assertLess(check_pictures.error(got["features"][0][got["mask"][0]], expected), .003)

    def test_positions_in_the_text(self):
        original = read_hf.read_model(self.folder, 64)
        config = replace(original.config, prefill_input="embeddings", decode_input="tokens")
        table = self.data["model.embed_tokens.weight"].astype("f8")
        cells = vectors(self.weights, check_pictures.pixels(self.c, 5, 6))
        rows = np.vstack([table[[21, 4]], cells])
        want = logits(self.data, np.vstack([rows, table[19]]))
        for cuts in ([32], [8, 16, 8]):
            np.testing.assert_allclose(graph_scores(config, original, rows, cuts, 19), want[np.cumsum([*cuts, 1]) - 1], atol=2e-6, rtol=0)

    def test_large_tiles(self):
        from fast.check_qwen_eye import check_tiles

        for cells in (8192, 8193, 14400):
            with self.subTest(cells=cells):
                c = selected(replace(self.c, cells=cells, layers=1), picture_graph.TILES)
                graph = Model(Source(self.graph(c))).signature("serving_default").graph
                check_tiles(c, graph)

    def test_split_attention(self):
        from fast.check_qwen_eye import check_tiles

        c = selected(replace(self.c, cells=7, layers=1), picture_graph.TILES)
        with patch.object(picture_graph.textures, "LIMIT", 3):
            path = self.graph(c)
        with self.subTest("split"):
            check_dots_eye.verify(c, self.weights, [path], 1)
        graph = Model(Source(path)).signature("serving_default").graph
        made = {t: op for op in graph.operators for t in op.outputs}
        soft = next(op for op in graph.operators if op.kind == "SOFTMAX")
        join = made[made[soft.inputs[0]].inputs[0]]
        scores = [made[x] for x in join.inputs]
        probs = [op.outputs[0] for op in graph.operators if op.kind == "SLICE" and op.inputs[0] is soft.outputs[0]]
        parts = [op for op in graph.operators if op.kind == "BATCH_MATMUL" and op.inputs[0] in probs]
        total = next(op for op in graph.operators if op.kind == "ADD" and parts[0].outputs[0] in op.inputs)
        for what, op, index, other in (
            ("key", scores[1], 1, scores[0].inputs[1]),
            ("join", join, 0, join.inputs[1]),
            ("probability", parts[1], 0, probs[0]),
            ("value", parts[1], 1, parts[0].inputs[1]),
            ("sum", total, 1, total.inputs[0]),
        ):
            inputs = list(op.inputs)
            inputs[index] = other
            with self.subTest(what), patch.object(op, "inputs", inputs), self.assertRaisesRegex(Refused, "encoder"):
                check_tiles(c, graph)

    def test_forms(self):
        for bits, forms in ((8, ()), (16, (MANY,)), (8, (picture_graph.TILES,)), (16, (picture_graph.TINY, *COMMON, NORM)), (8, COMMON)):
            with self.subTest(forms=forms), patch.dict(picture_graph.MAP_LIMITS, {name: HEADS*52*11 for name in (MANY, *picture_graph.TILED)}):
                c = selected(replace(self.c, cells=13, smaller=(1, 7), bits=bits), *forms)
                path = self.graph(c)
                rows = check_dots_eye.verify(c, self.weights, [path], 1)
                self.assertLess(max(row["unexplained"] for row in rows), 1e-5)
                counts, estimate = walk(Model(Source(path))), pictures.memory(c)
                for key in ("attention_bytes", "largest_bytes", "expanded_bytes"):
                    self.assertEqual(counts[key], estimate[key], key)
                self.assertLessEqual(counts["live_bytes"], estimate["live_bytes"])

    def test_faults(self):
        angles, merge, first = dots_graph.angles, dots_graph.merge, dots_graph.first_state
        cells = np.arange(4*self.c.cells).reshape(-1, 4)

        def reordered(indices):
            return lambda g, c, weights, state: merge(g, c, weights, g.gather(state, g.integers(indices.ravel()), 1))

        faults = {
            "columns before rows": dict(angles=lambda g, c, x, y: angles(g, c, y, x)),
            "the patches of a cell by columns": dict(merge=reordered(cells[:, [0, 2, 1, 3]])),
            "the cells from the last to the first": dict(merge=reordered(cells[::-1])),
            "no norm behind the filter": dict(normalized=lambda g, c, w, x, name, *rest: x if name == dots_eye.FIRST else dots_graph.state_norm(g, x, w[name + ".weight"], c.epsilon, 1)),
            "no norm behind the last block": dict(normalized=lambda g, c, w, x, name, *rest: x if name == dots_eye.LAST else dots_graph.state_norm(g, x, w[name + ".weight"], c.epsilon, 1)),
            "the merger's epsilon everywhere": dict(first_state=lambda g, c, w, images: first(g, replace(c, epsilon=1e-6), w, images)),
            "only half of the cells seen": dict(padding=lambda g, c, x: g.constant(np.where(np.arange(4*c.cells) < 2*c.cells, 0, -10000), [1, 1, 1, 4*c.cells])),
        }
        for what, change in faults.items():
            with self.subTest(what), patch.multiple(dots_graph, **change):
                path = self.graph(self.c)
                with self.assertRaisesRegex(Refused, "unexplained|unused cells"):
                    check_dots_eye.verify(self.c, self.weights, [path], 1)
        layer = EYE + "blocks.1."
        for what, one, other in (("the gate and its partner", layer + "mlp.fc1.weight", layer + "mlp.fc3.weight"), ("two norms", layer + "norm1.weight", layer + "norm2.weight")):
            with self.subTest(what):
                path = self.graph(self.c, self.weights | {one: self.weights[other], other: self.weights[one]})
                with self.assertRaisesRegex(Refused, "unexplained"):
                    check_dots_eye.verify(self.c, self.weights, [path], 1)

    def test_sixteen_bit_numbers(self):
        # A large state leaves the range of 16 bits. The divisor brings it back and changes no result.
        weights = self.weights | {dots_eye.FIRST + ".weight": self.weights[dots_eye.FIRST + ".weight"] * 90}
        for name in (HALF, ACCUM):
            c = selected(replace(self.c, cells=6, smaller=(2,)), name)
            path = self.graph(c, weights)
            with self.assertRaisesRegex(Refused, f"Leave out --form {name}"):
                check_picture_numbers.verify(c, weights, path)
            scaled = check_picture_numbers.fit(c, path)
            self.assertGreater(scaled.divisor, 1)
            path = self.graph(scaled, weights)
            with patch.object(check_picture_numbers, "HalfSums", wraps=check_picture_numbers.HalfSums) as sums:
                checks = check_picture_numbers.verify(scaled, weights, path)
            self.assertEqual(len(checks), 10)
            self.assertEqual(sums.call_count, len(checks) if name == HALF else 0)
            self.assertTrue(all(("half_sums" in row) == (name == HALF) for row in checks))
            rows = check_dots_eye.verify(c, weights, [path], 1)
            self.assertLess(max(row["unexplained"] for row in rows), 1e-5)

    def test_half_in_a_file(self):
        report = self.folder / "report.json"
        code, said = run_model(self.folder, self.folder / "half.litertlm", "--pictures", "--picture-cells", 6, "--form", HALF, "--bits", 8, "--threads", 1,
                               "--context", 256, "--json", report)
        self.assertEqual(code, 0, said)
        self.assertEqual(len(json.loads(report.read_text())["pictures"]["half"]["checks"]), 5)


class Settings(Folder):
    def publish(self, **changes):
        for name in ("config", "preprocessor_config", "generation_config"):
            write(self.folder, name, PUBLIC[name] | changes.get(name, {}))

    def test_published_names_and_shapes(self):
        self.publish()
        headers = {name.replace("*", str(i)): (self.folder, kind, shape, 0) for name, (kind, shape, count) in PUBLIC["tensors"].items() for i in range(count)}
        self.assertEqual(len(headers), 643)
        with patch.object(read_hf, "read_tensors", return_value=headers):
            original = read_hf.read_model(self.folder)
        found = original.config
        self.assertEqual((found.layers, found.hidden, found.heads, found.kv_heads, found.head_dim, found.ffn, found.vocab, found.theta, found.norm_eps, found.cache),
                         (28, 1536, 12, 2, 128, 8960, 151936, 1e6, 1e-6, 4096))
        self.assertTrue(found.qkv_bias)
        self.assertFalse(found.places)
        self.assertIsNot(original.weights["head"], original.weights["embed"])
        c = settings(self.folder, 2048)
        self.assertEqual((c.layers, c.hidden, c.inner, c.heads, c.head, c.epsilon, c.width, c.image_id), (42, 1536, 4224, 12, 128, 1e-5, 1536, 151665))
        pixtral.Weights(c, headers)
        # The filter is stored once for each of the four patches of a cell.
        whole = sum(np.prod(shape) * count for name, (_, shape, count) in PUBLIC["tensors"].items() if name.startswith(EYE) and len(shape) == 2)
        cost = pictures.memory(c)
        self.assertEqual(cost["matrix_values"], whole + 4*1536*28*28*3)
        self.assertEqual(cost["attention_bytes"], 4 * 12 * 8192 * 683)  # twelve parts of 683 rows

    def test_page(self):
        self.publish()
        cells = []
        for context in (None, 8192, 16384):
            config = read_hf.read_settings(self.folder, context)[2]
            cells.append(dots_eye.usual_cells(config.cache))
            line = " ".join(dots_eye.page_words(settings(self.folder, cells[-1]), cells[-1], config.cache))
            self.assertEqual("--picture-cells 4956" in line, cells[-1] < 4956)
        self.assertEqual(cells, [2048, 4096, 4956])
        for count in (4, 14400):
            c = settings(self.folder, count)
            self.assertEqual(c.cells, count)
            self.assertLess(pictures.memory(c)["attention_bytes"], 1.01 * 2**28)
            self.assertLessEqual(qwen_eye.cell_rows(c) * count, picture_graph.LARGEST_MAP)
        for count, smaller in ((14401, ()), (3, ()), (30, (3,))):
            with self.assertRaisesRegex(Refused, "min_pixels and max_pixels"):
                settings(self.folder, count, smaller=smaller)

    def test_memory_of_a_page(self):
        self.publish()
        for cells, rows, forms in ((2048, 683, ()), (4956, 280, ()), (4956, 13, (picture_graph.TINY, *COMMON, NORM))):
            with self.subTest(cells=cells, forms=forms):
                c = selected(replace(settings(self.folder, cells), layers=2), *forms)
                model = header(c, dots_graph, dots_eye.PATCH + "weight")
                counts, estimate = walk(model), pictures.memory(c)
                self.assertEqual(counts["attention_bytes"], 4 * 12 * 4*cells * rows)
                for key in ("attention_bytes", "largest_bytes", "expanded_bytes"):
                    self.assertEqual(counts[key], estimate[key], key)
                for key in ("stored_bytes", "live_bytes"):
                    self.assertLessEqual(counts[key], estimate[key])
                    self.assertLess(estimate[key], 1.1 * counts[key])

    def test_default_of_the_command(self):
        checkpoint(self.folder)
        code, said = run_model(self.folder, self.folder / "usual.litertlm", "--pictures", "--bits", 8, "--threads", 1, "--context", 128)
        self.assertEqual(code, 0, said)
        self.assertIn("a picture takes up to 64 of 128 tokens", said)
        self.assertIn("--picture-cells 64", Container(self.folder / "usual.litertlm").system["made_with"])
        with self.assertRaisesRegex(Unusable, "picture-grid"):
            run_model(self.folder, self.folder / "grid.litertlm", "--pictures", "--picture-grid", "2x2", "--bits", 8)

    def test_invalid_vision_config(self):
        for value in (False, 0, []):
            self.publish(config=dict(vision_config=value))
            with self.subTest(value=value), self.assertRaisesRegex(Refused, "vision_config"):
                settings(self.folder)

    def test_defaults_of_the_author(self):
        self.publish()
        full = settings(self.folder)
        for given in ({}, None, dict(model_type="dots_vit", torch_dtype="bfloat16", gradient_checkpointing=True, attn_implementation="sdpa")):
            self.publish(config=dict(vision_config=given))
            self.assertEqual(settings(self.folder), full)
        config = {k: v for k, v in PUBLIC["config"].items() if k not in ("image_token_id", "video_token_id")}
        write(self.folder, "config", config)
        self.assertEqual(settings(self.folder), full)

    def test_refusals(self):
        vision = PUBLIC["config"]["vision_config"]
        for key, value in (("temporal_patch_size", 2), ("use_bias", True), ("is_causal", True), ("post_norm", False), ("spatial_merge_size", 1), ("num_channels", 1),
                           ("hidden_size", 1024), ("embed_dim", 1530), ("rms_norm_eps", 0), ("num_hidden_layers", 42.), ("attn_implementation", "linear"),
                           ("model_type", "qwen2_vl"), ("window_size", 8)):
            self.publish(config=dict(vision_config=vision | {key: value}))
            with self.subTest(key), self.assertRaisesRegex(Refused, key):
                settings(self.folder)
        for key, value in (("temporal_patch_size", 2), ("temporal_patch_size", None), ("merge_size", 1), ("patch_size", 16), ("image_mean", None), ("max_pixels", None),
                           ("size", dict(shortest_edge=1)), ("auto_map", dict(AutoProcessor="other.Processor")), ("processor_class", "Other"), ("new_gain", 2)):
            self.publish(preprocessor_config={key: value})
            with self.subTest(key), self.assertRaisesRegex(Refused, key) as refused:
                settings(self.folder)
            self.assertNotIn("Qwen", str(refused.exception))
        (self.folder / "preprocessor_config.json").unlink()
        with self.assertRaisesRegex(Refused, "Give image settings in processor_config.json or preprocessor_config.json"):
            settings(self.folder)
        for key, value in (("new_gain", 2), ("use_sliding_window", True), ("hidden_act", "gelu"), ("auto_map", dict(AutoConfig="other.Config")),
                           ("rope_scaling", dict(type="other", factor=2.)), ("architectures", ["Qwen2ForCausalLM"])):
            self.publish(config={key: value})
            if key == "use_sliding_window":  # the published window is as long as the longest text
                self.assertEqual(read_hf.read_settings(self.folder)[2].cache, 4096)
                continue
            with self.subTest(key), self.assertRaises(Refused):
                read_hf.read_settings(self.folder)
        self.publish(config=dict(a_remark=False))
        read_hf.read_settings(self.folder)

    def test_tokens(self):
        checkpoint(self.folder)
        c = settings(self.folder)
        tokenizer = metadata.Tokenizer(self.folder, 512)
        self.assertEqual(c.token_ids(tokenizer), (WORDS.index("<|imgpad|>"),))
        for word in dots_eye.WORDS:
            kept = tokenizer.ids.pop(word)
            with self.assertRaisesRegex(Refused, word.replace("|", r"\|")):
                c.token_ids(tokenizer)
            tokenizer.ids[word] = kept
        tokenizer.ids["<|video_pad|>"] += 1
        with self.assertRaisesRegex(Refused, "video_token_id"):
            c.token_ids(tokenizer)

"""Small Qwen2 vision checkpoints, including old and nested tensor names."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from unittest.mock import patch

import numpy as np

from fast import check_pictures, check_qwen_eye, decoder, pictures, places, qwen_eye, qwen_graph, read_hf
from fast.container import Source
from fast.errors import Refused, Unusable
from fast.model_command import add_model_command
from fast.old_graph import Model
from tests import picture_model
from tests.test_original import Folder
from tests.test_qwen_pictures import TEMPLATE, WORDS
from tests.test_qwen3_vl import graph_scores

KINDS = {"qwen2_vl": "Qwen2VL", "qwen2_5_vl": "Qwen2_5_VL"}
IMAGE = dict(image_mean=[.48, .46, .41], image_std=[.27, .26, .28], patch_size=14, temporal_patch_size=2,
             merge_size=2, min_pixels=3136, max_pixels=12845056, image_processor_type="Qwen2VLImageProcessor")


def small(folder, kind, nested):
    gated = kind == "qwen2_5_vl"
    with patch.dict(picture_model.OWN, qwen2={}):
        seed, tensors = picture_model.checkpoint(folder, "qwen2", processor=WORDS, template=TEMPLATE, static=False)
    if not nested:
        (folder / "chat_template.jinja").unlink()
        # A bare image marker between two statements with quoted keys, as in the early templates.
        tag = "<|vision_start|><|image_pad|><|vision_end|>"
        bare = TEMPLATE.replace("{{- '" + tag + "' -}}", tag).replace("item.text", "item['text']")
        (folder / "chat_template.json").write_text(json.dumps(dict(chat_template=bare)))
    text = seed["text_config"]
    text.update(model_type=kind + "_text" if nested else kind, tie_word_embeddings=not gated, rope_scaling=dict(type="mrope", mrope_section=[2, 3, 3]),
                rms_norm_eps=1e-6, use_sliding_window=False, sliding_window=32768, max_window_layers=4)
    if nested:
        text["rope_scaling"].update(type="default", rope_type="default")
    vision = dict(depth=2, num_heads=2, in_chans=3, patch_size=14, spatial_patch_size=14, temporal_patch_size=2, spatial_merge_size=2)
    if gated:
        vision.update(hidden_size=32, intermediate_size=48, out_hidden_size=64, hidden_act="silu",
                      window_size=112, fullatt_block_indexes=[1], tokens_per_second=2)
    else:
        vision.update(embed_dim=32, hidden_size=64, mlp_ratio=1.5)
    if nested:
        vision.update(model_type=kind + "_vision", in_channels=3)
    config = dict(model_type=kind, architectures=[KINDS[kind] + "ForConditionalGeneration"], vision_config=vision,
                  image_token_id=5, vision_start_token_id=6, vision_end_token_id=4)
    config.update(dict(text_config=text) if nested else text)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "preprocessor_config.json").write_text(json.dumps(IMAGE | dict(processor_class=KINDS[kind] + "Processor")))
    prefix = "model.language_model." if nested else "model."
    data = {prefix + k.removeprefix("language_model.model."): v for k, v in tensors.items() if k.startswith("language_model.model.")}
    rng = np.random.default_rng(907)
    if gated:
        data["lm_head.weight"] = "F32", rng.normal(0, .08, (text["vocab_size"], 64)).astype("f4")
    c = qwen_eye.settings(folder, read_hf.read_settings(folder)[2], 30, 8)
    weights = {}
    for key, shape in c.shapes():
        if len(shape) > 1:
            value = rng.normal(0, .8 / np.sqrt(np.prod(shape[1:])), shape)
        elif key.endswith("bias"):
            value = rng.normal(0, .14, shape)
        else:
            value = rng.uniform(.8, 1.2, shape)
        weights[key] = value.astype("f4")
        data[("model." if nested else "") + key] = "F32", weights[key]
    picture_model.save(folder, data)
    return c, weights, data


def rms(x):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6)


def attention(q, k, v, angle, visible):
    def rotated(a):
        x, y = np.split(a, 2, axis=-1)
        cos, sin = np.cos(angle[:, None]), np.sin(angle[:, None])
        return np.concatenate([cos*x - sin*y, cos*y + sin*x], axis=-1)

    scores = np.einsum("ihd,jhd->hij", rotated(q), rotated(k)) / np.sqrt(q.shape[-1])
    scores[:, ~visible] = -np.inf
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    result = np.einsum("hij,jhd->ihd", probs / probs.sum(-1, keepdims=True), v)
    return result.reshape(len(q), -1)


def cells(weights, rgb, gated):
    """Convolve the two frames directly. A pair of patches can interact if their windows match."""
    from math import erf

    h, w = (n // 28 for n in rgb.shape[:2])
    image = (rgb / 255. - IMAGE["image_mean"]) / IMAGE["image_std"]
    patches = image.reshape(h, 2, 14, w, 2, 14, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    frames = np.stack([patches.reshape(-1, 3, 14, 14)]*2, axis=2)
    kernel = weights["visual.patch_embed.proj.weight"]
    state = frames.reshape(len(frames), -1) @ kernel.reshape(32, -1).T
    y, x = np.indices((2*h, 2*w)).reshape(2, h, 2, w, 2).swapaxes(2, 3).reshape(2, -1)
    rates = 10000.**(-np.arange(4)/4)
    angle = np.hstack([np.outer(y, rates), np.outer(x, rates)])
    window = (y // 8) * w + x // 8

    def linear(a, key):
        return a @ weights[key + ".weight"].T + weights[key + ".bias"]

    def norm(a, key):
        if gated:
            return rms(a) * weights[key + ".weight"]
        return rms(a - a.mean(-1, keepdims=True)) * weights[key + ".weight"] + weights[key + ".bias"]

    for i in range(2):
        base = f"visual.blocks.{i}."
        qkv = linear(norm(state, base + "norm1"), base + "attn.qkv")
        allowed = window[:, None] == window if gated and i == 0 else np.ones((len(state), len(state)), bool)
        out = attention(*qkv.reshape(-1, 3, 2, 16).transpose(1, 0, 2, 3), angle, allowed)
        state += linear(out, base + "attn.proj")
        a = norm(state, base + "norm2")
        if gated:
            gate = linear(a, base + "mlp.gate_proj")
            value = gate / (1 + np.exp(-gate)) * linear(a, base + "mlp.up_proj")
            state += linear(value, base + "mlp.down_proj")
        else:
            value = linear(a, base + "mlp.fc1")
            state += linear(value / (1 + np.exp(-1.702*value)), base + "mlp.fc2")
    merged = norm(state, "visual.merger.ln_q").reshape(h*w, 128)
    value = linear(merged, "visual.merger.mlp.0")
    return linear(.5 * value * (1 + np.vectorize(erf)(value / np.sqrt(2))), "visual.merger.mlp.2")


def logits(data, vectors, h, w):
    """One word, the picture, another word and the first reply token."""
    weights = {k.removeprefix("model.").removeprefix("language_model."): v.astype("f8") for k, (_, v) in data.items()}
    table = weights["embed_tokens.weight"]
    state = np.vstack([table[17], vectors, table[18], table[19]])
    after = 1 + max(h, w)
    positions = [(0,)*3] + [(1, 1+y, 1+x) for y, x in np.ndindex(h, w)] + [(after,)*3, (after+1,)*3]
    angle = np.repeat(positions, [2, 3, 3], axis=1) * 10000.**(-np.arange(8)/8)
    for i in range(4):
        base = f"layers.{i}."
        a = rms(state) * weights[base + "input_layernorm.weight"]
        heads = []
        for key in "qkv":
            name = base + "self_attn." + key + "_proj"
            out = a @ weights[name + ".weight"].T + weights[name + ".bias"]
            heads.append(out.reshape(len(a), -1, 16).repeat(1 if key == "q" else 2, axis=1))
        value = attention(*heads, angle, np.tri(len(state), dtype=bool))
        state += value @ weights[base + "self_attn.o_proj.weight"].T
        a = rms(state) * weights[base + "post_attention_layernorm.weight"]
        gate, up = (a @ weights[base + "mlp." + name + "_proj.weight"].T for name in ("gate", "up"))
        state += (gate * up / (1 + np.exp(-gate))) @ weights[base + "mlp.down_proj.weight"].T
    return (rms(state) * weights["norm.weight"]) @ weights.get("lm_head.weight", table).T


class Command(Folder):
    def write(self, kind, nested, images):
        small(self.folder, kind, nested)
        path = self.folder / f"{kind}-{nested}-{images}.litertlm"
        parser = ArgumentParser()
        add_model_command(parser.add_subparsers())
        options = ["--pictures", "--picture-cells", "4,30", "--picture-default", "4"] if images else []
        args = parser.parse_args(["model", str(self.folder), str(path), "--bits", "8", "--threads", "1",
                                  "--context", "512", "--no-gpu", "--path", "cpu", *options])
        with redirect_stdout(StringIO()) as output:
            result = args.run(args)
        self.assertEqual(result, 0, output.getvalue())
        self.assertTrue(path.is_file())
        if images:
            self.assertIn("4 or 30 cells", output.getvalue())
            if kind == "qwen2_vl":
                self.assertNotIn("Layout Detection", output.getvalue())  # the words of MinerU2.5, which has a token of its own
            self.check_picture(path)

    def check_picture(self, path):
        import litert_lm as lm
        from fast.read_lm import OldFile
        from tests.test_pictures import png

        model = OldFile(path)
        self.assertTrue(model.config.consecutive_places)
        self.assertEqual(model.config.places, (2, 3, 3))
        self.assertLess(model.prove(), 1e-11)
        image = png(self.folder / "grid.png", 168, 140)
        message = dict(role="user", content=[image, dict(type="text", text="\nLayout Detection:")])
        cpu = lm.Backend.CPU(thread_count=1)
        with lm.Engine(str(path), backend=cpu, vision_backend=cpu, max_num_images=1,
                       max_vision_tokens_per_image=30, cache_dir=":nocache") as engine:
            with engine.create_conversation(visual_token_budget=30) as talk:
                self.assertIn("<|vision_start|><|image_pad|><|vision_end|>\nLayout Detection:", talk.render_message_to_string(message))
                talk.send_message(message, max_output_tokens=1)

    def test_a_page_reader_gets_the_cells_of_its_page(self):
        from argparse import Namespace
        from fast import minicpm_eye

        outer, path = {"model_type": "qwen2_vl"}, self.folder / "tokenizer.json"
        a = Namespace(automatic_cells=True, picture_cells=(196,))
        for words, cells in (({"<|txt_contd|>": 5}, (1369,)), ({"<|image_pad|>": 5}, (196,))):
            path.write_text(json.dumps({"added_tokens": [{"id": i, "content": w} for w, i in words.items()]}))
            self.assertEqual(minicpm_eye.budgets(a, outer, self.folder), cells)
            self.assertEqual(minicpm_eye.budgets(Namespace(automatic_cells=False, picture_cells=(784,)), outer, self.folder), (784,))

    def test_pictures(self):
        for kind in KINDS:
            for nested in (False, True):
                with self.subTest(kind=kind, nested=nested):
                    self.write(kind, nested, True)

    def test_text(self):
        for kind in KINDS:
            for nested in (False, True):
                with self.subTest(kind=kind, nested=nested):
                    self.write(kind, nested, False)


class Proof(Folder):
    def graph(self, c, weights):
        path = self.folder / "eye.tflite"
        with path.open("wb") as stream:
            stream.writelines(qwen_graph.encoder(c, weights).graph())
        return path

    def test_cells_and_scores(self):
        for kind in KINDS:
            gated = kind == "qwen2_5_vl"
            c, weights, data = small(self.folder, kind, gated)
            rgb = check_pictures.pixels(c, 5, 6)
            expected = cells(weights, rgb, gated)
            np.testing.assert_allclose(check_qwen_eye.reference(c, weights, rgb, False), expected, atol=1e-7)
            path = self.graph(replace(c, bits=16), weights)
            images, xy = check_pictures.inputs(c, rgb, 5, 6)
            rows = check_pictures.opened([path], 1, lambda pool, run: run(images=images, positions_xy=xy)["features"][0])
            self.assertLess(check_pictures.error(rows[:, :-4], expected), .003)
            original = read_hf.read_model(self.folder, 64)
            config = pictures.Pictures(self.folder).positioned({}, original.config, c)
            table = original.weights["embed"].rows(17, 2)
            prompt = np.vstack([np.pad(table[0], (0, 4)), rows, np.pad(table[1], (0, 4))])
            want = logits(data, rows[:, :-4], 5, 6)
            for cuts in ([32], [8, 16, 8]):
                got = graph_scores(config, original, prompt, cuts, 19)
                np.testing.assert_allclose(got, want[np.cumsum([*cuts, 1])-1], atol=2e-6, rtol=0)

    def test_interleaved(self):
        from fast.prove_new import prove_graph
        from tests.test_writer import random_weights

        c, _, _ = small(self.folder, "qwen2_vl", True)
        config = pictures.Pictures(self.folder).positioned({}, read_hf.read_model(self.folder, 64).config, c)
        with patch.object(places, "axes", return_value=np.arange(8) % 3):
            graph = decoder.write_graph(config, dict(prompt=dict(end="logits")), [8, 1])
            with self.assertRaises(Refused):
                prove_graph(graph, config, random_weights(config))

    def test_order_of_a_subtraction(self):
        """A GPU exchanges the sides of a list of whole numbers minus a computed one of the same shape, and a CPU does not show it."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                c, weights, _ = small(self.folder, kind, kind == "qwen2_5_vl")
                model = Model(Source(self.graph(c, weights)))
                graphs = [model.signature(name).graph for name, _ in c.graphs()]
                whole = [op for graph in graphs for op in graph.operators if op.kind == "SUB" and op.outputs[0].type in ("INT32", "INT64")]
                self.assertEqual([op.outputs[0].shape for op in whole if op.inputs[0].place and op.inputs[1].shape == op.outputs[0].shape], [])
                self.assertTrue(any(op.kind == "FLOOR_DIV" for graph in graphs for op in graph.operators) or kind == "qwen2_vl")

    def test_encoder_faults(self):
        c, weights, _ = small(self.folder, "qwen2_5_vl", True)
        angles, order, merge = qwen_graph.angles, qwen_graph.window_order, qwen_graph.merge_rows

        def unordered(g, c, *args):
            take, _, mask = order(g, c, *args)
            return take, g.integers(range(c.cells)), mask

        def swapped(g, c, weights, state, name):
            indices = np.arange(4*c.cells).reshape(-1, 4)[:, [0, 2, 1, 3]]
            return merge(g, c, weights, g.gather(state, g.integers(indices.ravel()), 1), name)

        for key, fault in (
            ("angles", lambda g, c, x, y: angles(g, c, y, x)),
            ("window_order", lambda *args: None),
            ("window_order", unordered),
            ("still", lambda kernel: 2 * kernel.sum(2)),
            ("merge_rows", swapped),
        ):
            with self.subTest(key=key, fault=fault), patch.object(qwen_graph, key, fault):
                path = self.graph(c, weights)
                with self.assertRaisesRegex(Refused, "encoder .*unexplained"):
                    check_qwen_eye.verify(c, weights, [path], 1)

    def test_settings(self):
        small(self.folder, "qwen2_5_vl", False)
        path = self.folder / "config.json"
        raw = json.loads(path.read_text())
        config = read_hf.read_settings(self.folder)[2]
        for key, value in (("window_size", 56), ("fullatt_block_indexes", [2]), ("hidden_act", "gelu"),
                           ("in_chans", 1), ("unknown_gain", 3), ("temporal_patch_size", 1)):
            path.write_text(json.dumps(raw | dict(vision_config=raw["vision_config"] | {key: value})))
            with self.assertRaisesRegex(Refused, key):
                qwen_eye.settings(self.folder, config, 12, 8)
        for key, value in (("mrope_section", [2, 3, 2]), ("mrope_interleaved", True), ("type", "yarn")):
            path.write_text(json.dumps(raw | dict(rope_scaling=raw["rope_scaling"] | {key: value})))
            with self.assertRaises(Refused):
                read_hf.read_settings(self.folder)
        path.write_text(json.dumps(raw))
        sizes = dict(min_pixels=50176, max_pixels=1605632)
        (self.folder / "preprocessor_config.json").write_text(json.dumps(IMAGE | sizes))
        self.assertEqual(len(qwen_eye.settings(self.folder, config, 2048, 8, (64, 784)).graphs()), 3)
        with self.assertRaisesRegex(Refused, "min_pixels"):
            qwen_eye.settings(self.folder, config, 784, 8, (63,))
        sizes["max_pixels"] = 784*100
        (self.folder / "preprocessor_config.json").write_text(json.dumps(IMAGE | sizes))
        with self.assertRaisesRegex(Refused, "max_pixels"):
            qwen_eye.settings(self.folder, config, 101, 8)

    def test_repeated_settings(self):
        # MinerU repeats the old decoder settings around text_config and keeps the flat tensor names.
        small(self.folder, "qwen2_vl", False)
        path = self.folder / "config.json"
        raw = json.loads(path.read_text())
        text = {k: v for k, v in raw.items() if not k.startswith(("vision_", "image_"))}
        text.update(max_position_embeddings=512, sliding_window=None, layer_types=["full_attention"]*4)
        path.write_text(json.dumps(raw | dict(text_config=text)))
        self.assertEqual(read_hf.read_model(self.folder, 512).config.cache, 512)
        with self.assertRaises(Unusable):
            read_hf.read_settings(self.folder, 516)
        text["rms_norm_eps"] = .01
        path.write_text(json.dumps(raw | dict(text_config=text)))
        with self.assertRaisesRegex(Refused, "rms_norm_eps"):
            read_hf.read_settings(self.folder)
        path.write_text(json.dumps(raw | dict(text_config=dict(model_type="qwen2_vl"))))  # the library takes its own defaults then
        with self.assertRaisesRegex(Refused, "outside text_config only"):
            read_hf.read_settings(self.folder)
        for key, same in (("use_sliding_window", False), ("num_key_value_heads", raw["num_attention_heads"])):
            counts = []
            for value in (None, same):
                path.write_text(json.dumps(raw | {key: value}))
                counts.append(read_hf.read_settings(self.folder)[2].kv_heads)
            self.assertEqual(*counts)

    def test_tiled_windows(self):
        from fast import check_picture_numbers

        c, weights, _ = small(self.folder, "qwen2_5_vl", False)
        c = replace(c, forms=frozenset(["picture_tiles.small", "picture_rotation.shared", "picture_patches.one_filter"]))
        path = self.graph(c, weights)
        checks = check_qwen_eye.verify(c, weights, [path], 1)
        self.assertLess(max(item["unexplained"] for item in checks), 1e-5)
        self.assertEqual(check_picture_numbers.fit(c, path).divisor, 1)

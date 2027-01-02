"""Read the released layouts and check the bytes of small files against expanded attention."""
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_moon, check_rounding, hf_config, metadata, moon_eye, moon_graph, pixtral, read_hf
from fast.container import Container
from fast.errors import Refused
from fast.old_graph import Model
from tests.latent_plain import logits
from tests.moon_model import checkpoint, headers, published
from tests.test_granite import execute, stored
from tests.test_original import Folder, run_model

V2, KIMI = "deepseek_v2", "kimi_vl"


def eye(folder, outer, grid=(2, 3), bits=8):
    a = SimpleNamespace(automatic_cells=True, picture_grid=grid, picture_bits=bits, picture_forms=frozenset())
    return moon_eye.settings(folder, hf_config.to_config(outer, 256), a, outer)


class Headers(Folder):
    def test_published(self):
        for kind in (V2, KIMI):
            with self.subTest(kind=kind):
                outer = headers(self.folder, kind)
                original = read_hf.read_model(self.folder, 256)
                c = original.config
                self.assertEqual(c, check_checkpoint.original(self.folder, 256).config)
                found, extra, _, _, tied = check_rounding._original(self.folder)
                self.assertFalse(extra or tied)
                self.assertEqual(found[26, "expert weights"].mixture, c.mixture)
                self.assertEqual((c.layers, c.shared_width, c.head_dim), (27, 2816, 576))
                self.assertEqual((c.mixture.experts, c.mixture.chosen, c.mixture.bias), (64, 6, kind == KIMI))
                self.assertIsNone(c.latent.query)
                if kind == V2:
                    self.assertEqual(c.mixture.shares, "all")
                    self.assertEqual(c.rope_gain, 1)
                    self.assertAlmostEqual(c.q_scale, (1+.0707*math.log(40))**2/math.sqrt(192))
                else:
                    self.assertEqual(c.mixture.total, 2.446)
                    v = eye(self.folder, outer, (32, 32))
                    bank = pixtral.Weights(v, read_hf.read_tensors(self.folder))
                    self.assertEqual(len(bank.entries), 335)
                    self.assertEqual(v.image, (896, 896))
                    with self.assertRaisesRegex(Refused, "tokenizer.json.*tiktoken.model"):
                        metadata.describe(self.folder, c)

    def test_settings(self):
        for kind in (V2, KIMI):
            outer = published(self.folder, kind)
            text = outer.get("text_config", outer)
            invalid = dict(ep_size=2, mystery=None, n_group=2, topk_group=2, scoring_func="relu", norm_topk_prob=1, topk_method="other",
                           rope_interleave=False, moe_layer_freq=0, attention_bias=True, q_lora_rank=0, routed_scaling_factor=-1,
                           some_new_norm="wrong", num_experts_per_tok=65)
            for key, value in invalid.items():
                changed = text | {key: value}
                for read in (hf_config.to_config, check_checkpoint.dimensions):
                    with self.subTest(kind=kind, key=key, read=read), self.assertRaises(Refused):
                        read(outer | dict(text_config=changed) if kind == KIMI else changed, 256)
        for grid in ((255, 255), (1, 256)):
            with self.assertRaises(Refused):
                eye(self.folder, outer, grid)
        for key, value in dict(merge_kernel_size=[1, 4], hidden_size=33, model_type="other", use_bias=False).items():
            with self.assertRaises(Refused):
                eye(self.folder, outer | dict(vision_config=outer["vision_config"] | {key: value}))
        path = self.folder / "preprocessor_config.json"
        image = json.loads(path.read_text())
        for key, value in dict(pad_input=False, patch_size=16, in_token_limit=8192, image_std=[1]*3, extra=True).items():
            path.write_text(json.dumps(image | {key: value}))
            with self.assertRaisesRegex(Refused, key):
                eye(self.folder, outer)

    def test_alternate_routing(self):
        for kind in (V2, KIMI):
            outer = published(self.folder, kind)
            text = outer.get("text_config", outer)
            for read in (hf_config.to_config, check_checkpoint.dimensions):
                def config(**changes):
                    changed = text | changes
                    return read(outer | dict(text_config=changed) if kind == KIMI else changed, 256)

                with self.subTest(kind=kind, read=read):
                    self.assertEqual(config(auto_map=None, quantization_config=None, router_aux_loss_coef=None), config())
                for key, value in dict(moe_layer_freq=2, n_shared_experts=None, max_window_layers=1).items():
                    with self.subTest(kind=kind, read=read, key=key):
                        c = config(**{key: value})
                        if key == "moe_layer_freq":
                            self.assertEqual(c.expert_layers, tuple(range(2, 27, 2)))
                            self.assertEqual(c.shared_layers, c.expert_layers)
                        elif key == "n_shared_experts":
                            self.assertEqual((c.shared_layers, c.shared_width), ((), 0))
                        else:
                            self.assertEqual(c, config())
                with self.subTest(kind=kind, read=read):
                    if kind == V2:
                        self.assertEqual(config(topk_method="group_limited_greedy"), config())
                        self.assertEqual(config(norm_topk_prob=True, routed_scaling_factor=0), config(norm_topk_prob=True))
                    else:
                        with self.assertRaisesRegex(Refused, "topk_method"):
                            config(topk_method="group_limited_greedy")
                        self.assertFalse(config(topk_method="greedy").mixture.bias)
                        for change in (dict(num_experts_per_tok=1), dict(norm_topk_prob=False)):
                            m = config(**change).mixture
                            self.assertEqual((m.bias, m.total, m.share_scale), (True, 0, 2.446))

    def test_tiny_sigmoids(self):
        from fast.grouped_experts import choice

        outer = published(self.folder, KIMI)
        for read in (hf_config.to_config, check_checkpoint.dimensions):
            m = read(outer, 256).mixture
            _, weights = choice(np.full((1, 64), -60.), m, np.zeros(64))
            expected = 6 / (1 + math.exp(60))
            self.assertAlmostEqual(weights.sum(), 2.446 * expected / (expected + 1e-20))

    def test_generation_prompt(self):
        checkpoint(self.folder, V2)
        c = read_hf.read_model(self.folder, 256).config
        path = self.folder / "chat_template.jinja"
        template = path.read_text()
        for source in (template, template[template.index("{{- bos_token"):]):
            path.write_text(source)
            _, _, chat = metadata.describe(self.folder, c)
            messages = [dict(role="user", content="Hello")]
            history = chat.prompt(messages, add_generation_prompt=False)
            self.assertEqual(chat.prompt(messages), history + "Assistant:")

    def test_yarn_defaults(self):
        raw = published(self.folder, V2)
        for read in (hf_config.to_config, check_checkpoint.dimensions):
            rope = dict(raw["rope_scaling"])
            del rope["original_max_position_embeddings"]
            self.assertEqual(read(raw | dict(rope_scaling=rope), 256), read(raw, 256))
            for nested in (rope, raw["rope_scaling"]):
                with self.subTest(read=read, nested=nested):
                    self.assertEqual(read(raw | dict(rope_scaling=nested, original_max_position_embeddings=2048), 256), read(raw, 256))
            for bad in (None, "40", False, -1):
                with self.assertRaises(Refused):
                    read(raw | dict(rope_scaling=rope | dict(factor=bad)), 256)

    def test_top_one_and_unequal_gains(self):
        raw = published(self.folder, V2)
        for one, all_dim in ((.707, 0), (0, 1), (.5, .25)):
            c = raw | dict(norm_topk_prob=True, num_experts_per_tok=1, routed_scaling_factor=2.,
                           rope_scaling=raw["rope_scaling"] | dict(mscale=one, mscale_all_dim=all_dim))
            for read in (hf_config.to_config, check_checkpoint.dimensions):
                x = read(c, 256)
                self.assertEqual((x.mixture.shares, x.mixture.share_scale), ("all", 2.))
                log = math.log(40) / 10
                self.assertAlmostEqual(x.rope_gain, (1+one*log)/(1+all_dim*log))
                self.assertAlmostEqual(x.q_scale, (1+all_dim*log)**2/math.sqrt(192))


def decoder(path):
    box = Container(path)
    for section in box.sections:
        if section.kind == "TFLiteModel":
            graph = Model(box.source, section.begin, lambda group: box.weights_of(section.model_type))
            if "decode" in graph.signature_names:
                return graph


class Written(Folder):
    def build(self, kind, **settings):
        c, weights = checkpoint(self.folder, kind, **settings)
        out = self.folder / "new.litertlm"
        code, result = run_model(self.folder, out, "--bits", 8, "--context", 256, "--prompt-lengths", "64,8", "--threads", 1)
        self.assertEqual(code, 0, result)
        ids = np.random.default_rng(59).integers(3, 259, 73)
        target = logits(c, weights, ids)
        graph = decoder(out)
        worst = 0.
        for n in (1, 5, 70):
            for size in (8, 64):
                for prefix in (n, n+1):
                    actual = list(execute(graph, ids, prefix, size))
                    expected = target[prefix-1:prefix+2]
                    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
                    worst = max(worst, abs(actual-expected).max())
        print(kind, c["q_lora_rank"], "maximum logit error", worst)
        return graph, ids, target

    def test_rank(self):
        self.build(V2, q_lora_rank=24, norm_topk_prob=True)

    def test_direct(self):
        graph, ids, target = self.build(V2)

        def lost_scale(tensor):
            if tensor.type == "FLOAT32" and tensor.place and math.prod(tensor.shape) == 1 and tensor.values().item() == 1.5:
                return np.ones(tensor.shape)
            return stored(tensor)

        wrong = list(execute(graph, ids, 70, 8, weights=lost_scale))
        with self.assertRaises(AssertionError):
            np.testing.assert_allclose(wrong, target[69:72], atol=2e-6, rtol=2e-6)

    def test_kimi(self):
        from fast import simulate
        from fast.experts import branches

        graph, ids, target = self.build(KIMI)
        part = branches(graph.signature("decode"))[0]
        part.inputs, part.outputs = part.router.outputs, part.routed
        part.operators = part.operators[1:-1]
        scores = np.full(part.inputs[0].shape, -60., "f4")
        shares, _ = simulate.run(part, [scores], stored, single=True)
        prob = 1 / (1 + math.exp(60))
        np.testing.assert_allclose(shares, 2.446 * prob / (3 * prob + 1e-20), rtol=1e-6)

        def lost_bias(tensor):
            if tensor.name.endswith("expert_bias"):
                return np.zeros(tensor.shape)
            return stored(tensor)

        def exchanged_halves(tensor):
            value = stored(tensor)
            if tensor.name.endswith("0.kv"):
                value = np.roll(value, 8, axis=0)
            return value

        for fault in (lost_bias, exchanged_halves):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                wrong = list(execute(graph, ids, 70, 8, weights=fault))
                np.testing.assert_allclose(wrong, target[69:72], atol=2e-6, rtol=2e-6)

    def test_alternating(self):
        self.build(V2, topk_method="group_limited_greedy", first_k_dense_replace=0, moe_layer_freq=2, n_shared_experts=None)

    def test_greedy(self):
        self.build(KIMI, topk_method="greedy", first_k_dense_replace=0, moe_layer_freq=2, n_shared_experts=None)

    def test_unnormalized(self):
        self.build(KIMI, norm_topk_prob=False)

    def test_top_one(self):
        self.build(KIMI, topk_method="greedy", num_experts_per_tok=1)

    def test_pictures(self):
        checkpoint(self.folder, KIMI)
        path = self.folder / "picture.litertlm"
        code, log = run_model(self.folder, path, "--pictures", "--picture-grid", "2x3", "--bits", 8,
                              "--context", 256, "--prompt-lengths", "64,8", "--threads", 1)
        self.assertEqual(code, 0, log)
        self.assertIn("stretches", log)
        self.assertIn("unexplained", log)
        box = Container(path)
        section = next(s for s in box.sections if s.kind == "LlmMetadataProto")
        meta = metadata.LlmMetadata.FromString(bytes(box.data(section)))
        model = meta.llm_model_type.generic_model
        self.assertEqual((model.image_tensor_height, model.image_tensor_width), (56, 84))
        self.assertIn("<|media_content|>", meta.jinja_prompt_template)

        import litert_lm as lm
        from tests.test_pictures import png

        cpu = lm.Backend.CPU(thread_count=1)
        with lm.Engine(str(path), backend=cpu, vision_backend=cpu, max_num_images=1, cache_dir=str(self.folder)) as engine:
            for width, height in ((84, 56), (81, 37)):
                with engine.create_conversation() as talk:
                    image = png(self.folder / f"{width}.png", width, height)
                    message = dict(role="user", content=[image, dict(type="text", text="Hello")])
                    prompt = talk.render_message_to_string(message)
                    self.assertIn("<|media_start|>image<|media_content|><|image_pad|><|media_end|>", prompt)
                    talk.send_message(message, max_output_tokens=1)


class Pictures(Folder):
    def test_table(self):
        table = np.random.default_rng(578).normal(size=(64, 64, 4)).astype("f4")
        for h, w in ((64, 64), (2, 4), (30, 70), (82, 16)):
            plain = check_moon.interpolate(check_moon.interpolate(table, h).swapaxes(0, 1), w).swapaxes(0, 1)
            np.testing.assert_allclose(moon_graph.stretch(table, h, w), plain, atol=2e-7, rtol=1e-7)

    def test_padding_past_patch_limit(self):
        outer = published(self.folder, KIMI)
        for h, w, grid in ((900, 900, (33, 33)), (900, 896, (33, 32)), (14, 7140, (1, 255))):
            with self.subTest(grid=grid):
                rgb = np.ones((h, w, 3), "u1")
                result = moon_eye.prepare_picture(rgb, grid)
                self.assertEqual(result.shape[:2], eye(self.folder, outer, grid).image)
                self.assertTrue(result[:h, :w].all())
                self.assertFalse(result[h:].any() or result[:, w:].any())
        with self.assertRaises(Refused):
            moon_eye.prepare_picture(np.ones((14, 7141, 3), "u1"), (1, 256))

    def test_padding(self):
        rgb = np.full((37, 81, 3), 255, dtype="u1")
        result = moon_eye.prepare_picture(rgb, (2, 3))
        self.assertEqual(result.shape, (56, 84, 3))
        self.assertTrue((result[:37, :81] == 255).all())
        self.assertFalse(result[37:].any() or result[:, 81:].any())
        large = np.full((980, 980, 3), 128, dtype="u1")
        resized = moon_eye.prepare_picture(large, (32, 32))
        self.assertEqual(resized.shape, (896, 896, 3))
        self.assertTrue((resized == 128).all())
        with self.assertRaises(Refused):
            moon_eye.prepare_picture(rgb, (3, 2))

    def test_unmasked_scores(self):
        checkpoint(self.folder, KIMI)
        c = eye(self.folder, json.loads((self.folder / "config.json").read_text()), bits=16)
        source = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        weights = {key: source[key] for key, _ in c.shapes()}
        name = moon_eye.ENCODER + "blocks.0.wqkv"
        weights[name + ".weight"] = np.zeros_like(weights[name + ".weight"])
        weights[name + ".bias"] = np.repeat([200., -200., 0.], c.hidden).astype("f4")
        path = self.folder / "eye"
        path.write_bytes(b"".join(moon_graph.encoder(c, weights).graph()))
        row, = check_moon.verify(c, weights, [path], 1)
        self.assertLess(row["lowest_score"], -10000)
        q = np.full((1, c.hidden), 200.)
        with self.assertRaisesRegex(Refused, "mask"):
            check_moon.attend(q, -q, q, np.ones((1, c.head//2)), c, lowest=[])

    def test_bad_graphs(self):
        checkpoint(self.folder, KIMI)
        outer = json.loads((self.folder / "config.json").read_text())
        c = eye(self.folder, outer, (3, 5), 16)
        weights = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        path = self.folder / "encoder.tflite"

        def verify():
            model = moon_graph.encoder(c, weights)
            with path.open("wb") as stream:
                stream.writelines(model.graph())
            check_moon.verify(c, weights, [path], 1)

        verify()
        stretch, rotate = moon_graph.stretch, moon_graph.pg.rotate
        from fast.graph import Graph
        add = Graph.add

        def residual(g, x, y):
            if g.shapes[x] == g.shapes[y] == [1, 4*c.cells, c.hidden] and not g.sub.tensors[y].buffer:
                if hasattr(g, "previous"):
                    return add(g, g.previous, y)
                g.previous = x
            return add(g, x, y)

        for fault in (patch.object(moon_graph, "stretch", lambda *args: np.roll(stretch(*args), 1, 0)),
                      patch.object(moon_graph.pg, "rotate", lambda *args: args[0].multiply(rotate(*args), args[0].number(2., [1]*4))),
                      patch.object(Graph, "add", residual)):
            with self.subTest(fault=fault), fault, self.assertRaisesRegex(Refused, "unexplained"):
                verify()

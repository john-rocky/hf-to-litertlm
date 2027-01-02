"""The picture tower of Qwen 3.5: small random checkpoints, the graph against the original weights, and pictures through the CPU runtime."""
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np

from fast import check_qwen_eye, picture_graph, pictures, pixtral, qwen_eye, qwen_graph as graph, read_hf
from fast.check_file import File
from fast.check_pictures import grids
from fast.check_rounding import compare_with_original
from fast.container import Container
from fast.errors import Refused, Unusable
from tests.picture_model import checkpoint, save
from tests.test_original import Folder, run_model
from tests.test_pictures import png, split_words

VISION = dict(model_type="qwen3_5", depth=2, hidden_size=32, num_heads=2, intermediate_size=48, hidden_act="gelu_pytorch_tanh", in_channels=3, patch_size=8,
              spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=36, out_hidden_size=64, deepstack_visual_indexes=[], initializer_range=.02)
IMAGE = dict(image_mean=[.5, .5, .5], image_std=[.5, .5, .5], patch_size=8, temporal_patch_size=2, merge_size=2, image_processor_type="Qwen2VLImageProcessorFast",
             size=dict(longest_edge=16777216, shortest_edge=65536))
WORDS = dict(image_token="<|image_pad|>", image_break_token="<|vision_start|>", image_end_token="<|vision_end|>")
TEMPLATE = """{%- for m in messages -%}
    {{- '[INST]' + m.role + '\\n' -}}
    {%- if m.content is string -%}
        {{- m.content -}}
    {%- else -%}
        {%- for item in m.content -%}
            {%- if 'image' in item or item.type == 'image' -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- else -%}
                {{- item.text -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {{- '[/INST]\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '[INST]assistant\\n' -}}{%- endif -%}"""


def eye(vision=VISION):
    c = qwen_eye.Vision(vision["hidden_size"], vision["intermediate_size"], vision["depth"], vision["num_heads"], vision["patch_size"],
                        int(vision["num_position_embeddings"]**.5), 1e4, vision["out_hidden_size"], (.5,)*3, (.5,)*3, 5, 24, 8)
    rng = np.random.default_rng(71)
    data = {}
    for name, shape in c.shapes():
        if name.endswith("bias"):
            data[name] = rng.normal(0, .2, shape)
        elif len(shape) == 1:
            data[name] = rng.uniform(.8, 1.2, shape)
        else:
            data[name] = rng.normal(0, .7 / np.sqrt(shape[-1] if name.endswith("pos_embed.weight") else np.prod(shape[1:])), shape)
    return c, {name: x.astype("<f4") for name, x in data.items()}


def small(folder, vision=VISION, image=IMAGE, **changes):
    config, data = checkpoint(folder, "qwen3_5_text", processor=dict(image_processor={}) | WORDS, template=TEMPLATE, static=False)
    config["text_config"]["rms_norm_eps"] = 1e-6
    data = {"model.language_model." + k.removeprefix("language_model.model."): x for k, x in data.items() if k.startswith("language_model.")}
    for name, x in eye(vision)[1].items():
        data["model." + name] = "BF16", (x.view("<u4") >> 16).astype("<u2")
    config = dict(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"], text_config=config["text_config"], vision_config=vision,
                  image_token_id=5, video_token_id=7, vision_start_token_id=6, vision_end_token_id=4, tie_word_embeddings=True) | changes
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "processor_config.json").write_text(json.dumps(dict(image_processor=image, processor_class="Qwen3VLProcessor")))
    save(folder, data)
    return config, data


class Written(Folder):
    def test_file_and_the_runtime(self):
        small(self.folder)
        for cells, words, checks in (("12", "pictures  12 cells", 6), ("12,2,4", "pictures  2, 4 or 12 cells", 14)):
            with self.subTest(cells=cells):
                self.written(cells, words, checks)

    def written(self, cells, words, checks):
        import litert_lm as lm

        dest, report = self.folder / f"result{len(cells)}.litertlm", self.folder / f"report{len(cells)}.json"
        status, said = run_model(self.folder, dest, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", cells, "--json", report)
        self.assertEqual(status, 0, said)
        self.assertIn(words, said)
        self.assertIn("one per cell, 9 for 3 by 3 cells, at most 12 per picture", said)
        self.assertIn("The file includes its picture encoder.", said)
        rows = json.loads(report.read_text())["pictures"]["checks"]
        self.assertEqual(len(rows), checks)
        self.assertTrue(all(np.isfinite(row["lowest_score"]) for row in rows))
        self.assertEqual({row["cells"] for row in rows if row["tokens"] == 1}, set(map(int, cells.split(","))))
        check = compare_with_original(File(dest), self.folder, 1)
        self.assertTrue(check.passed, check.sentence)
        box = Container(dest)
        self.assertEqual({s.model_type for s in box.sections if s.kind == "TFLiteModel"}, {"tf_lite_prefill_decode", "tf_lite_embedder", pictures.ENCODER})
        cpu = lm.Backend.CPU(thread_count=1)
        with lm.Engine(str(dest), backend=cpu, vision_backend=cpu, max_num_images=2, cache_dir=str(self.folder)) as engine:
            split_words(self, engine, png(self.folder / "small.png", 32, 32))
            for images in ([png(self.folder / "row.png", 100, 20)], [png(self.folder / "a.png", 30, 40), png(self.folder / "b.png", 50, 50)], []):
                with engine.create_conversation() as talk:
                    message = dict(role="user", content=[*images, dict(type="text", text="Hello <|image_pad|>")])
                    prompt = talk.render_message_to_string(message)
                    self.assertEqual(prompt, "[INST]user\n" +
                                     "<|vision_start|><|image_pad|><|vision_end|>"*len(images) + "Hello < |image_pad|>[/INST]\n[INST]assistant\n")
                    talk.send_message(message, max_output_tokens=1)

    def test_minimum_cells(self):
        from argparse import Namespace
        from fast.minicpm_eye import budgets

        args = Namespace(automatic_cells=True, picture_cells=(196,))
        flat = self.folder / "preprocessor_config.json"
        nested = self.folder / "processor_config.json"
        flat.write_text(json.dumps(dict(min_pixels=223*28**2+1, patch_size=14, merge_size=2)))
        self.assertEqual(qwen_eye.least_cells(self.folder, {}), 224)
        self.assertEqual(budgets(args, dict(model_type="qwen2_5_vl"), self.folder), (224,))
        for first, second in ((224, 240), (240, 224)):
            image = IMAGE | dict(patch_size=14, min_pixels=first*28**2, size=dict(shortest_edge=second*28**2))
            nested.write_text(json.dumps(dict(image_processor=image)))
            cells = budgets(args, dict(model_type="qwen2_5_vl"), self.folder)
            self.assertEqual(cells, (240,))
            qwen_eye.processor(self.folder, 14, "qwen2_5_vl", cells)
            with self.assertRaisesRegex(Refused, "picture-cells"):
                qwen_eye.processor(self.folder, 14, "qwen2_5_vl", (239,))
        nested.write_text(json.dumps(dict(image_processor=dict(size=dict(shortest_edge=225*32**2), patch_size=16))))
        self.assertEqual(qwen_eye.least_cells(self.folder, {}), 225)
        self.assertEqual(budgets(args, dict(model_type="qwen3_vl"), self.folder), (225,))
        nested.write_text(json.dumps(dict(image_processor=dict(patch_size=16))))
        self.assertEqual(qwen_eye.least_cells(self.folder, {}), 0)
        nested.write_text("[]")
        with self.assertRaisesRegex((Unusable, Refused), "processor_config"):
            qwen_eye.least_cells(self.folder, {})

    def test_explicit_defaults(self):
        vision = VISION | dict(head_dim=16, num_attention_heads=2, attention_dropout=0, layer_norm_eps=1e-6, deepstack_visual_indexes=[1])
        small(self.folder, vision)
        c = qwen_eye.settings(self.folder, read_hf.read_settings(self.folder)[2], 12, 8)
        pixtral.Weights(c, read_hf.read_tensors(self.folder))
        self.assertEqual((c.head, c.heads, c.epsilon), (16, 2, 1e-6))

    def test_the_size_without_a_budget(self):
        """The runtime takes the size that the notes name, and opens a larger graph only for an engine that allows it."""
        import litert_lm as lm

        small(self.folder)
        dest, report = self.folder / "usual.litertlm", self.folder / "usual.json"
        run = lambda *more: run_model(self.folder, dest, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", "4,12", *more)
        with self.assertRaisesRegex(Unusable, "one of the sizes of --picture-cells: 4, 12"):
            run("--picture-default", 6)
        status, said = run("--picture-default", 4, "--json", report)
        self.assertEqual(status, 0, said)
        self.assertIn("a request that names no size takes 4 cells", said)
        self.assertEqual(json.loads(report.read_text())["pictures"]["default"], 4)
        self.assertIn("--picture-default 4", Container(dest).system["made_with"])
        cpu = lm.Backend.CPU(thread_count=1)
        square = dict(role="user", content=[png(self.folder / "square.png", 96, 96)])

        def places(budget=None, **settings):
            with lm.Engine(str(dest), backend=cpu, vision_backend=cpu, max_num_images=1, cache_dir=":nocache", **settings) as engine:
                with engine.create_conversation(visual_token_budget=budget) as talk:
                    talk.send_message(square, max_output_tokens=1)
                    return talk.token_count

        few = places()
        self.assertEqual(places(max_vision_tokens_per_image=12), few)
        self.assertEqual(places(12, max_vision_tokens_per_image=12) - few, 9 - 4)
        with self.assertRaisesRegex(Exception, "cannot be larger"):
            places(12)

    def test_refusals(self):
        dest = self.folder / "refused.litertlm"

        def refused(reason, change=lambda data: data, cells=12, vision=VISION, image=IMAGE, **changes):
            _, data = small(self.folder, **changes)
            config = json.loads((self.folder / "config.json").read_text())
            (self.folder / "config.json").write_text(json.dumps(config | dict(vision_config=vision)))
            (self.folder / "processor_config.json").write_text(json.dumps(dict(image_processor=image)))
            save(self.folder, change(data))
            before = set(self.folder.iterdir())
            with self.assertRaisesRegex(Refused, reason):
                run_model(self.folder, dest, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", cells)
            self.assertEqual(set(self.folder.iterdir()), before)

        for key, value in (("head_dim", 8), ("layer_norm_eps", .01), ("num_attention_heads", 4), ("attention_dropout", .1),
                           ("hidden_act", "silu"), ("temporal_patch_size", 1), ("num_position_embeddings", 35),
                           ("out_hidden_size", 32), ("skip_layer", 2), ("num_heads", 3), ("rope_type", "yarn")):
            refused(key, vision=VISION | ({"rope_parameters": {key: value}} if key == "rope_type" else {key: value}))
        for key, value in (("image_std", [1, 0, 1]), ("patch_size", 14), ("do_rescale", False), ("unseen", 1)):
            refused(key, image=IMAGE | {key: value})
        refused("at most 2,048 cells", cells=2049)
        refused("image_token_id", image_token_id=6)
        refused("vision_start_token_id", vision_start_token_id=4, vision_end_token_id=6)
        refused("vision_end_token_id", vision_end_token_id=8)
        refused("video_token_id", video_token_id=5)
        refused("vision_start_token_id", vision_start_token_id=6.)
        text = small(self.folder)[0]["text_config"]
        for sections in ([1, 1], [1, 1, 1, 1], [0, 0, 0], [1, -1, 2], [2, 1.9, 1], [True, 1, 2], [2, 3, 4], "123"):
            refused("mrope_section", text_config=text | dict(rope_parameters=text["rope_parameters"] | dict(mrope_section=sections)))
        refused("mrope_interleaved", text_config=text | dict(rope_parameters=text["rope_parameters"] | dict(mrope_interleaved=False)))
        refused("lacks visual.merger.norm.bias", lambda data: {k: x for k, x in data.items() if k != "model.visual.merger.norm.bias"})
        refused("Unexpected Qwen 3.5 weight", lambda data: data | {"model.visual.other": data["model.visual.merger.norm.bias"]})


class Graphs(Folder):
    def check(self, c, weights):
        path = self.folder / "encoder"
        with path.open("wb") as stream:
            stream.writelines(graph.encoder(c, weights).graph())
        return check_qwen_eye.verify(c, weights, [path], 1)

    def test_precisions_and_parts(self):
        c, weights = eye()
        for bits in (8, 16):
            rows = self.check(replace(c, bits=bits), weights)
            self.assertEqual([(r["width"], r["height"]) for r in rows], [(5, 1), (1, 24), (6, 4), (11, 2), (1, 1), (3, 2)])
            self.assertLess(max(r["unexplained"] for r in rows), 1e-5)
            self.assertLess(max(r["encoder"] for r in rows), .03 if bits == 8 else .002)
        with patch.object(picture_graph, "LARGEST_MAP", c.heads * 96 * 25):
            self.assertLess(max(r["unexplained"] for r in self.check(c, weights)), 1e-5)

    def test_low_scores(self):
        c, weights = eye()
        prefix = "visual.blocks.0.attn.qkv."
        weights[prefix + "weight"][:64] = 0
        bias = weights[prefix + "bias"]
        bias[:64] = 0
        for start in range(0, 32, 16):
            bias[[start, start+4]] = 208
            bias[[start+32, start+36]] = -208
        for forms in (frozenset(), frozenset(["picture_mask.in_scores"])):
            with self.assertRaisesRegex(Refused, "attention 0.*-10000"):
                self.check(replace(c, cells=25, smaller=(24,), forms=forms), weights)

    def test_half_step(self):
        c, weights = eye()
        kernel = weights[qwen_eye.PATCH]
        sign = np.sign(kernel[:, :, 0])
        kernel[:, :, 0] = .004921259824 * sign
        kernel[:, :, 1] = -2.28174035e-10 * sign
        kernel[:, 0, :, 0, 0] = [.25, 0]
        for forms in (frozenset(), frozenset(["picture_patches.one_filter"])):
            rows = self.check(replace(c, std=(.3,)*3, forms=forms), weights)
            self.assertLess(max(r["unexplained"] for r in rows), 1e-5)

    def test_lost_picture(self):
        c, weights = eye()
        for key in ("weight", "bias"):
            first = weights["visual.merger.linear_fc1." + key]
            first[1] = first[0]
            weights["visual.merger.linear_fc2." + key].fill(0)
        weights["visual.merger.linear_fc2.weight"][:, :2] = [1, -.997]
        with self.assertRaisesRegex(Refused, "8-bit.*do not carry the picture.*relative error 1"):
            self.check(c, weights)

    def test_several_sizes(self):
        c, weights = eye()
        several = replace(c, smaller=(6, 12))
        rows = self.check(several, weights)
        self.assertEqual([(r["width"], r["height"]) for r in rows], [grid[::-1] for n in (6, 12, 24) for grid in grids(n)])
        self.assertLess(max(r["unexplained"] for r in rows), 1e-5)
        size = lambda c: sum(map(len, graph.encoder(replace(c, bits=16), weights).graph()))
        stored = sum(np.prod(shape) for _, shape in c.shapes() if len(shape) > 1)
        self.assertLess(size(several) - size(replace(several, smaller=(6,))), stored)  # half of the matrices, which are stored once
        self.assertGreater(pictures.memory(several)["live_bytes"], pictures.memory(c)["live_bytes"])
        angles = graph.angles
        with patch.object(graph, "angles", lambda g, c, x, y: angles(g, c, *((y, x) if c.cells == 12 else (x, y)))), self.assertRaisesRegex(Refused, "encoder"):
            self.check(several, weights)

    def test_broken_graphs(self):
        c, weights = eye()
        angles, near, standing, share = graph.angles, graph.nearness, graph.standing, graph.share

        def places(change):
            def wrong(*given):
                mask, rows = standing(*given)
                return mask, change(rows)
            return wrong

        for key, wrong, reason in [
            ("angles", lambda g, c, x, y: angles(g, c, y, x), "encoder"),
            ("nearness", lambda g, c, cell, offsets, count: near(g, c, cell, (0, 0, 0, 0), count), "encoder"),
            ("share", lambda c: np.ones(3*c.hidden, "f4"), "encoder"),
            ("still", lambda kernel: kernel[:, :, 0], "encoder"),
            ("gelu", lambda g, x, exact: x, "encoder"),
            ("RIGHT", (0, 0, 1, 1), "encoder"),
            ("padding", lambda g, c, x: g.constant(np.zeros(4*c.cells), [1, 1, 1, 4*c.cells]), "unused cells"),
            ("standing", places(lambda rows: [rows[0], rows[2], rows[1], rows[3]]), "places"),
            ("standing", places(lambda rows: [*rows[:3], rows[0]]), "places"),
        ]:
            with self.subTest(fault=key), patch.object(graph, key, wrong), self.assertRaisesRegex(Refused, reason):
                self.check(c, weights)

    def test_real_sizes(self):
        """The numbers of the 4B model, without its weights."""
        c = replace(eye()[0], hidden=1024, inner=4096, layers=24, heads=16, patch=16, side=48, text=2560, cells=784)
        self.assertEqual((c.head, c.pixels, sum(1 for _ in c.shapes())), (64, 3072, 2 + 1 + 24*12 + 6))
        self.assertLess(pictures.memory(c)["attention_bytes"], 1 << 28)
        self.assertEqual(pixtral.Vision.short("model.visual.pos_embed.weight"), None)


class Original(Folder):
    def test_transformers(self):
        """Against the author's class, where the library is installed."""
        try:
            import torch
            from transformers.models.qwen3_5 import modeling_qwen3_5 as theirs
        except ImportError:
            self.skipTest("transformers with Qwen 3.5 is not installed")
        c, weights = eye()
        config = theirs.Qwen3_5VisionConfig(**{k: v for k, v in VISION.items() if k not in ("model_type", "deepstack_visual_indexes")})
        config._attn_implementation = "eager"
        model = theirs.Qwen3_5VisionModel(config).double().eval()
        model.load_state_dict({k.removeprefix("visual."): torch.tensor(x.astype("f8")) for k, x in weights.items()})
        from fast.check_pictures import pixels
        for height, width in ((4, 6), (1, 5), (7, 1)):
            rgb = pixels(c, height, width)
            p = c.patch
            x = (rgb / 127.5 - 1).reshape(height, 2, p, width, 2, p, 3).transpose(0, 3, 1, 4, 6, 2, 5).reshape(4*height*width, 3, 1, p, p).repeat(2, axis=2)
            with torch.no_grad():
                wanted = model(torch.tensor(x.reshape(len(x), -1)), torch.tensor([[1, 2*height, 2*width]])).pooler_output.numpy()
            np.testing.assert_allclose(check_qwen_eye.reference(c, weights, rgb, False), wanted, rtol=1e-5, atol=1e-6)

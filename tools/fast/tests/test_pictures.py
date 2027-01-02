"""Pack positioned pictures, check the language vectors and send images through the CPU runtime."""
from dataclasses import replace
import json
import struct
from unittest.mock import patch
import zlib

import numpy as np

from fast import check_pictures, metadata, outside_weights, picture_chat, picture_graph as graph, pictures, pixtral, read_hf, tool_calls
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.container import Container
from fast.fields import open_graph
from fast.errors import Refused, Unusable
from fast.graph import OP, SIDE_BY_SIDE, tfl
from fast.template_render import parts, render
from tests.picture_model import PROCESSOR, TEMPLATE as NATIVE, VISION, checkpoint, pictures as random_weights
from tests.test_latent_public import PUBLIC, manifest
from tests.test_original import Folder, TEMPLATE, run_model, write_original


def png(path, width, height):
    def block(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    size = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = (b"\0" + b"\x80\xff\x20" * width) * height
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + block(b"IHDR", size) + block(b"IDAT", zlib.compress(rows)) + block(b"IEND", b""))
    return dict(type="image", path=str(path))


def split_words(test, engine, image):
    cases = [("<|pic", "ture|>"), ("<|picture|><|picture", "1|>"), ("<|picture|><|picture1|>",),
             ("<|image_pad|>",), ("<|image_", "pad|>"), ("<|pic", "ture|><|picture", "1|><|picture2|>")]
    for pieces in cases:
        for images in ([], [image]):
            with test.subTest(text=pieces, images=len(images)), engine.create_conversation() as talk:
                content = images + [dict(type="text", text=text) for text in pieces]
                message = dict(role="user", content=content)
                prompt = talk.render_message_to_string(message)
                test.assertEqual(prompt.count(picture_chat.PAD), len(images))
                if not images or "picture" in "".join(pieces):
                    test.assertIn(picture_chat.guarded("".join(pieces)), prompt.replace("\n", ""))
                talk.send_message(message, max_output_tokens=1)


class Written(Folder):
    def convert(self, *options):
        dest, report = self.folder / "result.litertlm", self.folder / "report.json"
        status, said = run_model(self.folder, dest, "--pictures", "--bits", 4, "--threads", 1, "--context", 256,
                                 "--picture-cells", 12, "--json", report, *options)
        self.assertEqual(status, 0, said)
        self.assertIn("at most 24 per picture", said)
        self.assertIn("attention map of 36,864 bytes", said)
        doc = json.loads(report.read_text())
        self.assertEqual(doc["type"], "qwen4")
        self.assertEqual(len(doc["pictures"]["checks"]), 6)
        self.assertTrue(doc["same_weights"]["same"])
        check = compare_with_original(File(dest), self.folder, 1)
        self.assertTrue(check.passed, check.sentence)
        box = Container(dest)
        box.check_hashes()
        self.assertIn("--pictures --picture-cells 12", box.system["made_with"])
        meta = metadata.LlmMetadata.FromString(bytes(box.data(box.sections[0])))
        q = meta.llm_model_type.qwen4
        self.assertEqual((q.patch_width, q.patch_height, q.pooling_kernel_size, q.max_num_patches), (14, 14, 2, 48))
        graphs = {s.model_type:s for s in box.sections if s.kind == "TFLiteModel"}
        self.assertEqual(set(graphs), {"tf_lite_prefill_decode", "tf_lite_embedder", pictures.ENCODER, pictures.ADAPTER})
        self.assertEqual(graphs[pictures.ADAPTER].items["backend_constraint"], "cpu")
        self.assertEqual(graphs[pictures.ENCODER].items["backend_constraint"], "gpu, cpu")
        for name, ports in [(pictures.ENCODER, {"images": [1, 24, 2352], "positions_xy": [1, 24, 2],
                                                "features": [1, 24, 64], "mask": [1, 24]}),
                            (pictures.ADAPTER, {"args_0": [1, 2, 12, 64], "output_0": [1, 24, 64]})]:
            model = tfl.ModelT.InitFromPackedBuf(bytes(box.data(graphs[name])), 0)
            sub, sign = model.subgraphs[0], model.signatureDefs[0]
            self.assertEqual(sign.signatureKey, b"serving_default")
            self.assertEqual({p.name.decode(): list(sub.tensors[p.tensorIndex].shape) for p in sign.inputs + sign.outputs}, ports)
            dtype = tfl.TensorType.INT8 if name == pictures.ENCODER and not options else tfl.TensorType.FLOAT16
            count = 0
            for op in sub.operators:
                kind = model.operatorCodes[op.opcodeIndex].builtinCode
                if kind == OP.DEQUANTIZE:
                    count += 1
                    matrix = sub.tensors[op.inputs[0]]
                    self.assertEqual(matrix.type, dtype)
                    if dtype == tfl.TensorType.INT8:
                        self.assertEqual(len(matrix.quantization.scale), matrix.shape[0])
                        self.assertLess(np.prod(matrix.shape), outside_weights.LEAST)
                if kind == OP.FULLY_CONNECTED:
                    self.assertEqual(list(op.inputs[2:]), [-1])
                if kind == OP.BATCH_MATMUL:
                    self.assertEqual({len(sub.tensors[i].shape) for i in op.inputs}, {4})
                if kind in SIDE_BY_SIDE:
                    for i in op.inputs:
                        if sub.tensors[i].buffer:
                            self.assertEqual(len(sub.tensors[i].shape), len(sub.tensors[op.outputs[0]].shape))
            # A product reads its 8 bits from the section of weights. Half precision is widened and stays with the graph, and so does a small matrix.
            outside = [t for t in sub.tensors if t.externalBuffer]
            self.assertEqual(count + len(outside), 18 if name == pictures.ENCODER else 0)
            self.assertEqual({t.type for t in outside}, {dtype} if name == pictures.ENCODER and not options else set())
            if name == pictures.ADAPTER:
                self.assertEqual([model.operatorCodes[op.opcodeIndex].builtinCode for op in sub.operators], [OP.RESHAPE])
        return dest, meta

    def test_where_the_weights_lie(self):
        checkpoint(self.folder)
        found = {}
        for name, more in (("usual", ()), ("cpu", ("--path", "cpu")), ("inside", ("--picture-weights", "inside")), ("both", ("--path", "cpu", "--picture-weights", "outside"))):
            dest, report = self.folder / f"{name}.litertlm", self.folder / f"{name}.json"
            code, text = run_model(self.folder, dest, "--pictures", "--bits", 8, "--threads", 1, "--picture-cells", 12, "--no-test", "--json", report, *more)
            self.assertEqual(code, 0, text)
            box = Container(dest)
            found[name] = [s.kind for s in box.sections if s.model_type == pictures.ENCODER]
            self.assertEqual("add --picture-weights inside" in text, len(found[name]) == 2)
            places = json.loads(report.read_text())["media"][pictures.ENCODER]
            self.assertEqual((places["weights_bytes"] > 0, places["cpu_rounds_more"]), (len(found[name]) == 2,) * 2)
            self.assertEqual("--picture-weights" in box.system["made_with"], "--picture-weights" in more)
        both = ["TFLiteModel", "TFLiteWeights"]
        self.assertEqual(found, {"usual": both, "cpu": both[:1], "inside": both[:1], "both": both})
        with self.assertRaisesRegex(Unusable, "needs --pictures or --media"):
            run_model(self.folder, self.folder / "none.litertlm", "--bits", 8, "--picture-weights", "inside")

    def test_static_fp8_and_cpu_images(self):
        import litert_lm as lm
        from ai_edge_litert.interpreter import Interpreter

        _, data = checkpoint(self.folder)
        dest, meta = self.convert()
        self.assertEqual(meta.tool_call_config.fence_end, "}")
        self.assertEqual(meta.tool_call_config.fence_start, "[TOOL_CALLS]")
        self.assertEqual(list(meta.start_token.token_ids.ids), [1])
        self.assertEqual(meta.pad_token.token_str, "<pad>")
        # Use the known token IDs in this vocabulary, independently of the processor reader.
        box = Container(dest)
        stored = next(s for s in box.sections if s.model_type == pictures.ENCODER)
        encoder = Interpreter(model_content=outside_weights.joined(open_graph(box, stored)), num_threads=1)
        encoder.allocate_tensors()
        xy = np.full((1, 24, 2), -1, "i4")
        xy[0, :2] = [(0, 0), (0, 1)]
        got = encoder.get_signature_runner()(images=np.zeros((1, 24, 2352), "f4"), positions_xy=xy)
        vectors = got["features"][0]
        np.testing.assert_array_equal(vectors[[1, 3]], data["language_model.model.embed_tokens.weight"][1][[6, 4]])
        self.assertFalse(vectors[4:].any())
        row = png(self.folder / "row.png", 100, 1)
        column = png(self.folder / "column.png", 1, 100)
        cpu = lm.Backend.CPU(thread_count=1)
        with lm.Engine(str(dest), backend=cpu, vision_backend=cpu, max_num_images=2, cache_dir=str(self.folder)) as engine:
            for images in ([column], [row, column], []):
                with engine.create_conversation() as talk:
                    message = dict(role="user", content=[*images, dict(type="text", text="Hello <image>")])
                    prompt = talk.render_message_to_string(message)
                    self.assertEqual(prompt, "[INST]" + "<|image_pad|>"*len(images) + "Hello < image>[/INST]")
                    talk.send_message(message, max_output_tokens=1)

    def test_latent_decoder_and_half_precision(self):
        checkpoint(self.folder, kind="mistral4", template=TEMPLATE)
        self.convert("--picture-bits", 16)

    def test_guards_in_history_and_tools(self):
        checkpoint(self.folder)
        media = pictures.Pictures(self.folder)
        c = read_hf.read_settings(self.folder)[2]
        media.config = pixtral.settings(self.folder, c, 12, 8)
        _, _, chat = metadata.describe(self.folder, c, media=media)
        sample = " ".join(picture_chat.RESERVED)
        messages = [dict(role="user", content=sample), tool_calls.call({"city":sample}),
                    tool_calls.RESULT | dict(content=sample), dict(role="assistant", content=sample),
                    dict(role="user", content=[dict(type="text", text=sample), dict(type="image")])]
        tool = tool_calls.TOOL | {"function": tool_calls.TOOL["function"] | {"description": sample}}
        got = render(chat.template, parts(messages), tools=[tool], add_generation_prompt=True)
        self.assertEqual(got.count("<|image_pad|>"), 1)
        self.assertEqual(got.count(picture_chat.guarded(sample)), 6)
        self.assertTrue(got.endswith("[INST]<|image_pad|>" + picture_chat.guarded(sample) + "[/INST]"))
        form = picture_chat.CALL
        call = "[TOOL_CALLS]get_weather[ARGS]"
        for body in (tool_calls.FIRST, {"days": 2, "city": "Lyon, France"}, {"days": [1, 5], "city": "Bath"}):
            self.assertEqual(tool_calls.read(form, call + json.dumps(body)), [(tool_calls.NAME, body)])
        for body in ({"city": {"where": "Bath"}}, {"city": "x\\y"}, {"city": "a}b"}):
            self.assertIsNone(tool_calls.read(form, call + json.dumps(body)))

    def test_literal_image_word_and_broken_guard(self):
        checkpoint(self.folder, processor=PROCESSOR | {"image_token": "<image>"},
                   template=NATIVE.replace("[CELL]", "<image>"))
        media = pictures.Pictures(self.folder)
        c = read_hf.read_settings(self.folder)[2]
        media.config = pixtral.settings(self.folder, c, 12, 8)
        _, _, chat = metadata.describe(self.folder, c, media=media)
        message = dict(role="user", content=[dict(type="image"), dict(type="text", text="<image>")])
        prompt = render(chat.template, parts([message]), add_generation_prompt=True)
        self.assertEqual(prompt, "[INST]<|image_pad|>< image>[/INST]")
        with patch.object(picture_chat, "CLOSE", picture_chat.CLOSE.replace("< image>", "<image>")):
            with self.assertRaisesRegex(Refused, "wrong prompt"):
                metadata.describe(self.folder, c, media=media)

    def test_no_picture_switch(self):
        checkpoint(self.folder)
        path = self.folder / "text.litertlm"
        self.assertEqual(run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 256)[0], 0)
        box = Container(path)
        self.assertFalse(any("vision" in section.model_type for section in box.sections))
        self.assertNotIn("--picture", box.system["made_with"])
        with self.assertRaisesRegex(Unusable, "need --pictures"):
            run_model(self.folder, self.folder / "bad.litertlm", "--bits", 4, "--picture-cells", "phone")


class Settings(Folder):
    def test_public_tower_headers(self):
        public = PUBLIC["Mistral-Small-4-119B-2603"]
        (self.folder / "config.json").write_text(json.dumps(public["settings"]))
        (self.folder / "processor_config.json").write_text(json.dumps(PROCESSOR))
        decoder = read_hf.read_settings(self.folder)[2]
        c = pixtral.settings(self.folder, decoder, *pictures.budget("phone"), 8)
        self.assertEqual((c.head, c.hidden, c.layers, c.text, c.projector_eps), (64, 1024, 24, 4096, 1e-6))
        self.assertEqual(len(pixtral.Weights(c, manifest(public)).entries), 222)
        self.assertEqual(pictures.memory(c)["attention_bytes"], 4*16*(4*196)**2)
        big = replace(c, cells=784)
        self.assertEqual(pictures.memory(big)["attention_bytes"], 4*16*4*784*1046)  # three parts
        self.assertEqual([pictures.budget(x) for x in ("computer", "33", "phone,1564,33,33")], [(784,), (33,), (33, 196, 1564)])

    def test_refusals_leave_no_file(self):
        path = self.folder / "refused.litertlm"

        def refused(reason, *more):
            before = set(self.folder.iterdir())
            with self.assertRaisesRegex((Unusable, Refused), reason):
                run_model(self.folder, path, "--bits", 4, "--pictures", "--threads", 1, *more)
            self.assertEqual(set(self.folder.iterdir()), before)

        write_original(self.folder, "llama")
        refused("Pixtral")
        (self.folder / "model.safetensors").unlink()
        config, _ = checkpoint(self.folder)
        for key, value in (("spatial_merge_size", 3), ("projector_hidden_act", "silu"), ("multimodal_projector_bias", True),
                           ("vision_feature_layer", -2), ("vision_feature_select_strategy", "cls")):
            (self.folder / "config.json").write_text(json.dumps(config | {key:value}))
            refused(key)
        for key, value in (("model_type", "other"), ("head_dim", 14), ("hidden_act", "gelu"), ("skip_layer", 2),
                           ("rope_parameters", {"rope_type": "yarn"}), ("attention_bias", True), ("num_channels", 4)):
            (self.folder / "config.json").write_text(json.dumps(config | dict(vision_config=VISION | {key:value})))
            refused("Pixtral")
        (self.folder / "config.json").write_text(json.dumps(config))
        for key, value in (("image_std", [1, 0, 1]), ("image_mean", None), ("do_rescale", False),
                           ("size", {"height": 384, "width": 384}), ("unseen", True)):
            bad = PROCESSOR | dict(image_processor=PROCESSOR["image_processor"] | {key:value})
            (self.folder / "processor_config.json").write_text(json.dumps(bad))
            refused(key)
        (self.folder / "processor_config.json").write_text(json.dumps(PROCESSOR | dict(image_token="[BAD]")))
        refused("three picture tokens")

    def test_headers_must_fit(self):
        checkpoint(self.folder)
        config = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 12, 8)
        data = read_hf.read_tensors(self.folder)
        path, kind, shape, where = data.pop(pixtral.CONV)
        for wrong in ({}, {"vision_tower.bias": (path, kind, shape, where)},
                      {pixtral.CONV: (path, kind, shape[::-1], where)}, {pixtral.CONV: (path, "F8_E4M3", shape, where)}):
            with self.assertRaisesRegex(Refused, "Pixtral"):
                pixtral.Weights(config, data | wrong)


class Graphs(Folder):
    def setUp(self):
        super().setUp()
        checkpoint(self.folder)
        self.c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 24, 8)
        self.weights = random_weights()
        self.marks = np.random.default_rng(42).normal(size=(2, self.c.text)).astype("f4")

    def check(self, c):
        paths = self.folder / "encoder", self.folder / "adapter"
        with paths[0].open("wb") as stream:
            stream.writelines(graph.encoder(c, self.weights, self.marks).graph())
        paths[1].write_bytes(graph.output_rows(c.cells, c.text, c.graphs()[-1][0]))
        return check_pictures.verify(c, self.weights, self.marks, paths, 1)

    def test_precisions(self):
        for bits in (8, 16):
            rows = self.check(replace(self.c, bits=bits))
            self.assertEqual([(r["width"], r["height"]) for r in rows], [(5, 1), (1, 24), (6, 4), (11, 2), (1, 1), (3, 2)])
            self.assertLess(max(r["unexplained"] for r in rows), 1e-5)
            self.assertLess(max(r["encoder"] for r in rows), .03 if bits == 8 else .002)

    def test_several_sizes(self):
        for bits in (8, 16):
            c = replace(self.c, smaller=(1, 6, 12), bits=bits)
            rows = self.check(c)
            self.assertEqual([(r["cells"], r["height"], r["width"]) for r in rows],
                             [(n, *shape) for n in (1, 6, 12, 24) for shape in check_pictures.grids(n)])
            self.assertLess(max(r["unexplained"] for r in rows), 1e-5)
            model = tfl.ModelT.InitFromPackedBuf((self.folder / "encoder").read_bytes(), 0)
            seen = set()
            for sign, n in zip(model.signatureDefs, (1, 6, 12, 24), strict=True):
                self.assertEqual(sign.signatureKey, f"vision_{n}".encode())
                sub = model.subgraphs[sign.subgraphIndex]
                self.assertEqual({p.name: list(sub.tensors[p.tensorIndex].shape) for p in sign.outputs},
                                 {b"features": [1, 2, n, c.text], b"mask": [1, 2*n]})
                buffers = {sub.tensors[op.inputs[0]].buffer for op in sub.operators if model.operatorCodes[op.opcodeIndex].builtinCode == OP.DEQUANTIZE}
                self.assertEqual(len(buffers), 18)
                seen.update(buffers)
            self.assertEqual(len(seen), 18)
            self.assertEqual(sum(model.buffers[i].size for i in seen), pictures.memory(c)["matrix_values"] * bits // 8)
            self.assertGreater(pictures.memory(c)["live_bytes"], pictures.memory(self.c)["live_bytes"])

    def test_faults_in_middle_size(self):
        several = replace(self.c, smaller=(6, 12))
        flags, one, norm = graph.flags, graph.one_size, graph.norm

        def late(g, stride, length, k):
            mask, line, end = flags(g, stride, length, k)
            if k == 24:
                line = g.concat([g.number(0, [1, 1]), g.slice(line, [0, 0], [1, k-1])], 1)
            return mask, line, end

        def missing(g, stride, length, k):
            mask, line, end = flags(g, stride, length, k)
            return mask, line, g.multiply(end, g.number(0, [1, 1])) if k == 24 else end

        signed = graph.signed

        def short(g, inputs, outputs):
            if g.sub.name == "vision_12":
                x = outputs["features"]
                outputs["features"] = g.slice(x, [0]*4, [1, 2, 11, g.shapes[x][-1]])
            return signed(g, inputs, outputs)

        def skipped(g, x, gain, eps):
            if g.shapes[x][1] == 4*24 and gain is self.weights[pixtral.PROJECTOR + "norm.weight"]:
                return x
            return norm(g, x, gain, eps)

        def exchanged(g, c, weights, marks):
            return one(g, c, weights, marks[::-1] if c.cells == 12 else marks)

        for key, wrong, reason in [("flags", late, "mark embeddings"), ("flags", missing, "mark embeddings"),
                                   ("one_size", exchanged, "mark embeddings"), ("signed", short, "features"), ("norm", skipped, "projected cells")]:
            with self.subTest(fault=wrong.__name__), patch.object(graph, key, wrong), self.assertRaisesRegex(Refused, "12 cells.*" + reason):
                self.check(several)

    def test_low_scores(self):
        # Zero values make an incorrect attention invisible at the output.
        self.weights["vision_tower.transformer.layers.1.attention.v_proj.weight"].fill(0)
        for part in ("q", "k"):
            self.weights[f"vision_tower.transformer.layers.1.attention.{part}_proj.weight"] *= 500
        for forms in (frozenset(), frozenset(["picture_mask.in_scores"])):
            with self.assertRaisesRegex(Refused, "attention 1.*-10000"):
                self.check(replace(self.c, forms=forms))

    def test_lost_cells_beside_marks(self):
        self.marks.fill(100)
        first = self.weights["multi_modal_projector.linear_1.weight"]
        first[1] = first[0]
        last = self.weights["multi_modal_projector.linear_2.weight"]
        last.fill(0)
        last[:, :2] = [1, -.997]
        with self.assertRaisesRegex(Refused, "8-bit.*do not carry the picture"):
            self.check(self.c)

    def test_map_in_parts(self):
        whole = self.check(self.c)
        patches = 4 * self.c.cells
        with patch.object(graph, "LARGEST_MAP", self.c.heads * patches * 25):  # 24 of the 96 patches ask at once
            self.assertEqual(graph.map_rows(self.c.heads, patches), 24)
            for row, other in zip(self.check(self.c), whole, strict=True):
                self.assertLess(row["unexplained"], 1e-5)
                self.assertAlmostEqual(row["encoder"], other["encoder"], places=6)
            self.assertEqual(pictures.memory(self.c)["attention_bytes"], 4 * self.c.heads * patches * 24)
            parts = graph.in_parts

            def one_behind(g, q, rows, attended):
                _, heads, n, width = g.shapes[q]
                return g.concat([attended(g.slice(q, [0, 0, max(0, i - 1), 0], [1, heads, rows, width])) for i in range(0, n, rows)], 2)

            with patch.object(graph, "in_parts", one_behind), self.assertRaisesRegex(Refused, "encoder"):
                self.check(self.c)
            self.assertIs(graph.in_parts, parts)

    def test_sizes_from_settings(self):
        vision = VISION | dict(hidden_size=48, head_dim=16, num_attention_heads=3, intermediate_size=100,
                               patch_size=4, num_hidden_layers=3, rms_norm_eps=1e-4,
                               rope_parameters={"rope_type": "axial", "rope_theta": 900.})
        processor = PROCESSOR | dict(patch_size=4, image_processor=PROCESSOR["image_processor"] | dict(patch_size=4))
        checkpoint(self.folder, vision=vision, processor=processor)
        c = pixtral.settings(self.folder, read_hf.read_settings(self.folder)[2], 15, 8)
        self.weights = pixtral.Weights(c, read_hf.read_tensors(self.folder))
        self.assertEqual((c.head, c.patch, c.theta, c.epsilon, c.layers), (16, 4, 900., 1e-4, 3))
        self.assertLess(max(r["unexplained"] for r in self.check(c)), 1e-5)

    def test_broken_graphs(self):
        rotate, filt, flags, project = graph.angles, graph.patch_filter, graph.flags, graph.project

        def patch_order(c, kernel):
            w, bias = filt(c, kernel)
            return w.reshape(4, c.hidden, -1)[::-1].reshape(w.shape), bias

        def swapped(g, stride, length, k):
            mask, line, end = flags(g, stride, length, k)
            return mask, end, line

        def longer(g, stride, length, k):
            mask, line, end = flags(g, stride, length, k)
            return flags(g, stride, g.add(length, graph.integer(g, 1)), k)[0], line, end

        for key, wrong, reason in [
            ("angles", lambda g,c,x,y: rotate(g,c,y,x), "encoder"),
            ("patch_filter", patch_order, "encoder"),
            ("padding", lambda g,c,x: g.constant(np.zeros(4*c.cells), [1, 1, 1, 4*c.cells]), "unused cells"),
            ("flags", swapped, "mark embeddings"),
            ("project", lambda g,c,w,x,a,b,m: project(g,c,w,x,a,b,m[::-1]), "mark embeddings"),
            ("flags", longer, "mask"),
            ("patch_filter", lambda c,w: filt(replace(c, mean=(.5,)*3, std=(.5,)*3), w), "encoder"),
            ("merged", lambda x:x, "projected cells"),
        ]:
            with self.subTest(fault=key, expected=reason), patch.object(graph, key, wrong):
                with self.assertRaisesRegex(Refused, reason):
                    self.check(self.c)

    def test_failed_check_cleans_up(self):
        before = set(self.folder.iterdir())
        with patch.object(graph, "merged", lambda x:x), self.assertRaisesRegex(Refused, "projected cells"):
            run_model(self.folder, self.folder / "bad.litertlm", "--bits", 4, "--pictures", "--picture-cells", 8,
                      "--threads", 1, "--context", 256)
        self.assertEqual(set(self.folder.iterdir()), before)

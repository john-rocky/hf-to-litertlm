"""Image rows, expert shares and the released CPU conversation."""
import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_ocr, decoder, hf_config, ocr_eye, ocr_graph, pixtral, read_hf, simulate
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.container import Source
from fast.errors import Refused, Unusable
from fast.graph import Graph, OP, WEIGHT
from fast.old_graph import Model
from fast.pack import JOINED
from tests.ocr_model import checkpoint, logits, stored
from tests.test_latent_logits import arrays
from tests.test_original import Folder, run_model
from tests.test_pictures import png
from tests.test_pixtral_runtime import embeddings


def evaluate(original, rows, cuts, answer=0, follow_up=()):
    c = original.config
    data = arrays(original, 0)
    form = {"form": "max", "prompt": {"input": "embeddings", "end": "logits"}}
    form["decode"] = {"input": "embeddings"}
    graph = Model(Source(decoder.write_graph(c, form, tuple(dict.fromkeys((*cuts, *follow_up))))))

    def weight(t):
        if t.name.startswith(WEIGHT):
            key = t.name[len(WEIGHT):]
            i, _, role = key.rpartition(".")
            if role in JOINED:
                return np.concatenate([data[i+"."+p] for p in JOINED[role]])
            return data[key].reshape(t.shape)

    state, start = {}, 0
    calls = [*cuts, *([None]*answer), *follow_up]
    if follow_up:
        calls.append(None)
    for prompt in calls:
        length = prompt or 1
        s = graph.signature(f"prefill_{prompt}" if prompt else "decode")
        end = start+length
        pos = np.arange(start, end)
        state.update(embeddings=rows[start:end], input_pos=pos, mask=np.arange(c.cache) <= pos[:, None],
                     param_tensor=np.array([start, end, end, 0, 0, 0, 0]))
        by_tensor = {t: state.get(k, np.zeros(t.shape)).reshape(t.shape) for k, t in s.inputs.items()}
        result = simulate.run(s.graph, [by_tensor[t] for t in s.graph.inputs], weight)
        found = dict(zip(s.graph.outputs, result))
        state = {name: found[t] for name, t in s.outputs.items()}
        yield end-1, state.pop("logits").ravel()
        start = end


class Documents(Folder):
    def test_settings(self):
        for name in ("DeepseekOCR", "UnlimitedOCR", "UnlimitedSVG"):
            outer, weights, eye = checkpoint(self.folder, name=name)
            model = read_hf.read_model(self.folder, 512)
            c = model.config
            self.assertEqual(c, check_checkpoint.original(self.folder, 512).config)
            self.assertEqual((c.mixture.shares, c.shared_width, c.expert_layers), ("all", 64, (1, 2)))
            self.assertEqual(c.shared_layers, c.expert_layers)
            for key, value in dict(use_mla=True, topk_method="group_limited_greedy", scoring_func="sigmoid", rope_theta=1e6,
                                   n_group=2, norm_topk_prob=True, routed_scaling_factor=2., num_key_value_heads=2,
                                   num_experts_per_tok=5, n_shared_experts=1, first_k_dense_replace=0, moe_layer_freq=2, hidden_act="gelu").items():
                with self.subTest(model=name, field=key), self.assertRaises(Refused):
                    hf_config.to_config(outer | dict(language_config=outer["language_config"] | {key: value}))
            with self.assertRaises(Refused):
                hf_config.to_config(outer | dict(hidden_size=999))
            with self.assertRaises(Refused):
                ocr_eye.settings(self.folder, c, [256, 856], 8, ())
            del weights[ocr_eye.LINE]
            with self.assertRaisesRegex(Refused, "image_newline"):
                pixtral.Weights(eye, {k: (None, "F32", v.shape, 0) for k, v in weights.items()})

    def test_page(self):
        image = np.full((9, 6, 3), [1, 150, 252], dtype="u1")
        page = ocr_eye.pad_page(image)
        self.assertEqual(page.shape, (1024, 1024, 3))
        self.assertTrue(np.all(page[:, :170] == 127))
        self.assertTrue(np.all(page[:, 170:853] == image[0, 0]))
        self.assertTrue(np.all(page[:, 853:] == 127))

    def test_prepared_pixels(self):
        red = np.array([[0, 255, 1], [255, 0, 254], [0, 255, 1], [0, 0, 255]], "u1")
        image = np.stack([red, red[:, ::-1], np.full_like(red, 18)], -1)
        page = ocr_eye.prepare_page(image, 856, 4)
        # RGB bicubic resize of the original. Check edges and byte rounding.
        expected = [[0, 185, 185, 0], [135, 125, 125, 135], [239, 85, 84, 236],
                    [34, 175, 169, 19], [0, 90, 140, 120], [0, 0, 90, 255]]
        np.testing.assert_array_equal(page[:6, :, 0], expected)
        np.testing.assert_array_equal(page[:6, ::-1, 1], expected)
        np.testing.assert_array_equal(page[:6, :, 2], 18)
        # The overview keeps the original width. Resizing the grid loses it.
        np.testing.assert_array_equal(page[6:, :3], image)
        np.testing.assert_array_equal(page[6:, 3], 127)
        # Downsampling also rounds to bytes between the two passes.
        larger = np.tile(image, (2, 2, 1))
        page = ocr_eye.prepare_page(larger, 856, 4)
        np.testing.assert_array_equal(page[6:, :, 0], [
            [130, 121, 127, 127], [81, 86, 115, 127],
            [119, 119, 125, 127], [80, 93, 116, 127]])
        for cells in (656, 856, 1156):
            packed = ocr_eye.prepare_page(image, cells)
            np.testing.assert_array_equal(packed[-1024:, :1024], ocr_eye.pad_page(image))
            np.testing.assert_array_equal(packed[-1024:, 1024:], 127)

    def test_prepared_graph(self):
        _, _, eye = checkpoint(self.folder)
        c = replace(eye, cells=856, prepared=True)
        self.assertEqual(c.image, (1472, 640))
        self.assertEqual(c.slots, replace(c, prepared=False).slots)
        with patch.object(ocr_graph, "small", side_effect=AssertionError), patch.object(
                check_ocr, "overview", side_effect=AssertionError):
            code, log = run_model(self.folder, self.folder/"tiled.litertlm", "--pictures", "--bits", 4,
                                  "--picture-mode", "prepared", "--picture-cells", 856, "--threads", 1, "--context", 512)
            self.assertEqual(code, 0, log)
            self.assertIn("640 by 1472 RGB pixels", log)
        with self.assertRaisesRegex(Unusable, "picture-cells"):
            run_model(self.folder, self.folder/"one.litertlm", "--pictures", "--bits", 4,
                      "--picture-mode", "prepared", "--threads", 1)

    def test_logits(self):
        _, w, eye = checkpoint(self.folder)
        original = read_hf.read_model(self.folder, 128)
        page = check_ocr.Reader(eye, w).page(np.random.default_rng(42).random((*eye.image, 3)))
        table = w["model.embed_tokens.weight"]
        rows = np.vstack([table[0], page, table[20:26]])
        expected = logits(w, rows)
        worst = 0.
        for cuts in [(80,), (32, 48)]:
            for i, got in evaluate(original, rows, cuts):
                worst = max(worst, np.max(abs(got-expected[i]))/np.max(abs(expected[i])))
        print("Decoder relative maximum", worst)
        self.assertLess(worst, 1e-4)

    def test_answer_window(self):
        _, w, _ = checkpoint(self.folder, name="UnlimitedOCR")
        original = read_hf.read_model(self.folder, 256)
        rows = np.random.default_rng(42).standard_normal((176, 64))
        expected = logits(w, rows, prompt=33)
        self.assertGreater(abs(expected[-1]-logits(w, rows)[-1]).max(), .001)
        for i, got in evaluate(original, rows, (32,), answer=144):
            np.testing.assert_allclose(got, expected[i], atol=1e-5)

    def test_previous_answer_is_in_the_next_prompt(self):
        _, weights, _ = checkpoint(self.folder, size=128, name="UnlimitedOCR")
        original = read_hf.read_model(self.folder, 256)
        rows = np.random.default_rng(42).standard_normal((166, 64))
        expected = logits(weights, rows)
        for i, got in evaluate(original, rows, (32,), answer=5, follow_up=(128,)):
            np.testing.assert_allclose(got, expected[i], atol=1e-5)

    def verify(self, c, graph_weights, w):
        path = self.folder/"eye.tflite"
        built = ocr_graph.encoder(c, graph_weights)
        graph = built.model.subgraphs[0]
        self.assertEqual(len(graph.operators), ocr_graph.costs(c)["operators"])
        self.assertLessEqual(max(len(t.shape) for t in graph.tensors), 4)
        for op in graph.operators:
            if built.model.operatorCodes[op.opcodeIndex].builtinCode == OP.FULLY_CONNECTED:
                self.assertEqual(op.inputs[2], -1)
        with path.open("wb") as stream:
            stream.writelines(built.graph())
        return check_ocr.verify(c, w, [path], 1)

    def test_grid_sizes(self):
        _, _, eye = checkpoint(self.folder)
        for cells, count in zip(ocr_eye.GRIDS, [273, 693, 903, 1203]):
            self.assertEqual(replace(eye, size=1024, cells=cells).slots, count)

    def test_window_groups(self):
        _, weights, eye = checkpoint(self.folder)
        # Separate local and global heads, with padding and both relative axes.
        with patch.object(ocr_graph.pg.textures, "LIMIT", 49):
            results = self.verify(replace(eye, cells=856), weights, weights)
        self.assertLess(max(r["unexplained"] for r in results), 1e-5)
        graph = Model(Source(self.folder/"eye.tflite")).signature("serving_default").graph
        maps = [op.outputs[0].shape for op in graph.operators if op.kind == "SOFTMAX"]
        self.assertEqual({n for _, _, _, n in maps}, {196, 400, 1024, 26, 65})
        for _, heads, _, keys in maps:
            self.assertLessEqual(heads, max(1, 49 // ((keys+3)//4)))

    def test_views(self):
        _, w, eye = checkpoint(self.folder)
        for cells, count in zip(ocr_eye.GRIDS, [1, 5, 7, 10]):
            bits = 16 if cells == 656 else 8
            c = replace(eye, cells=cells, bits=bits)
            rows = self.verify(c, w, w)
            self.assertEqual(len(rows), count)
            print(cells, bits, max(r["encoder"] for r in rows), max(r["unexplained"] for r in rows))

    def test_faults(self):
        _, w, c = checkpoint(self.folder)
        changed = dict(w)
        for name in w:
            if "rel_pos" in name:
                changed[name] = w[name][::-1]
        with self.assertRaisesRegex(Refused, "cells"):
            self.verify(c, changed, w)

        cut = Graph.slice

        def wrong_class(g, x, start, size):
            if start == [0, 1, 0] and size[-1] == c.clip:
                start = [0, 0, 0]
            return cut(g, x, start, size)

        with patch.object(Graph, "slice", wrong_class), self.assertRaisesRegex(Refused, "cells"):
            self.verify(c, w, w)

        partition = ocr_graph.blocks

        def wrong_tiles(g, x, side):
            result = partition(g, x, side)
            return g.gather(result, g.integers(range(5, -1, -1))) if side == c.tile else result

        with patch.object(ocr_graph, "blocks", wrong_tiles), self.assertRaisesRegex(Refused, "cells"):
            self.verify(replace(c, cells=856), w, w)

        pad = ocr_graph.pad

        def shifted(g, x, top, bottom, left, right):
            if bottom > 1:
                return pad(g, x, 1, bottom-1, left, right)
            return pad(g, x, top, bottom, left, right)

        with patch.object(ocr_graph, "pad", shifted), self.assertRaisesRegex(Refused, "cells"):
            self.verify(c, w, w)
        def no_newline(g, weights, rows):
            _, h, w, d = g.shapes[rows]
            return g.reshape(rows, [1, h*w, d])

        with patch.object(ocr_graph, "lines", no_newline), self.assertRaisesRegex(Refused, "picture rows"):
            self.verify(c, w, w)
        with self.assertRaisesRegex(Refused, "newline"):
            self.verify(c, w | {ocr_eye.LINE: np.zeros(c.text)}, w)

    def test_normalized_again(self):
        checkpoint(self.folder)
        build = decoder.build

        def wrong(config, *args):
            if not config.mixture:
                return build(config, *args)
            return build(replace(config, mixture=replace(config.mixture, shares="chosen")), *args)

        with patch.object(decoder, "build", wrong), self.assertRaisesRegex(Refused, "shares"):
            run_model(self.folder, self.folder/"bad.litertlm", "--bits", 4, "--threads", 1, "--context", 512)

    def test_cpu(self):
        import litert_lm as lm

        _, w, c = checkpoint(self.folder, name="UnlimitedOCR")
        new = self.folder/"read.litertlm"
        code, log = run_model(self.folder, new, "--bits", 4, "--pictures", "--threads", 1, "--context", 512)
        self.assertEqual(code, 0, log)
        file = File(new)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        cpu = lm.Backend.CPU(thread_count=1)
        image = png(self.folder/"page.png", 512, 512)

        def message(text):
            return dict(role="user", content=[image, dict(type="text", text=text)])

        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
                str(new), backend=cpu, vision_backend=cpu, max_num_images=1, cache_dir=str(self.folder)) as engine:
            self.assertEqual(engine.detokenize([259, 261]), "<|ref|><|det|>")
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                for text in ("Free OCR.", "<|grounding|>Convert the document to markdown."):
                    self.assertEqual(talk.render_message_to_string(message(text+" ")), "<|image_pad|>\n"+text)
                self.assertEqual(talk.render_message_to_string("Read"), "Read")
                talk.send_message(message("Free OCR. "), max_output_tokens=5)
                debug = talk.get_debug_artifacts()
                ids = [t for line in debug.trace_log_path.read_text().splitlines() for t in json.loads(line)["token_ids"][0]]
                vectors = sorted((p for p in debug.tensor_paths if "_pre_embeddings_" in p.name),
                                 key=lambda p: int(p.stem.split("_")[-1]))
                # A call can have padding even before the last prompt chunk.
                chunks = []
                for path in vectors:
                    pos = path.with_name(path.name.replace("_embeddings_", "_input_pos_"))
                    places = embeddings(pos).view("<i4")
                    count = (places != 0).sum() + (not chunks)
                    np.testing.assert_array_equal(places[:count], np.arange(len(chunks), len(chunks)+count))
                    chunks.extend(embeddings(path).reshape(-1, c.text)[:count])
                first = next(p for p in debug.tensor_paths if p.name == f"decode_pre_tokens_step_{len(chunks)+1}.safetensors")
                last = embeddings(first).view("<i4").item()
            history = [message("Read"), dict(role="assistant", content="OK")]
            with engine.create_conversation(messages=history) as talk:
                prior = talk.render_message_to_string("Again")
                self.assertEqual(prior, "<|image_pad|>\nReadOK<eos>Again")
            text = engine.tokenize("\nFree OCR.")
        rgb = np.broadcast_to(np.array([128, 255, 32])/255., (*c.image, 3))
        rows = check_ocr.Reader(c, w, True).page(rgb)
        weights = stored(file, read_hf.read_model(self.folder, 512))
        table = weights["model.embed_tokens.weight"]
        prompt = np.vstack([table[0], rows, table[text]])
        self.assertEqual(last, text[-1])
        np.testing.assert_allclose(chunks, prompt[:-1], atol=1e-5)
        expected = []
        for _ in range(5):
            token = int(logits(weights, prompt)[-1].argmax())
            expected.append(token)
            prompt = np.vstack([prompt, table[token]])
        self.assertEqual(ids, expected)

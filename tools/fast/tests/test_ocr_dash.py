"""One fixed page, its prompt and the DASH decoder."""
import json
import math
from contextlib import redirect_stdout
from io import StringIO
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_ocr, check_ocr_dash, decoder, hf_config, model, ocr_dash, ocr_eye, pictures, read_hf, simulate
from fast.check_file import File
from fast.container import Source
from fast.errors import Refused, TemplateError, Unusable
from fast import ocr, chat_template, next_steps, check_template
from fast.graph import Graph, INT32, WEIGHT
from fast.old_graph import Model
from fast.pack import JOINED
from tests import makers
from tests.dash_oracle import original_logits
from tests.test_latent_logits import arrays
from tests.ocr_model import checkpoint, stored
from tests.picture_model import save
from tests.test_original import Folder, run_model
from tests.test_pictures import png

SOURCE = makers.folders()["unlimited-ocr-2"]
REFERENCE = json.loads(Path(__file__).with_name("ocr_dash.json").read_text())


def small(folder):
    config, weights, eye = checkpoint(folder, size=1024, name="UnlimitedOCR")
    words = json.loads((folder/"tokenizer.json").read_text())
    text = config["language_config"]
    page = text["vocab_size"]
    words["added_tokens"].append(words["added_tokens"][0] | dict(content="<PAGE>", id=page, special=False))
    (folder/"tokenizer.json").write_text(json.dumps(words))
    text["vocab_size"] += 1
    source = REFERENCE["config"]
    sp = {k: v[:3] if isinstance(v, list) else v for k, v in source["sparse_attention_config"].items()}
    sp.update(sparse_index_dim=16, image_token_id=2, page_token_id=page)
    config.update(model_type="unlimited-ocr", sliding_window=None, sparse_attention_config=sp,
                  rope_theta=source["rope_theta"], rope_scaling=source["rope_scaling"])
    (folder/"config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(42)
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        weights[name] = np.vstack((weights[name], rng.normal(0, .08, 64))).astype("<f4")
    for layer in range(3):
        prefix = f"model.layers.{layer}.self_attn."
        weights[prefix+"dash_router.head_cls"] = rng.normal(0, .7, 16).astype("<f4")
        for family, side in product(("indexer", "dash_router"), "qk"):
            p = prefix+family+"."+side
            weights[p+"_proj.weight"] = rng.normal(0, .1, (16, 64)).astype("<f4")
            weights[p+"_norm.weight"] = rng.normal(-.6, .1, 16).astype("<f4")
    save(folder, {k: ("F32", v) for k, v in weights.items()})
    return config, weights, eye


def error(got, expected):
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(expected))
    live = np.isfinite(expected)
    return np.max(abs(got[live]-expected[live]))/np.max(abs(expected[live]))


def matrices(original):
    data = arrays(original, 0)

    def weight(t):
        if t.name.startswith(WEIGHT):
            key = t.name[len(WEIGHT):]
            i, _, role = key.rpartition(".")
            if role in JOINED:
                return np.concatenate([data[i+"."+p] for p in JOINED[role]])
            return data[key].reshape(t.shape)

    return weight


def evaluate(original, rows, tokens, prompt, steps):
    """Use vectors for the split prompt, then feed the actual token numbers."""
    c = original.config
    weight = matrices(original)
    lengths = (128, prompt-1-256)
    form = {"form": "max", "prompt": {"input": "embeddings", "end": "logits"}, "decode": {"input": "tokens"}}
    graph = Model(Source(decoder.write_graph(c, form, lengths)))

    state, start = {}, 0
    for length in (128, *lengths, *([1]*(steps+1))):
        s = graph.signature(f"prefill_{length}" if length > 1 else "decode")
        end = start+length
        pos = np.arange(start, end)
        state.update(embeddings=rows[start:end], tokens=tokens[start:end], input_pos=pos,
                     mask=np.arange(c.cache) <= pos[:, None], param_tensor=np.array([start, end, end, 0, 0, 0, 0]))
        inputs = {t: state.get(k, np.zeros(t.shape)).reshape(t.shape) for k, t in s.inputs.items()}
        outputs = simulate.run(s.graph, [inputs[t] for t in s.graph.inputs], weight)
        found = dict(zip(s.graph.outputs, outputs))
        state = {name: found[t] for name, t in s.outputs.items()}
        yield end-1, state.pop("logits").ravel()
        start = end


class OnePage(Folder):
    def test_logits(self):
        _, w, eye = small(self.folder)
        original = read_hf.read_model(self.folder)
        self.assertEqual(original.config, check_checkpoint.original(self.folder, 512).config)
        rng = np.random.default_rng(42)
        image = check_ocr.Reader(eye, w).page(rng.random((*eye.image, 3)))
        for question in (1, 5, 40):
            prompt = 275+question
            tokens = rng.integers(3, 250, size=prompt+150)
            tokens[0], tokens[1], tokens[prompt] = 0, original.config.page_id, original.config.page_id
            rows = w["model.embed_tokens.weight"][tokens]
            rows[2:275] = image
            expected = original_logits(w, rows, prompt)
            results = list(evaluate(original, rows, tokens, prompt, 150))
            self.assertEqual([i for i, _ in results[-151:]], list(range(prompt-1, prompt+150)))
            worst = max(error(got, expected[i]) for i, got in results)
            print("Question", question, "and 150 steps, largest relative difference", worst)
            self.assertLess(worst, 1e-4)

    def test_late_mark(self):
        # Before the answer has a page the tenth through twelfth blocks
        # can still be candidates, even though they hold no image rows.
        _, w, _ = small(self.folder)
        original = read_hf.read_model(self.folder)
        prompt = 500
        rng = np.random.default_rng(312)
        tokens = rng.integers(3, 250, size=prompt+4)
        tokens[0], tokens[1], tokens[prompt+1] = 0, original.config.page_id, original.config.page_id
        rows = w["model.embed_tokens.weight"][tokens]
        rows[2:275] = rng.normal(0, .1, (273, 64))
        expected = original_logits(w, rows, prompt+1)
        for i, got in evaluate(original, rows, tokens, prompt, 4):
            self.assertLess(error(got, expected[i]), 1e-4)

    def test_faults(self):
        _, w, _ = small(self.folder)
        original = read_hf.read_model(self.folder)
        tokens = np.arange(296) % 250
        tokens[1] = tokens[280] = original.config.page_id
        rows = w["model.embed_tokens.weight"][tokens].copy()
        rows[2:275] = np.random.default_rng(18).normal(0, .1, (273, 64))
        expected = original_logits(w, rows, 280)
        bias, constant = ocr_dash.bias, Graph.constant
        norm, scaled = decoder.Call.norm_in_front, decoder.Call.scaled

        def residual(call, h, name):
            if name == "0.in_norm":
                call.saved = h
            return norm(call, call.saved if name == "0.post_norm" else h, name)

        def factor(call, x, scale):
            return scaled(call, x, scale/2 if scale == 16 else scale)

        def split(call, x, name, *args, **kwargs):
            result = linear(call, x, name, *args, **kwargs)
            if name == "0.qkv":
                indices = np.r_[64:128, :64, 128:192]
                return call.g.gather(result, call.g.integers(indices), 2)
            return result

        linear = decoder.Call.linear

        def no_bias(call, *args):
            return call.scaled(bias(call, *args), 0.)

        def exchanged(call, *args):
            order = np.arange(512)
            order[:64] = np.roll(order[:64], 32)
            return call.g.gather(bias(call, *args), call.g.integers(order), 3)

        def page_for_text(g, values, shape, *args, **kwargs):
            if tuple(shape) in ((512, 16), (1024, 16)):
                values = np.array(values)
                values[275:315] = values[1:41]
            return constant(g, values, shape, *args, **kwargs)

        def short_window(g, values, shape, *args, **kwargs):
            if args == (INT32,) and shape == [1]*4 and list(values) == [128]:
                values = [127]
            return constant(g, values, shape, *args, **kwargs)

        for obj, name, fault in ((ocr_dash, "bias", no_bias), (ocr_dash, "bias", exchanged),
                                 (Graph, "constant", page_for_text), (Graph, "constant", short_window),
                                 (decoder.Call, "linear", split), (decoder.Call, "norm_in_front", residual),
                                 (decoder.Call, "scaled", factor)):
            with self.subTest(fault=fault.__name__), patch.object(obj, name, fault):
                got = evaluate(original, rows, tokens, 280, 15)
                self.assertGreater(max(error(v, expected[i]) for i, v in got), 1e-4)

    def test_saved_settings(self):
        from fast.record import Config

        small(self.folder)
        config = read_hf.read_settings(self.folder)[2]
        self.assertEqual(Config.from_dict(json.loads(json.dumps(config.as_dict()))), config)

    def test_page_example(self):
        from fast import metadata

        small(self.folder)
        config = read_hf.read_settings(self.folder)[2]
        with self.assertRaisesRegex(Refused, "--example"):
            metadata.describe(self.folder, config, example="Read the first line.")

    def test_settings(self):
        cfg, _, _ = small(self.folder)
        with self.assertRaisesRegex(Refused, "--pictures"):
            run_model(self.folder, self.folder/"text.litertlm", "--bits", 8, "--threads", 1)
        sp = cfg["sparse_attention_config"]
        for key in sp:
            with self.subTest(key=key), self.assertRaises(Refused):
                hf_config.to_config(cfg | dict(sparse_attention_config=sp | {key: None}))
        for wrong in (dict(dash_sigma=2.), dict(sparse_new=None), dict(sparse_attention_config=sp | {"dash_new": True})):
            with self.assertRaises(Refused):
                hf_config.to_config(cfg | wrong)
        for length in (256, 516, 1024):
            with self.assertRaises(Refused):
                hf_config.to_config(cfg, length)
        with self.assertRaises(Refused):
            ocr_eye.settings(self.folder, hf_config.to_config(cfg), [656], 8, ())

    def test_command(self):
        import litert_lm as lm

        small(self.folder)
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        path = self.folder/"result.litertlm"
        args = parser.parse_args(["model", str(self.folder), str(path), "--bits", "8", "--pictures", "--threads", "1",
                                  "--path", "cpu", "--no-gpu", "--prompt-lengths", "64,8"])
        with redirect_stdout(StringIO()) as log:
            result = args.run(args)
        self.assertEqual(result, 0, log.getvalue())
        self.assertIn("237 tokens left for the question and reply", log.getvalue())
        self.assertIn("DASH block scores", log.getvalue())
        self.assertIn("--attachment prepared.png", log.getvalue())
        self.check_saved(path)
        self.check_saved_border(path)
        slots = File(path).decoder.slots()
        self.assertEqual(slots, 512)
        self.assertLess(slots, 2*273)
        image = png(self.folder/"page.png", 1024, 1024)
        cpu = lm.Backend.CPU(thread_count=1)
        with lm.Engine(str(path), backend=cpu, vision_backend=cpu, max_num_images=1, cache_dir=str(self.folder)) as engine:
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                message = dict(role="user", content=[image])
                prefix = "<PAGE><|image_pad|>"
                self.assertEqual(talk.render_message_to_string(message), prefix+"Multi page parsing.")
                message["content"].append(dict(type="text", text=" Read. "))
                self.assertEqual(talk.render_message_to_string(message), prefix+" Read. ")
                for bad in ([image, image], message["content"][::-1], message["content"][1:]):
                    with self.assertRaisesRegex(RuntimeError, ocr.ONE_PAGE):
                        talk.render_message_to_string(dict(role="user", content=bad))
                talk.send_message(message, max_output_tokens=2)
                with self.assertRaisesRegex(RuntimeError, ocr.ONE_PAGE):
                    talk.render_message_to_string(message)

    def test_headers(self):
        cfg = json.loads((SOURCE/"config.json").read_text())
        (self.folder/"config.json").write_text(json.dumps(cfg))
        tensors = json.loads((SOURCE/"tensors.json").read_text())
        self.assertEqual(len(tensors), 2819)
        header, offset = {}, 0
        for key, (kind, shape) in tensors.items():
            end = offset + math.prod(shape)*(8 if kind == "I64" else 2)
            header[key] = dict(dtype=kind, shape=shape, data_offsets=[offset, end])
            offset = end
        raw = json.dumps(header).encode()
        path = self.folder/"model.safetensors"
        key = "model.vision_model.embeddings.position_ids"
        with path.open("wb") as file:
            file.write(len(raw).to_bytes(8, "little")+raw)
            file.truncate(file.tell()+offset)
            at = file.tell()+header[key]["data_offsets"][0]
            file.seek(at)
            file.write(np.arange(257, dtype="<i8").tobytes())
        original = read_hf.read_model(self.folder)
        self.assertEqual(check_checkpoint.original(self.folder, 512).config, original.config)
        form = {"form": "max", "prompt": {"input": "embeddings"}, "decode": {"input": "tokens"}}
        graph = decoder.write_graph(original.config, form, (64, 8))
        check_ocr_dash.check_tables(Model(Source(graph)), original.config)
        eye = ocr_eye.settings(self.folder, original.config, [256], 8, ())
        reader = pictures.Pictures(self.folder)
        reader.config = eye
        reader.open_weights()
        with path.open("r+b") as file:
            file.seek(at)
            file.write(np.arange(257, dtype="<i8")[::-1].tobytes())
        with self.assertRaisesRegex(Refused, "position_ids"):
            reader.open_weights()
        self.assertEqual(eye.slots, 273)

    def test_one_turn(self):
        image = dict(type="image")
        text = dict(type="text", text="Read.")
        user = dict(role="user", content=[image, text])
        for messages in ([chat_template.USER], [user | dict(content=[text])], [user | dict(content=[text, image])],
                         [user | dict(content=[image, image])], [user, chat_template.ASSISTANT, user]):
            with self.subTest(messages=messages), self.assertRaisesRegex(TemplateError, "^Start a new conversation with one picture followed by one question[.]$"):
                chat_template.render(ocr.PAGE, messages)
        self.assertEqual(chat_template.render(ocr.PAGE, [user]), "<PAGE><image>Read.")

    def test_advice(self):
        small(self.folder)
        parser = ArgumentParser()
        pictures.options(parser)
        self.assertIn("Unlimited-OCR-2 takes 256 cells only", " ".join(parser.format_help().split()))
        with self.assertRaisesRegex(Unusable, "256 without --picture-mode"):
            run_model(self.folder, self.folder/"bad.litertlm", "--pictures", "--bits", 8, "--picture-mode", "prepared")
        c = read_hf.read_model(self.folder).config
        page = pictures.Pictures(self.folder)
        page.document, page.context, page.form_notes = True, 288, []
        page.config = ocr_eye.settings(self.folder, c, [256], 8, ())
        page.info = dict(operators=0, largest_bytes=0, estimated_bytes=0)
        self.assertIn("13 tokens left for the question and reply", "\n".join(page.words()))
        with patch.object(check_template, "in_own_process", return_value=(None, "bad template")):
            with self.assertRaisesRegex(Refused, "built-in one-page"):
                check_template.check_template(self.folder, c, None, ocr.page_chat(dict(bos_token="<bos>", eos_token="<eos>")))

    def test_prepare(self):
        rgb = np.zeros((2, 4, 3), "u1")
        image = ocr_eye.prepare_page(rgb, 256)
        self.assertEqual(image.shape, (1024, 1024, 3))
        np.testing.assert_array_equal(image[256:768], 0)
        np.testing.assert_array_equal(image[:256], 127)
        np.testing.assert_array_equal(image[768:], 127)
        from types import SimpleNamespace
        encoder = SimpleNamespace(model_type="tf_lite_vision_encoder", items={"picture_prompt": "Multi page parsing."})
        path = self.folder/"page.litertlm"
        path.touch()
        with patch.object(next_steps, "Container", return_value=SimpleNamespace(sections=[encoder])):
            prepare, run, *_ = next_steps.try_it(path)
        self.assertIn("prepare_page(", prepare)
        self.assertIn(prepare.split(None, 1)[1], (Path(__file__).parents[1]/"PICTURES.md").read_text())
        self.assertIn("--attachment prepared.png", run)

    def test_score_bound(self):
        _, w, _ = small(self.folder)
        p = "model.layers.2.self_attn.dash_router."
        w[p+"k_norm.weight"][:] = 0
        q = w[p+"q_norm.weight"]
        for gain in (9997/128, 9998/128, 9999/128, -10000/128, np.nan):
            q[-1] = gain-1
            save(self.folder, {k: ("F32", v) for k, v in w.items()})
            if gain < 9998/128 and gain > 0:
                read_hf.read_model(self.folder)
            else:
                with self.subTest(gain=gain), self.assertRaisesRegex(Refused, "layer 2"):
                    read_hf.read_model(self.folder)

    def test_guard(self):
        _, w, _ = small(self.folder)
        original = read_hf.read_model(self.folder)
        tokens = np.full(284, 5)
        tokens[[1, 281, 283]] = original.config.page_id
        rows = w["model.embed_tokens.weight"][tokens]
        for i, scores in evaluate(original, rows, tokens, 280, 4):
            expected = np.arange(len(scores)) != 1 if i < 281 else True if i < 283 else np.arange(len(scores)) == 1
            np.testing.assert_array_equal(np.isfinite(scores), expected)
            self.assertTrue(np.isneginf(scores[~np.isfinite(scores)]).all())

    def test_four_bits(self):
        small(self.folder)
        path = self.folder/"four.litertlm"
        code, log = run_model(self.folder, path, "--pictures", "--bits", 4, "--threads", 1, "--prompt-lengths", "64,8")
        self.assertEqual(code, 0, log)
        self.check_saved(path)
        self.check_saved_border(path)

        from fast.check_conditions import _open
        from fast.check_rounding import compare_with_original

        decode = _open(File(path)).signature("decode")
        table, = [t for t in decode.graph.tensors if t.type == "FLOAT32" and t.place and t.shape == (1, 1, 1, 512)
                  and np.array_equal(t.values().ravel(), np.arange(512)-256)]
        with path.open("r+b") as output:
            output.seek(table.place[0] + 4*397)
            output.write(np.float32(0).tobytes())
        result = compare_with_original(File(path), self.folder, 1)
        self.assertFalse(result.passed)
        self.assertIn("marker", result.sentence)

    def check_saved(self, path):
        from fast.check_conditions import _open

        file = File(path)
        graph = _open(file)
        original = read_hf.read_model(self.folder)
        w = stored(file, original)
        table = w["model.embed_tokens.weight"]
        # The same two reply tokens have the same first-layer rotations at any start.
        expected = None
        for at in (0, 256, *range(275, 281), 510):
            ids = np.full(512, 5)
            ids[at] = original.config.page_id
            state = step(graph, {}, table[ids], ids, at, 1, 1)
            state = step(graph, state, table[ids], ids, at+1, 1, 1)
            keys = state["kv_cache_k_0"][:, :, at:at+2]
            if expected is None:
                expected = keys
            np.testing.assert_array_equal(keys, expected)

        rng = np.random.default_rng(312)
        for question in (1, 5, 70):
            n = 275+question
            ids = rng.integers(3, 250, size=n+3)
            ids[0], ids[1], ids[n+1] = 0, original.config.page_id, original.config.page_id
            rows = table[ids]
            rows[2:275] = rng.normal(0, .1, (273, 64))
            expected = original_logits(w, rows, n+1)
            for length in (8, 64):
                state = {}
                for start in range(0, n-1, length):
                    state = step(graph, state, rows, ids, start, min(n-1-start, length), length)
                for start in range(n-1, n+3):
                    state = step(graph, state, rows, ids, start, 1, 1)
                    self.assertLess(error(state["logits"].ravel(), expected[start]), 1e-4)

    def check_saved_border(self, path):
        """Run both prompt lengths on the CPU with the same nonzero cache."""
        from fast.cache_layout import slots_first
        from fast.check_logits import Question, Text, ask
        from fast.check_run import Program

        graph = File(path).decoder
        text = Text(np.arange(512) % 250)
        rng = np.random.default_rng(39)
        answers = {}

        def check(question, name, before, after):
            outside = np.r_[0:490, 493:512]
            np.testing.assert_array_equal(before[outside], after[outside])
            if question.count == 8:
                answers[name] = after.copy()
            else:
                np.testing.assert_allclose(answers[name], after, atol=1e-5)

        for size in (8, 64):
            # Compare the marker ports as caches too. The usual text check
            # assumes they start at zero and checks only that they stay zero.
            with patch.object(graph, "counter", return_value=set()):
                program = Program(graph, f"prefill_{size}")
            for name in program.cache_writes:
                if name not in text.cache:
                    old = rng.normal(size=program.port(name)[1]).astype("f4")
                    text.cache[name] = slots_first(old, 512)
            ask([Question(program, 490, size, filled=3)], text, 1, check)
            self.assertEqual(len(answers), 14)

    def test_boundary(self):
        small(self.folder)
        original = read_hf.read_model(self.folder)
        matrix = matrices(original)
        rng = np.random.default_rng(42)
        form = {"form": "max", "prompt": {"input": "embeddings"}, "decode": {"input": "tokens"}}
        graph = Model(Source(decoder.write_graph(original.config, form, (32, 8))))
        ids = np.zeros(512, int)
        # Compare all six families of cache ports, with sentinels on both sides.
        old = {name: rng.normal(size=t.shape) for name, t in graph.signature("prefill_32").inputs.items()
               if name.startswith("kv_cache_")}
        rows = rng.normal(size=(512, 64))
        a = step(graph, old, rows, ids, 490, 3, 32, matrix)
        b = step(graph, old, rows, ids, 490, 3, 8, matrix)
        for name, before in old.items():
            axis = 2 if name.startswith("kv_cache_k") else 3
            outside = np.r_[0:490, 493:512]
            np.testing.assert_array_equal(a[name].take(outside, axis), before.take(outside, axis))
            np.testing.assert_allclose(a[name], b[name], atol=1e-7)

    def test_makers(self):
        from tests.make_dash_oracle import inputs

        _, w, _ = small(self.folder)
        original = read_hf.read_model(self.folder)
        fixtures = json.loads(Path(__file__).with_name("dash_logits.json").read_text())
        for mark in (None, 501):
            tokens, rows = inputs(w, mark)
            found = dict(evaluate(original, rows, tokens, 500, 4))
            self.assertEqual(list(found), [127, 255, 498, 499, 500, 501, 502, 503])
            for at, scores in found.items():
                target = fixtures[str(mark)][str(at)]
                expected = np.array([-np.inf if x is None else x for x in target])
                self.assertLess(error(scores, expected), 1e-4)

    def proof_inputs(self):
        small(self.folder)
        c = read_hf.read_model(self.folder).config
        shapes = {name: (1, *shape) if len(shape) == 1 else shape
                  for name, shape in read_hf.shapes(c).items() if len(shape) < 3}
        form = {"form": "max", "prompt": {"input": "embeddings", "end": "logits"}, "decode": {"input": "tokens"}}
        return c, shapes, form

    def test_marker_coefficients(self):
        from fast.prove_new import ExpertWeights, prove_graph

        c, shapes, form = self.proof_inputs()
        constant = Graph.constant

        def shifted(g, values, shape, *args, **kwargs):
            if tuple(shape) == (1, 1, 1, c.cache) and np.array_equal(values, np.arange(c.cache)-256):
                values = values.copy()
                values[slots] += 1
            return constant(g, values, shape, *args, **kwargs)

        for slots in (slice(275, 280), 397):
            with self.subTest(slots=slots), patch.object(Graph, "constant", shifted):
                graph = decoder.write_graph(c, form, (8,))
                with self.assertRaisesRegex(Refused, "marker"):
                    prove_graph(graph, c, ExpertWeights(shapes))

        waves = ocr_dash.waves

        def forget(call, start):
            if start is not None:
                # Forget only a cached marker. Reading it for the first time still works.
                g = call.g
                here = g.reshape(call.input_pos, [1]*4)
                match = g.op(ocr_dash.OP.EQUAL, [start, g.constant([278], [1]*4, INT32)], [1]*4, ocr_dash.BOOL)
                start = g.select(match, here, start)
            return waves(call, start)

        with patch.object(ocr_dash, "waves", forget):
            graph = decoder.write_graph(c, form, (8,))
            with self.assertRaisesRegex(Refused, "keys"):
                prove_graph(graph, c, ExpertWeights(shapes))

    def test_guard_proof(self):
        from fast.prove_new import ExpertWeights, prove_graph

        c, shapes, form = self.proof_inputs()
        guard = ocr_dash.guard

        def ignore_extra(call, logits):
            if call.decode:
                call.page_count = call.g.cast(call.reply)  # one or more marks look alike
            return guard(call, logits)

        for fault in (lambda call, x: guard(call, x) if call.decode else x,
                      lambda call, x: x if call.decode else guard(call, x), ignore_extra):
            with self.subTest(fault=fault), patch.object(ocr_dash, "guard", fault):
                graph = decoder.write_graph(c, form, (8,))
                with self.assertRaisesRegex(Refused, "page count guard"):
                    prove_graph(graph, c, ExpertWeights(shapes))


def step(graph, state, rows, tokens, start, count, size, matrix=None):
    """Call the actual saved signature with zero padding and a live end."""
    s = graph.signature(f"prefill_{size}" if size > 1 else "decode")

    def saved(t):
        from fast.reading import numbers_of
        from fast.stored import StoredMatrix

        if t.type in ("INT4", "INT8") and t.place:
            if len(t.shape) == 4:
                # The expert operator reads the packed bytes and its own scales.
                at, length, _ = t.place
                return np.frombuffer(t.model.source.read(at, length), "i1").reshape(*t.shape[:3], -1)
            return numbers_of(StoredMatrix(s.graph, t), 0, t.shape[0]).astype("f8")

    end = start+count
    pos = np.arange(start, start+size)
    given = dict(state, embeddings=np.pad(rows[start:end], ((0, size-count), (0, 0))), tokens=tokens[start:end],
                 input_pos=np.where(pos < end, pos, 0), mask=(np.arange(512) <= pos[:, None]) & (pos[:, None] < end),
                 param_tensor=np.array([start, end, end, 0, 0, 0, 0]))
    inputs = {t: given.get(k, np.zeros(t.shape)).reshape(t.shape) for k, t in s.inputs.items()}
    outputs = simulate.run(s.graph, [inputs[t] for t in s.graph.inputs], matrix or saved)
    found = dict(zip(s.graph.outputs, outputs, strict=True))
    return {name: found[t] for name, t in s.outputs.items()}

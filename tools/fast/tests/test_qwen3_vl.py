"""Qwen3-VL checkpoints, picture vectors and prompt graphs."""
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_qwen_eye, pictures, qwen_eye, qwen_graph, read_hf
from fast.errors import Refused
from tests.picture_model import checkpoint, save
from tests.test_original import Folder, run_model
from tests.test_pictures import png
from tests.test_qwen_pictures import VISION as BASE_VISION, WORDS, eye

RELEASED = json.loads(Path(__file__).with_name("qwen3_vl.json").read_text())  # settings of the 2B, and what differs in the 4B and the 8B
VISION = BASE_VISION | dict(model_type="qwen3_vl", depth=5, deepstack_visual_indexes=[0, 2, 3])


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def tower():
    c, weights = eye(VISION)
    c = replace(c, deepstack=tuple(VISION["deepstack_visual_indexes"]))
    rng = np.random.default_rng(99)
    for name, shape in c.shapes():
        if name not in weights:
            weights[name] = rng.normal(1 if name.endswith("norm.weight") else 0, .08, shape).astype("f4")
    return c, weights


def small(folder):
    template = RELEASED["template"]
    config, data = checkpoint(folder, "qwen3_vl_text", processor=WORDS, template=template, static=False)
    text = config["text_config"]
    text["rms_norm_eps"] = 1e-6
    text["rope_parameters"]["mrope_section"] = [4, 2, 2]
    data = {"model.language_model." + k.removeprefix("language_model.model."): v for k, v in data.items() if k.startswith("language_model.")}
    data.update({"model." + k: ("F32", v) for k, v in tower()[1].items()})
    config = RELEASED["config"] | dict(text_config=text, vision_config=VISION, image_token_id=5, video_token_id=7,
                                          vision_start_token_id=6, vision_end_token_id=4)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "preprocessor_config.json").write_text(json.dumps(RELEASED["preprocessor"] | dict(patch_size=8)))
    tok = read(folder, "tokenizer")
    vocab = tok["model"]["vocab"]
    for i, word in [(7, "<|video_pad|>"), (8, "<|im_start|>"), (2, "<|im_end|>")]:
        token = tok["added_tokens"][i]
        del vocab[token["content"]]
        token["content"], vocab[word] = word, i
    (folder / "tokenizer.json").write_text(json.dumps(tok))
    (folder / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="<|im_end|>", pad_token="<pad>")))
    save(folder, data)
    return data


def plain(data, tokens, images, *, deep=True):
    """Run the four original text blocks in float64. Each image replaces one pad."""
    weights = {k.removeprefix("model.language_model."): v.astype("f8") for k, (_, v) in data.items() if "language_model" in k}
    table = weights["embed_tokens.weight"]
    rows, axes, current = [], [], 0
    pictures_left = iter(images)
    for token in tokens:
        if token == 5:
            height, width, vectors = next(pictures_left)
            rows.extend(vectors)
            axes.extend((current, current+y, current+x) for y, x in np.ndindex(height, width))
            current += max(height, width)
        else:
            rows.append(np.pad(table[token], (0, 3*64)))
            axes.append((current,)*3)
            current += 1
    h, *extra = np.hsplit(np.array(rows), 4)
    angle = np.array(axes).T[:, :, None] * 5000.**(-np.arange(8)/8)
    phases = angle[0].copy()
    for dim in (1, 2):
        phases[:, dim:6:3] = angle[dim, :, dim:6:3]
    phase = np.exp(1j*phases)

    def norm(x, key):
        return x / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-6) * weights[key + ".weight"]

    for i in range(4):
        layer = f"layers.{i}."
        a = layer + "self_attn."
        x = norm(h, layer + "input_layernorm")

        def heads(name):
            value = (x @ weights[a + name + "_proj.weight"].T).reshape(len(x), -1, 16).transpose(1, 0, 2)
            if name != "v":
                real, imag = np.split(norm(value, a + name + "_norm"), 2, -1)
                z = (real + 1j*imag) * phase
                value = np.concatenate([z.real, z.imag], -1)
            return value if name == "q" else value.repeat(2, 0)

        scores = heads("q") @ heads("k").swapaxes(1, 2) / 4
        scores[:, ~np.tri(len(h), dtype=bool)] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        values = (prob / prob.sum(-1, keepdims=True)) @ heads("v")
        h = h + values.transpose(1, 0, 2).reshape(len(h), -1) @ weights[a + "o_proj.weight"].T
        x = norm(h, layer + "post_attention_layernorm")
        gate, up = (x @ weights[layer + "mlp." + name + "_proj.weight"].T for name in ("gate", "up"))
        h += (gate / (1 + np.exp(-gate)) * up) @ weights[layer + "mlp.down_proj.weight"].T
        if deep and i < 3:
            h += extra[i]
    return norm(h, "norm") @ table.T


def square():
    c, weights = tower()
    rgb = np.broadcast_to(np.array([128, 255, 32], "u1"), (32, 32, 3))
    return 2, 2, check_qwen_eye.reference(c, weights, rgb, False)


class Pictures(Folder):
    def test_moe_processor_template(self):
        from fast import metadata
        from fast.chat_template import render
        from three_checkpoints import VL, small

        small(self.folder, VL)
        path = self.folder/"chat_template.jinja"
        processor = path.read_text()
        path.unlink()
        text = "{% for m in messages %}{{ m.role + ': ' + m.content }}{% endfor %}"
        tokens = read(self.folder, "tokenizer_config") | dict(chat_template=text)
        (self.folder/"tokenizer_config.json").write_text(json.dumps(tokens))
        config = read_hf.read_settings(self.folder, 256)[2]
        media = pictures.Pictures(self.folder)
        media.config = qwen_eye.settings(self.folder, config, 4, 8)
        # Qwen3-VL-30B-A3B-Instruct wraps each image pad in the two vision marks.
        image = "<|vision_start|><|image_pad|><|vision_end|>"
        user = dict(role="user", content=[dict(type="image"), dict(type="text", text="Hello")])
        path = self.folder/"chat_template.json"
        path.write_text(json.dumps(dict(chat_template=processor)))
        self.assertEqual(metadata.describe(self.folder, config)[2].author, text)
        chat = metadata.describe(self.folder, config, media=media)[2]
        self.assertEqual(render(chat.template, [user], add_generation_prompt=True),
                         "<|im_start|>user\n" + image + "Hello<|im_end|>\n<|im_start|>assistant\n")
        for mark in ("<|vision_start|>", "<|vision_end|>"):
            path.write_text(json.dumps(dict(chat_template=processor.replace(mark, ""))))
            with self.subTest(mark), self.assertRaisesRegex(Refused, "vision"):
                metadata.describe(self.folder, config, media=media)

    def write(self, bits=8, sizes="4,12", *more):
        path = self.folder / "result.litertlm"
        code, said = run_model(self.folder, path, "--pictures", "--picture-cells", sizes, "--picture-default", 4,
                               "--bits", bits, "--threads", 1, "--context", 256, *more)
        self.assertEqual(code, 0, said)
        self.assertIn("Videos", said)
        return path

    def test_text_bytes(self):
        from tests.tiny_file import behind_the_header

        small(self.folder)
        path = self.folder / "text.litertlm"
        code, said = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 256, "--prompt-lengths", "128,64,16")
        self.assertEqual(code, 0, said)
        self.assertEqual(sha256(behind_the_header(path)).hexdigest(), "98e78f8979e01bab96adbad208d0377d0dbf6de70859b627f082b2a38fb23458")

    def test_one_size(self):
        from fast.check_file import File
        from fast.check_rounding import compare_with_original

        small(self.folder)
        path = self.write(4, "4", "--picture-bits", 16, "--form", "picture_norm.mean_first")
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)
        self.check_word(path)

    def check_word(self, path):
        from fast import embedder
        from fast.container import Container
        from fast.old_graph import Tensor

        config = read_hf.read_settings(self.folder, 256)[2]
        original = Tensor.values

        def nonzero(tensor):
            values = original(tensor)
            if values.shape == (1, 196):
                values = values.copy()
                values[0, 0] = 1
            return values

        with patch.object(Tensor, "values", nonzero), self.assertRaisesRegex(Refused, "zeros"):
            embedder.table_of(Container(path), config, padding=196)

    def test_cpu_answers_and_prompts(self):
        import litert_lm as lm
        from fast.check_template import prompt_writer
        from fast.read_lm import OldFile
        from fast.template_render import render

        data = small(self.folder)
        path = self.write()
        model = OldFile(path)
        self.assertEqual(model.config.vectors_between, (0, 1, 2))
        self.assertLess(model.prove(), 1e-11)
        image = png(self.folder / "cell.png", 32, 32)
        text = dict(type="text", text="Hello")
        user = lambda *parts: dict(role="user", content=list(parts))
        first = user(image, text)
        talks = [[first], [user(image, text, image)], [first, dict(role="assistant", content="Yes"), user(text)], [user(text)]]
        author = RELEASED["template"]
        cpu = lm.Backend.CPU(thread_count=1)
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
                str(path), backend=cpu, vision_backend=cpu, max_num_images=2, cache_dir=str(self.folder)) as engine:
            write = prompt_writer(engine, lm)
            for messages in talks:
                self.assertEqual(write(messages, {}), render(author, messages, add_generation_prompt=True))
            tokens = engine.tokenize(write([first], {}))
            with self.assertRaises(Exception):
                write([user(dict(type="video", path=image["path"]))], {})
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                talk.send_message(first, max_output_tokens=5)
                trace = talk.get_debug_artifacts().trace_log_path.read_text().splitlines()
                got = [t for line in trace for t in json.loads(line)["token_ids"][0]]
        images, want = [square()], []
        for _ in range(5):
            want.append(int(plain(data, tokens + want, images)[-1].argmax()))
        self.assertNotEqual(want[0], plain(data, tokens, images, deep=False)[-1].argmax())
        self.assertEqual(got, want)


def graph_scores(c, original, rows, cuts, answer):
    from fast import decoder, simulate
    from fast.container import Source
    from fast.old_graph import Model
    from fast.prove_new import stand_in_by_name
    from tests.test_writer import random_weights

    numbers = random_weights(c)
    for name, w in original.weights.items():
        numbers.made[name] = w.rows(0, w.shape[0]).astype("f8")
    for name, w in original.vectors.items():
        numbers.made[name] = np.frombuffer(w.codes(0, 1), "f4").astype("f8")
    form = dict(prompt=dict(end="logits"))
    model = Model(Source(decoder.write_graph(c, form, sorted(set(cuts)))))
    seen, state, scores = 0, {}, []
    for count in (*cuts, 1):
        decode = seen == len(rows)
        call = model.signature("decode" if decode else f"prefill_{count}")
        end = seen + count
        at = np.arange(seen, end)
        inputs = dict(input_pos=at, tokens=np.array([answer]), embeddings=rows[seen:end],
                      mask=np.arange(c.cache) <= at[:, None], param_tensor=np.array([seen, end, end, 0, 0, 0, 0]))
        values = {t: inputs[name].reshape(t.shape) if name in inputs else state.get(name, np.zeros(t.shape))
                  for name, t in call.inputs.items()}
        outputs = simulate.run(call.graph, [values[t] for t in call.graph.inputs], stand_in_by_name(numbers))
        results = dict(zip(call.graph.outputs, outputs, strict=True))
        state = {name: results[t] for name, t in call.outputs.items()}
        scores.append(state.pop("logits").ravel())
        seen = end
    return np.array(scores)


class Trials(Folder):
    def setUp(self):
        super().setUp()
        self.data = small(self.folder)
        self.original = read_hf.read_model(self.folder, 64)
        self.c = replace(self.original.config, places=(4, 2, 2), vectors_between=(0, 1, 2), prefill_input="embeddings", decode_input="tokens")

    def test_prompts(self):
        from fast.check_pictures import pixels

        c, weights = tower()
        table = self.data["model.language_model.embed_tokens.weight"][1]
        for tokens in ([5, 23, 24], [21, 22, 5], [5, 22, 5], [21, 5, 23], [21, 22, 23]):
            images, rows = [], []
            for token in tokens:
                if token != 5:
                    rows.append(np.pad(table[token], (0, 196)))
                    continue
                h, w = (3, 2) if images else (2, 3)
                vectors = check_qwen_eye.reference(c, weights, pixels(c, h, w), False)
                images.append((h, w, vectors))
                places = np.column_stack([np.arange(h*w), *np.indices((h, w)).reshape(2, -1), np.zeros(h*w)])
                places[-1, -1] = h*w - max(h, w)
                rows.extend(np.hstack([vectors, places]))
            expected = plain(self.data, tokens + [25], images)
            for cuts in ([len(rows)], [1, len(rows)-2, 1], [1]*len(rows)):
                got = graph_scores(self.c, self.original, np.array(rows), cuts, 25)
                np.testing.assert_allclose(got, expected[np.cumsum([*cuts, 1])-1], atol=2e-6, rtol=0)

    def test_decoder_faults(self):
        from fast import decoder, places
        from fast.prove_new import prove_graph
        from tests.test_writer import random_weights

        c = self.c
        original = places.extra

        def next_word(call, layer):
            x = original(call, layer)
            if layer or call.t == 1:
                return x
            # Copy the first picture vector onto the next word. Keep the picture unchanged.
            indices = np.arange(call.t)
            indices[1] = 0
            return call.g.gather(x, call.g.integers(indices), 1)

        def graph(config=c):
            return decoder.write_graph(config, dict(prompt=dict(end="logits")), [8, 1])

        def check(built):
            return prove_graph(built, c, random_weights(c))

        self.assertLess(check(graph()), 1e-11)
        with patch.object(places, "extra", lambda call, layer: original(call, (layer + 1) % 3)):
            swapped = graph()
        with patch.object(places, "extra", next_word):
            moved = graph()
        for name, broken in (("order", swapped), ("word", moved), ("missing", graph(replace(c, vectors_between=(0, 2))))):
            with self.subTest(name=name), self.assertRaises(Refused):
                check(broken)
        with patch.object(places, "extra", lambda call, layer: original(call, min(layer, 2))):
            late = graph(replace(c, vectors_between=(0, 1, 3)))
        with self.assertRaises(Refused):
            check(late)


class Encoder(Folder):
    def check(self, c, weights):
        path = self.folder / "eye"
        with path.open("wb") as stream:
            stream.writelines(qwen_graph.encoder(c, weights).graph())
        return check_qwen_eye.verify(c, weights, [path], 1)

    def test_sizes_and_forms(self):
        from fast.check_pictures import grids
        from tests.picture_counts import COMMON, PARTS

        c, weights = tower()
        for bits, forms in [(8, ()), (16, (*COMMON, PARTS[0], "picture_norm.mean_first")), (8, (*COMMON, PARTS[1]))]:
            sizes = replace(c, bits=bits, smaller=(4, 12), forms=frozenset(forms))
            results = self.check(sizes, weights)
            self.assertEqual(len(results), sum(len(grids(n)) for n in (4, 12, 24)))
            self.assertLess(max(x["unexplained"] for x in results), 1e-5)
            self.assertLess(max(x["encoder"] for x in results), .04 if bits == 8 else .003)

    def test_faults(self):
        c, weights = tower()
        c = replace(c, cells=6, smaller=(4,))
        make, standing = qwen_graph.merger, qwen_graph.standing

        def off(g, c, *args):
            mask, columns = standing(g, c, *args)
            columns[1] = g.add(columns[1], g.number(1, [1, 1, 1]))
            return mask, columns

        with patch.object(qwen_graph, "standing", off), self.assertRaisesRegex(Refused, "places"):
            self.check(c, weights)
        with patch.object(qwen_graph, "merger", lambda i: make(1 if i == 2 else i)), self.assertRaisesRegex(Refused, "DeepStack 2"):
            self.check(c, weights)

    def test_released_headers(self):
        """The names and shapes of the towers on Hugging Face, by a sum over the sorted list."""
        for size, wide in ("2", 8196), ("4", 10244), ("8", 16388):
            config = RELEASED["config"] | RELEASED["others"].get(size, {})
            (self.folder / "config.json").write_text(json.dumps(config))
            (self.folder / "preprocessor_config.json").write_text(json.dumps(RELEASED["preprocessor"]))
            text, _, decoder = read_hf.read_settings(self.folder, 4096)
            c = qwen_eye.settings(self.folder, decoder, 196, 8)
            rows = sorted((name.split("visual.", 1)[1], list(shape)) for name, shape in c.shapes())
            tower = RELEASED["towers"][size]
            self.assertEqual((len(rows), sha256("\n".join(f"{n} {x}" for n, x in rows).encode()).hexdigest()), (tower["tensors"], tower["sha256"]))
            self.assertEqual(c.width, wide)
            self.assertEqual(text["rope_scaling"]["mrope_section"], [24, 20, 20])
            single = replace(c, deepstack=())
            delta = pictures.memory(c)["live_bytes"] - pictures.memory(single)["live_bytes"]
            self.assertGreaterEqual(delta, c.cells * c.text * 3 * 4)
            self.assertEqual(pictures.memory(c)["matrix_values"] - pictures.memory(single)["matrix_values"],
                             3*4*c.hidden*(4*c.hidden+c.text))

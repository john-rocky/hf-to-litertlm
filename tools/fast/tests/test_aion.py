"""Check both Aion rotations and the window against the authors' decoder on a whole prefix."""
import json
import math
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from fast import check_rounding, decoder, metadata, model, read_hf
from fast.chat_template import AGAIN, ASSISTANT, SYSTEM, USER, TemplateError, parts, render
from fast.check_text import TEXT
from fast.errors import Refused, Unusable
from fast.hf_config import to_config
from fast.text_inputs import DAY
from fast.check_file import File
from fast.check_logits import Question, Text, _keep_rows, ask
from fast.check_run import Program
import makers
from test_original import Folder, write_original

HERE = makers.folders()["aion"]
SETTINGS = json.loads((HERE / "config.json").read_text())
TEMPLATE = (HERE / "chat_template.jinja").read_text()
FULL, NEAR = "full_attention", "sliding_attention"


def checkpoint(folder, bits):
    c = dict(SETTINGS, hidden_size=64, intermediate_size=64, num_attention_heads=6, num_key_value_heads=2,
             head_dim=16, num_hidden_layers=2, layer_types=[NEAR, FULL], sliding_window=9, vocab_size=128,
             bos_token_id=1, pad_token_id=1, eos_token_id=2)
    shapes = {"model.embed_tokens.weight": (128, 64), "model.norm.weight": (64,)}
    layer = {"input_layernorm.weight": (64,), "post_attention_layernorm.weight": (64,),
             "self_attn.q_norm.weight": (16,), "self_attn.k_norm.weight": (16,),
             "self_attn.q_proj.weight": (96, 64), "self_attn.k_proj.weight": (32, 64),
             "self_attn.v_proj.weight": (32, 64), "self_attn.o_proj.weight": (64, 96)}
    layer.update({f"mlp.{part}_proj.weight": (64, 64) for part in ("gate", "up", "down")})
    shapes.update({f"model.layers.{i}.{key}": size for i in range(2) for key, size in layer.items()})
    random = np.random.default_rng(42)
    weights = {}
    for key, shape in shapes.items():
        if len(shape) == 1:
            value = random.normal(1, .2, shape)
        elif bits == 8:
            value = random.integers(-80, 81, shape)
            value[np.arange(shape[0]), random.integers(shape[1], size=shape[0])] = 127
            value = value / 512
        else:
            value = random.integers(-7, 8, shape)
            if key == "model.embed_tokens.weight":
                value = 7 * np.sign(value)  # Exact also when lookup uses eight bits.
            value[:, ::32] = 7
            value = value / 64
        weights[key] = value.astype("<f4")
    write_original(folder, "aion_instruct", weights)
    (folder / "config.json").write_text(json.dumps(c))
    (folder / "generation_config.json").write_text(json.dumps(dict(eos_token_id=[2, 1])))
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    path = folder / "tokenizer.json"
    tokens = json.loads(path.read_text())
    tokens["added_tokens"][1]["content"] = "<|endoftext|>"
    words = [x["content"] for x in tokens["added_tokens"]] + TEXT.split() + [f"word{i}" for i in range(128)]
    tokens["model"]["vocab"] = {w: i for i, w in enumerate(list(dict.fromkeys(words))[:128])}
    tokens["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    path.write_text(json.dumps(tokens))
    return c, weights


def rotary(parameters, width, positions):
    """YaRN changes the slow pairs and multiplies both the cosine and sine."""
    base = parameters["rope_theta"]
    rate = base ** (-np.arange(0, width, 2) / width)
    gain = 1.
    if parameters["rope_type"] == "yarn":
        factor = parameters["factor"]
        before = parameters["original_max_position_embeddings"]

        def pair(beta):
            return width * math.log(before / (2 * math.pi * beta)) / (2 * math.log(base))

        low = max(0, math.floor(pair(parameters["beta_fast"])))
        high = min(width - 1, math.ceil(pair(parameters["beta_slow"])))
        ramp = np.clip((np.arange(width // 2) - low) / (high - low), 0, 1)
        rate = rate * (1 - ramp) + (rate / factor) * ramp
        gain = 1 + .1 * math.log(factor)
    angles = np.outer(positions, rate)
    angles = np.concatenate((angles, angles), axis=-1)
    return gain * np.cos(angles), gain * np.sin(angles)


def logits(c, weights, tokens):
    """Recompute the whole prefix in the original names, without a cache or joined matrices."""
    w = {k: v.astype("f8") for k, v in weights.items()}
    table = w["model.embed_tokens.weight"]
    h = table[tokens]
    positions = np.arange(len(tokens))
    heads, kv, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]

    def norm(x, gain):
        return gain * x / np.sqrt((x*x).mean(-1, keepdims=True) + c["rms_norm_eps"])

    for i, kind in enumerate(c["layer_types"]):
        prefix = f"model.layers.{i}."
        cos, sin = rotary(c["rope_parameters"][kind], d, positions)

        def project(name, count):
            y = x @ w[prefix + "self_attn." + name + "_proj.weight"].T
            return y.reshape(len(x), count, d).transpose(1, 0, 2)

        def rotate(y):
            first, second = np.split(y, 2, -1)
            return y * cos + np.concatenate((-second, first), -1) * sin

        residual = h
        x = norm(h, w[prefix + "input_layernorm.weight"])
        q = norm(project("q", heads), w[prefix + "self_attn.q_norm.weight"])
        k = norm(project("k", kv), w[prefix + "self_attn.k_norm.weight"])
        v = project("v", kv)
        q, k = rotate(q), rotate(k)
        scores = q @ k.repeat(heads // kv, 0).swapaxes(1, 2) / math.sqrt(d)
        age = positions[:, None] - positions
        allowed = age >= 0
        if kind == NEAR:
            allowed &= age < c["sliding_window"]
        scores[:, ~allowed] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        y = prob @ v.repeat(heads // kv, 0)
        y = y.transpose(1, 0, 2).reshape(len(x), heads * d)
        h = residual + y @ w[prefix + "self_attn.o_proj.weight"].T
        residual = h
        x = norm(h, w[prefix + "post_attention_layernorm.weight"])
        gate = x @ w[prefix + "mlp.gate_proj.weight"].T
        up = x @ w[prefix + "mlp.up_proj.weight"].T
        h = residual + (gate / (1 + np.exp(-gate)) * up) @ w[prefix + "mlp.down_proj.weight"].T
    return norm(h, w["model.norm.weight"]) @ table.T


def run(programs, ids, count, length):
    """The prompt graphs write only caches. Decode the last token and the next two."""
    text = Text(ids)
    start = 0
    while start < count + 2:
        size = length if start < count - 1 else 1
        filled = min(size, count - 1 - start) if size > 1 else 1
        question = Question(programs[size], start, size, writes=True, filled=filled)
        ask([question], text, 1, lambda q, name, before, after: _keep_rows(q, name, after, text))
        if size == 1:
            yield question.answers["logits"].ravel()
        start += filled


class Aion(Folder):
    def test_published(self):
        for name in ("config.json", "generation_config.json", "tokenizer_config.json", "chat_template.jinja"):
            (self.folder / name).write_bytes((HERE / name).read_bytes())
        tensors = json.loads((HERE / "tensors.json").read_text())
        header, offset = {}, 0
        for name, (dtype, shape) in tensors.items():
            self.assertEqual(dtype, "BF16")
            end = offset + 2 * math.prod(shape)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
            offset = end
        raw = json.dumps(header).encode()
        with (self.folder / "model.safetensors").open("wb") as file:
            file.write(len(raw).to_bytes(8, "little") + raw)
            file.truncate(file.tell() + offset)
        original = read_hf.read_model(self.folder)
        c = original.config
        self.assertEqual((c.layers, c.hidden, c.heads, c.kv_heads, c.head_dim, c.ffn), (28, 2048, 24, 8, 128, 8192))
        self.assertEqual((c.qk_norm, c.q_scale, c.norm_eps), ("before", 128**-.5, 1e-6))
        self.assertEqual((c.cache, c.window, c.theta), (4032, 2048, 32000))
        self.assertEqual(c.frequency_layers, (2, 3, 4, 9, 13, 15, 16))
        self.assertEqual(c.window_layers, tuple(i for i in range(28) if i not in c.frequency_layers))
        cos, sin = rotary(SETTINGS["rope_parameters"][FULL], 128, [1])
        np.testing.assert_allclose(c.frequencies, np.arctan2(sin, cos)[0, :64])
        self.assertAlmostEqual(c.rope_gain, 1 + .1 * math.log(16))
        self.assertIs(original.weights["head"], original.weights["embed"])
        checked, extra, _, _, tied = check_rounding._original(self.folder)
        self.assertEqual(extra, [])
        self.assertTrue(tied)
        self.assertEqual(len(checked), len(tensors) + 1)
        names = {"first norm": "input_layernorm", "second norm": "post_attention_layernorm",
                 "qn": "self_attn.q_norm", "kn": "self_attn.k_norm"}
        names.update({k: f"self_attn.{k}_proj" for k in "qkvo"})
        names.update({k: f"mlp.{k}_proj" for k in ("gate", "up", "down")})
        for (i, role), tensor in checked.items():
            if i is not None:
                shape = tensors[f"model.layers.{i}.{names[role]}.weight"][1]
                self.assertEqual(tensor.data.shape, (shape[0], math.prod(shape[1:])))
        self.assertEqual(checked[None, "head"].data.shape, (200029, 2048))
        self.assertEqual(to_config(SETTINGS, 32768).cache, 32768)
        with self.assertRaisesRegex(Unusable, "32768"):
            to_config(SETTINGS, 32772)

        words = {"<|endoftext|>": 199999, "<|end|>": 200020}
        doc = dict(added_tokens=[dict(content=w, id=i, special=True) for w, i in words.items()],
                   model=dict(type="WordLevel", vocab=words))
        (self.folder / "tokenizer.json").write_text(json.dumps(doc))
        sections, notes, _ = metadata.describe(self.folder, c)
        self.assertTrue(any(DAY.date().isoformat() in note for note in notes))
        self.check_chat(metadata.LlmMetadata.FromString(sections[0][2]), [200020, 199999])

    def check_chat(self, meta, stops):
        self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens], [[i] for i in stops])
        template = meta.jinja_prompt_template
        self.assertNotIn("strftime_now", template)
        self.assertNotIn("generation %}", template)
        for talk in ([USER], [SYSTEM, USER, ASSISTANT, AGAIN]):
            for date in ({}, dict(current_date="2030-01-02")):
                args = dict(add_generation_prompt=True, **date)
                expected = render(TEMPLATE, talk, strftime_now=DAY.strftime, **args)
                self.assertEqual(render(template, parts(talk), **args), expected)
        for role in ("system", "user", "assistant"):
            for word in ("<|end|>", "<|tool_call|>", "<|system|>"):
                with self.subTest(role=role, word=word), self.assertRaisesRegex(TemplateError, "reserved"):
                    render(template, parts([dict(role=role, content="say " + word)]))

    def test_rotation_defaults(self):
        base = {k: v for k, v in SETTINGS.items() if k not in ("rope_parameters", "rope_scaling")}
        for key in ("rope_parameters", "rope_scaling"):
            self.assertEqual(to_config(base | {key: {}}), to_config(base))

    def test_outer_base(self):
        local = {NEAR: {"rope_theta": 9000.}, FULL: {"rope_theta": 50000.}}
        explicit = dict(SETTINGS, rope_parameters=local)
        self.assertEqual(to_config(dict(explicit, rope_theta=None)), to_config(explicit))
        with self.assertRaisesRegex(Refused, "rope_theta"):
            to_config(dict(SETTINGS, rope_parameters={FULL: local[FULL]}, rope_theta=None))

    def test_settings(self):
        minimal = {k: SETTINGS[k] for k in ("architectures", "model_type")}
        self.assertEqual(to_config(minimal), to_config(dict(SETTINGS, layer_types=None)))
        self.assertEqual(to_config(dict(minimal, num_key_value_heads=None)).kv_heads, 24)
        self.assertEqual(to_config(SETTINGS, 256).frequency_layers, (2, 3, 4, 9, 13, 15, 16))
        self.assertEqual(to_config(SETTINGS, 256).window_layers, ())
        local = {NEAR: {"rope_theta": 9000.}, FULL: {"rope_theta": 50000.}}
        c = to_config(dict(SETTINGS, rope_parameters=local), 256)
        self.assertEqual((c.theta, c.frequency_layers), (9000., (2, 3, 4, 9, 13, 15, 16)))
        np.testing.assert_allclose(c.frequencies, 50000. ** (-np.arange(64) / 64), rtol=2e-7)
        plain = dict(SETTINGS, rope_parameters={"rope_theta": 9000.})
        self.assertEqual(to_config(plain), to_config(dict(plain, rope_parameters=dict.fromkeys((FULL, NEAR), plain["rope_parameters"]))))
        for key, value in dict(attention_bias=True, mlp_bias=True, hidden_act="gelu", head_dim=True, hidden_size=0,
                               rms_norm_eps=0., tie_word_embeddings=None, num_key_value_heads=7, sliding_window=None,
                               use_sliding_window=False, layer_types=["attention"]*28, num_hidden_layers=27,
                               some_new_scale=1., some_new_norm="wrong", auto_map={"AutoModel": "other"}).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                to_config(SETTINGS | {key: value})
        rope = SETTINGS["rope_parameters"]
        for wrong in ({NEAR: rope[FULL]}, {FULL: {"rope_type": "dynamic"}}, {NEAR: "broken"},
                      {FULL: rope[FULL] | {"factor": -1}}, {NEAR: {"rope_theta": 0}}, {"other": 1}):
            with self.subTest(wrong=wrong), self.assertRaises(Refused):
                to_config(dict(SETTINGS, rope_parameters=rope | wrong))

    def compare(self, path, settings, weights):
        file = File(path)
        raw = next(data for (kind, _), data in file.others().items() if kind == "LlmMetadataProto")
        self.check_chat(metadata.LlmMetadata.FromString(raw.tobytes()), [2, 1])
        programs = {n: Program(file.decoder, "decode" if n == 1 else f"prefill_{n}") for n in (1, 8, 64)}
        ids = np.random.default_rng(59).integers(3, 128, 73)
        expected = logits(settings, weights, ids)
        for count in (1, 5, 70):
            for size in (8, 64):
                for prefix in (count, count + 1):
                    actual = list(run(programs, ids, prefix, size))
                    np.testing.assert_allclose(actual, expected[prefix-1:prefix+2], atol=1e-5, rtol=1e-5)

    def test_files(self):
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        for bits in (8, 4):
            with self.subTest(bits=bits):
                settings, weights = checkpoint(self.folder, bits)
                out = self.folder / f"new{bits}.litertlm"
                args = parser.parse_args(["model", str(self.folder), str(out), "--bits", str(bits), "--no-gpu",
                                          "--context", "256", "--prompt-lengths", "64,8", "--threads", "1"])
                with redirect_stdout(StringIO()) as log:
                    result = args.run(args)
                self.assertEqual(result, 0, log.getvalue())
                self.assertIn("answers   ok", log.getvalue())
                self.assertIn(DAY.date().isoformat(), log.getvalue())
                self.compare(out, settings, weights)
                if bits == 8:
                    self.check_runtime(out)

    def check_runtime(self, path):
        import litert_lm as lm

        with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=str(self.folder)) as engine:
            with engine.create_conversation(messages=[SYSTEM], extra_context={"current_date": "2030-01-02"}) as talk:
                expected = render(TEMPLATE, [SYSTEM, USER], add_generation_prompt=True, current_date="2030-01-02")
                self.assertEqual(talk.render_message_to_string(USER), expected)
            with engine.create_conversation() as talk, self.assertRaisesRegex(RuntimeError, "reserved"):
                talk.render_message_to_string(dict(role="user", content="say <|assistant|>"))

    def test_graph_faults(self):
        from dataclasses import replace
        from unittest.mock import patch

        from fast.prove import Weights
        from fast.prove_new import prove_graph

        c = to_config(checkpoint(self.folder, 8)[0], 256)

        def proof(written, expected=c):
            shapes = {key: (1, *shape) if len(shape) == 1 else shape for key, shape in read_hf.shapes(expected).items()}
            graph = decoder.write_graph(written, "max", (16, 8, 1))
            prove_graph(graph, expected, Weights(shapes))

        proof(c)
        for fault in (dict(frequency_layers=(0,)), dict(window=10), dict(window=8), dict(rope_gain=1.), dict(q_scale=.5)):
            with self.subTest(fault=fault), self.assertRaises(Refused):
                proof(replace(c, **fault))

        # Aion is bias-free. Exercise the same projection check with a biased source.
        biased = replace(c, qkv_bias=True)
        proof(biased, biased)
        with self.assertRaises(Refused):
            proof(c, biased)

        waves, swiglu = decoder.waves_of_slots, decoder.swiglu

        def ahead(config, front):
            return tuple(np.roll(x, -1, axis=0) for x in waves(config, front))

        def reversed_gate(g, row, **how):
            batch, count, both = g.shapes[row]
            shape = [batch, count, both // 2]
            halves = [g.slice(row, [0, 0, start], shape) for start in (both // 2, 0)]
            return swiglu(g, g.concat(halves, 2), **how)

        def wrong_residual(call, layer, h):
            if layer == 0:  # Skip the attention contribution to the second residual.
                call.g.sub.operators[-1].inputs[0] = call.vectors_in

        for owner, name, wrong in ((decoder, "waves_of_slots", ahead), (decoder, "swiglu", reversed_gate),
                                   (decoder.Call, "passed", wrong_residual)):
            with self.subTest(fault=name), patch.object(owner, name, wrong), self.assertRaises(Refused):
                proof(c)

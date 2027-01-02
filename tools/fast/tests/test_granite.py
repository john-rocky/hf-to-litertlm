"""Granite H and PowerMoE checkpoints with the original packing of the experts."""
import json
import math
from argparse import ArgumentParser
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_original import Folder, write_original
from fast import blocks, check_rounding, decoder, metadata, model, read_hf, read_lm, tool_calls
from fast.chat_template import USER, SYSTEM, parts, render
from fast.check_file import File
from fast.errors import Differs, Refused
from fast.hf_config import to_config
from fast.prove_new import ExpertWeights, prove_graph
from fast.record import Config
from fast.check_text import TEXT

HERE = Path(__file__).parent
DATA = json.loads((HERE / "granite.json").read_text())
MODELS, TEMPLATE = DATA["models"], DATA["template"]
LIBRARY = {"router.layer.weight": "router.weight", "input_linear.weight": "experts.gate_up_proj",
           "output_linear.weight": "experts.down_proj"}


def write_weights(folder, c, weights):
    write_original(folder, "llama", weights)
    (folder / "config.json").write_text(json.dumps(c))


def checkpoint(folder, experts=0, plain=False, packed=False):
    key = "powermoe-3b" if plain else "granite-4.0-h-" + ("tiny" if experts else "micro")
    c = dict(MODELS[key]["config"], num_hidden_layers=3, hidden_size=64, vocab_size=128, num_attention_heads=4,
             num_key_value_heads=2, intermediate_size=32, num_local_experts=experts, num_experts_per_tok=2 if experts else 0,
             embedding_multiplier=2., residual_multiplier=.5, attention_multiplier=.125, logits_scaling=4.,
             bos_token_id=2, eos_token_id=2, pad_token_id=0)
    if not plain:
        c.update(layer_types=["mamba", "attention", "mamba"], shared_intermediate_size=64, mamba_n_heads=8,
                 mamba_d_head=16, mamba_d_state=32)
    sizes = {"model.embed_tokens.weight": (128, 64), "model.norm.weight": (64,)}
    for i, layer in enumerate(c.get("layer_types", ["attention"] * 3)):
        parts = {"input_layernorm.weight": (64,), "post_attention_layernorm.weight": (64,)}
        if layer == "mamba":
            parts.update({"mamba.in_proj.weight": (328, 64), "mamba.out_proj.weight": (64, 128),
                          "mamba.conv1d.weight": (192, 1, 4), "mamba.conv1d.bias": (192,), "mamba.norm.weight": (128,),
                          "mamba.A_log": (8,), "mamba.D": (8,), "mamba.dt_bias": (8,)})
        else:
            parts.update({f"self_attn.{role}_proj.weight": (rows, 64) for role, rows in zip("qkvo", (64, 32, 32, 64))})
        if not plain:
            parts.update({"shared_mlp.input_linear.weight": (128, 64), "shared_mlp.output_linear.weight": (64, 64)})
        if experts:
            parts.update({"block_sparse_moe.input_linear.weight": (experts, 64, 64),
                          "block_sparse_moe.output_linear.weight": (experts, 64, 32),
                          "block_sparse_moe.router.layer.weight": (experts, 64)})
        sizes.update({f"model.layers.{i}.{part}": shape for part, shape in parts.items()})
    random = np.random.default_rng(42)
    weights = {}
    for name, shape in sizes.items():
        if len(shape) == 1 or "conv1d" in name:
            mean = 1 if "norm" in name or name.endswith(".D") else -1 if "dt_bias" in name else 0
            value = random.normal(mean, .3 if "conv1d" in name else .1, shape)
        else:
            # Give each row an exact INT8 scale, so a packing error cannot hide in rounding noise.
            value = random.integers(-88, 89, shape)
            # Packing splits each shared output row into independently rounded expert widths.
            width = c["intermediate_size"] if packed and name.endswith("shared_mlp.output_linear.weight") else shape[-1]
            rows = value.reshape(-1, width)
            rows[np.arange(len(rows)), random.integers(width, size=len(rows))] = 127
            value = value / 512
        weights[name] = value.astype("<f4")
    write_weights(folder, c, weights)
    if not plain:
        (folder / "chat_template.jinja").write_text(TEMPLATE)
    tokenizer = folder / "tokenizer.json"
    tokens = json.loads(tokenizer.read_text())
    if not plain:
        tokens["added_tokens"][1]["content"] = "<|start_of_role|>"
        tokens["added_tokens"][2]["content"] = "<|end_of_text|>"
    words = list(dict.fromkeys(TEXT.split() + [f"word{i}" for i in range(125)]))[:125]
    vocab = [t["content"] for t in tokens["added_tokens"]] + words
    tokens["model"]["vocab"] = {w: i for i, w in enumerate(vocab)}
    tokens["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    tokenizer.write_text(json.dumps(tokens))
    return c, weights


def silu(x):
    return x / (1 + np.exp(-x))


def norm(x, gain, eps):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps) * gain


def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def attention(c, w, x, rotate):
    h, k, d = c["num_attention_heads"], c["num_key_value_heads"], x.shape[1] // c["num_attention_heads"]
    q, key, v = [(x @ w[f"self_attn.{name}_proj.weight"].T).reshape(len(x), n, d) for name, n in zip("qkv", (h, k, k))]
    if rotate:
        angle = np.arange(len(x))[:, None, None] * c["rope_theta"] ** (-np.arange(d // 2) / (d // 2))

        def turn(row):
            a, b = np.split(row, 2, -1)
            return np.concatenate([a*np.cos(angle) - b*np.sin(angle), b*np.cos(angle) + a*np.sin(angle)], -1)

        q, key = turn(q), turn(key)
    scores = np.einsum("thd,shd->hts", q, key.repeat(h // k, 1)) * c["attention_multiplier"]
    scores[:, np.triu(np.ones((len(x), len(x)), bool), 1)] = -np.inf
    output = np.einsum("hts,shd->thd", softmax(scores), v.repeat(h // k, 1))
    return output.reshape(x.shape) @ w["self_attn.o_proj.weight"].T


def mamba(c, w, x):
    heads, width, size = c["mamba_n_heads"], c["mamba_d_head"], c["mamba_d_state"]
    z, rows, dt = np.split(x @ w["mamba.in_proj.weight"].T, [heads * width, -heads], -1)
    history = np.pad(rows, ((3, 0), (0, 0)))
    taps = w["mamba.conv1d.weight"][:, 0]
    conv = sum(history[j:j+len(x)] * taps[:, j] for j in range(4)) + w["mamba.conv1d.bias"]
    values, b, read = np.split(silu(conv), [heads * width, heads * width + size], -1)
    dt = np.logaddexp(0., dt + w["mamba.dt_bias"])
    rate = -np.exp(w["mamba.A_log"])
    state = np.zeros((heads, width, size))
    out = []
    for t, u in enumerate(values.reshape(-1, heads, width)):
        state *= np.exp(rate * dt[t])[:, None, None]
        state += dt[t, :, None, None] * u[:, :, None] * b[t]
        out.append(state @ read[t] + u * w["mamba.D"][:, None])
    y = np.array(out).reshape(z.shape) * silu(z)
    return norm(y, w["mamba.norm.weight"], c["rms_norm_eps"]) @ w["mamba.out_proj.weight"].T


def feed(x, inputs, output):
    gate, up = np.split(x @ inputs.T, 2, -1)
    return (silu(gate) * up) @ output.T


def logits(c, weights, tokens):
    """Run the entire prefix from zero state, using the checkpoint's own names and scales."""
    table = weights["model.embed_tokens.weight"].astype("f8")
    h = table[tokens] * c["embedding_multiplier"]
    for i, layer in enumerate(c.get("layer_types", ["attention"] * c["num_hidden_layers"])):
        prefix = f"model.layers.{i}."
        w = {k[len(prefix):]: v.astype("f8") for k, v in weights.items() if k.startswith(prefix)}
        x = norm(h, w["input_layernorm.weight"], c["rms_norm_eps"])
        y = mamba(c, w, x) if layer == "mamba" else attention(c, w, x, "layer_types" not in c)
        h += y * c["residual_multiplier"]
        x = norm(h, w["post_attention_layernorm.weight"], c["rms_norm_eps"])
        y = np.zeros_like(x)
        if c["num_local_experts"]:
            scores = x @ w["block_sparse_moe.router.layer.weight"].T
            for t, row in enumerate(scores):
                picked = np.argsort(-row)[:c["num_experts_per_tok"]]
                for expert, share in zip(picked, softmax(row[picked])):
                    y[t] += share * feed(x[t], w["block_sparse_moe.input_linear.weight"][expert],
                                         w["block_sparse_moe.output_linear.weight"][expert])
        if "shared_intermediate_size" in c:
            y += feed(x, w["shared_mlp.input_linear.weight"], w["shared_mlp.output_linear.weight"])
        h += y * c["residual_multiplier"]
    return norm(h, weights["model.norm.weight"], c["rms_norm_eps"]) @ table.T / c["logits_scaling"]


def stored(t):
    if t.type == "INT8":
        start, length, _ = t.place
        codes = np.frombuffer(t.model.source.read(start, length), "i1").reshape(t.shape)
        if codes.ndim == 4:
            return codes  # The expert operator reads its own scales.
        return codes * t.quantization.numbers(2, "<f4")[:, None].astype("f8")


def execute(graph, tokens, prompt, length, lose=None, weights=stored, shift=0):
    """Fill the prefix with padded calls, then get the requested logits and two more by decoding."""
    from fast.simulate import run

    state, start = {}, 0
    while start < prompt + 2:
        prefill = start < prompt - 1
        count = min(prompt - 1 - start, length) if prefill else 1
        size = length if prefill else 1
        s = graph.signature(f"prefill_{length}" if prefill else "decode")
        end = start + count
        pos = np.arange(start, start + size)
        given = dict(tokens=np.pad(tokens[start:end], (0, size - count)), input_pos=np.where(pos < end, pos, 0),
                     param_tensor=np.array([start, end, end, 0, 0, 0, 0]), mask=(np.arange(256) <= pos[:, None]) & (pos[:, None] < end))
        if not prefill:
            given["input_pos"] += shift
        ports = {t: name for name, t in s.inputs.items()}
        inputs = [(given | state).get(ports[t], np.zeros(t.shape)).reshape(t.shape) for t in s.graph.inputs]
        results = dict(zip(s.graph.outputs, run(s.graph, inputs, weights), strict=True))
        state = {name: results[t] for name, t in s.outputs.items()}
        if not prefill:
            yield state["logits"].ravel()
        elif end == prompt - 1 and lose:
            state[lose] = np.zeros_like(state[lose])
        start = end


def headers(folder, entry):
    """Expand the repeated layer headers into one sparse safetensors file."""
    c, shapes, dtype = entry["config"], entry["shapes"], entry["dtype"]
    (folder / "config.json").write_text(json.dumps(c))
    tensors = dict(shapes["ends"])
    for i, layer in enumerate(c.get("layer_types", ["attention"] * c["num_hidden_layers"])):
        tensors.update({f"model.layers.{i}.{key}": shape for key, shape in shapes[layer].items()})
    offset, header = 0, {}
    for name, shape in tensors.items():
        end = offset + math.prod(shape) * (4 if dtype == "F32" else 2)
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    with (folder / "model.safetensors").open("wb") as file:
        file.write(len(raw).to_bytes(8, "little") + raw)
        file.truncate(file.tell() + offset)


class Granite(Folder):
    def test_published_stops(self):
        for name, entry in MODELS.items():
            with self.subTest(name=name):
                c = entry["config"]
                token, word, special = entry["end"]
                doc = dict(added_tokens=[dict(content=word, id=token, special=special)], model=dict(type="WordLevel", vocab={word: token}))
                for key, value in [("config", c), ("generation_config", entry["generation"]), ("tokenizer", doc)]:
                    (self.folder / f"{key}.json").write_text(json.dumps(value))
                # PowerMoE has no chat template. Supply a simple one ending at its own token.
                template = TEMPLATE if "layer_types" in c else TEMPLATE.replace("<|end_of_text|>", word)
                sections, _, _ = metadata.describe(self.folder, to_config(c), template)
                meta = metadata.LlmMetadata.FromString(sections[0][2])
                self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens], [[token]])

    def test_published_headers(self):
        for name, entry in MODELS.items():
            with self.subTest(name=name):
                headers(self.folder, entry)
                original = read_hf.read_model(self.folder)
                c, settings = original.config, entry["config"]
                self.assertEqual(Config.from_dict(c.as_dict()), c)
                self.assertEqual(c.mixture.experts if c.mixture else 0, settings["num_local_experts"])
                self.assertIs(original.weights["head"], original.weights["embed"])
                checked, extra, _, _, tied = check_rounding._original(self.folder)
                self.assertEqual(extra, [])
                self.assertTrue(tied)
                if c.mixture:
                    self.assertEqual(checked[0, "expert weights"].mixture, c.mixture)
                if "layer_types" in settings:
                    self.assertEqual(c.conv_layers, tuple(i for i, layer in enumerate(settings["layer_types"]) if layer == "mamba"))
                    self.assertEqual(set(c.unrotated), set(range(c.layers)) - set(c.conv_layers))
                    self.assertEqual(c.activation_note, "fp32")
                    self.assertEqual(c.ffn, settings["shared_intermediate_size"])
                    self.assertIn("mamba", blocks.by_matrix("fit", None, c))
                    np.testing.assert_array_equal(checked[c.conv_layers[0], "rate"].data, -1.)

    def test_settings(self):
        c = MODELS["granite-4.0-h-tiny"]["config"]
        for key, value in dict(attention_bias=True, mlp_bias=True, use_bias=True, mamba_proj_bias=True, mamba_conv_bias=False,
                               mamba_d_conv=3, mamba_d_head=32, mamba_n_groups=2, mamba_d_state=15, mamba_expand=True,
                               normalization_function="layernorm", hidden_act="gelu", routed_scaling_factor=2.,
                               time_step_limit=[.1, 2.], position_embedding_type="absolute", layer_types=["mamba"],
                               num_experts_per_tok=65, num_local_experts=False, norm_topk_prob=False, rms_norm_eps=0.,
                               residual_multiplier=True, embedding_multiplier=None, logits_scaling=0., attention_multiplier=np.inf,
                               some_new_scale=.5, some_new_norm="wrong", rope_scaling={"rope_type": "yarn"}).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                to_config(c | {key: value})
        minimal = {key: c[key] for key in ("model_type", "architectures", "layer_types", "num_hidden_layers")}
        d = to_config(minimal)
        self.assertEqual((d.mamba_heads, d.mamba_width, d.groups, d.state_size), (128, 64, 1, 256))
        self.assertEqual((d.ffn, d.mixture.experts, d.mixture.chosen, d.mixture.width), (1024, 8, 2, 11008))
        self.assertEqual((d.kv_heads, d.heads, d.norm_eps, d.q_scale), (32, 32, 1e-6, 1.))
        self.assertEqual(d, to_config(minimal | dict(num_key_value_heads=None, position_embedding_type=None)))

    def test_library_names(self):
        for plain in (False, True):
            c, weights = checkpoint(self.folder, 8, plain)
            renamed = {}
            for name, value in weights.items():
                prefix, dot, part = name.partition(".block_sparse_moe.")
                renamed[prefix + dot + LIBRARY.get(part, part)] = value
            write_weights(self.folder, c, renamed)
            root = "model.layers.0.block_sparse_moe."
            gate, up = np.split(weights[root + "input_linear.weight"][5], 2)
            down = weights[root + "output_linear.weight"][5] * c["residual_multiplier"]
            router = weights[root + "router.layer.weight"]
            with self.subTest(plain=plain, reader="writer"):
                w = read_hf.read_model(self.folder).weights
                np.testing.assert_array_equal(w["0.expert_router"].rows(0, 8), router)
                for part, wanted in zip(("gate", "up", "down"), (gate, up, down)):
                    np.testing.assert_array_equal(w["0.expert_" + part].expert(5), wanted)
            with self.subTest(plain=plain, reader="rounding"):
                found, extra, *_ = check_rounding._original(self.folder)
                self.assertEqual(extra, [])
                np.testing.assert_array_equal(found[0, "expert_router"].floats(0, 8), router)
                path = self.folder / "model.safetensors"
                with path.open("rb") as file:
                    for part, wanted in zip(("gate", "up", "down"), (gate, up, down)):
                        matrix = found[0, "expert weights"].parts[part][5].read({path: file})
                        np.testing.assert_array_equal(matrix.floats(0, len(wanted)), wanted)
            for part in LIBRARY:
                write_weights(self.folder, c, renamed | {root + part: weights[root + part]})
                for reader in (read_hf.read_model, check_rounding._original):
                    with self.subTest(plain=plain, duplicate=part, reader=reader), self.assertRaisesRegex(Refused, "one such weight|twice"):
                        reader(self.folder)

    def convert(self, bits, *options):
        out = self.folder / f"result{bits}.litertlm"
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        args = parser.parse_args(["model", str(self.folder), str(out), "--bits", str(bits), "--no-gpu",
                                  "--context", "256", "--prompt-lengths", "64,8", "--threads", "1", *options])
        with redirect_stdout(StringIO()) as log:
            result = args.run(args)
        self.assertEqual(result, 0, log.getvalue())
        self.assertIn("answers   ok", log.getvalue())
        self.assertIn("weights   ok", log.getvalue())
        return read_lm.read(out), log.getvalue()

    def test_with_dense(self):
        c, weights = checkpoint(self.folder, 8, packed=True)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                saved, log = self.convert(bits, "--form", "experts.with_dense")
                self.assertIn("experts.with_dense", log)
                if bits == 8:
                    self.check_logits(saved, c, weights)
        # A checker that skips the shared rows would accept the halves in either order.
        name = "model.layers.0.shared_mlp.input_linear.weight"
        gate, up = np.split(weights[name], 2)
        write_weights(self.folder, c, weights | {name: np.vstack([up, gate])})
        for bits in (4, 8):
            with self.subTest(swapped=bits):
                line = check_rounding.compare_with_original(File(self.folder / f"result{bits}.litertlm"), self.folder, 1)
                self.assertFalse(line.passed, line.sentence)
                self.assertIn("expert", line.sentence)

    def build(self, experts, plain=False):
        c, weights = checkpoint(self.folder, experts, plain)
        saved, log = self.convert(8)
        if not plain:
            self.assertIn("mamba.step", log)
        return saved, c, weights, self.check_logits(saved, c, weights)

    def check_logits(self, saved, c, weights):
        ids = np.random.default_rng(59).integers(3, 128, 73)
        expected = logits(c, weights, ids)
        for n in (1, 5, 70):
            for size in (8, 64):
                for prefix in (n, n + 1):
                    actual = list(execute(saved.model, ids, prefix, size))
                    target = expected[prefix-1:prefix+2]
                    np.testing.assert_allclose(actual, target, atol=1e-6, rtol=1e-6)
        return ids

    def test_dense(self):
        saved, *_ = self.build(0)
        box = saved.container
        section = next(s for s in box.sections if s.kind == "LlmMetadataProto")
        meta = metadata.LlmMetadata.FromString(bytes(box.data(section)))
        self.assertTrue(meta.supports_function_calling)
        config = meta.tool_call_config
        self.assertEqual((config.fence_start, config.fence_end), ("<tool_call>", "</tool_call>"))
        messages = [SYSTEM, USER, tool_calls.call(tool_calls.FIRST), tool_calls.RESULT]
        context = dict(add_generation_prompt=True, tools=[tool_calls.TOOL], documents=[dict(title="Paris", text="The sky is clear.")])
        expected = render(TEMPLATE, messages, **context)
        self.assertIn("<documents>\n{", expected)
        self.assertIn("<tool_response>\n", expected)
        self.assertEqual(render(meta.jinja_prompt_template, parts(messages), **context), expected)

    def test_plain(self):
        saved, c, weights, ids = self.build(8, plain=True)
        wrong = list(execute(saved.model, ids, 70, 64, shift=1))
        self.assertGreater(np.max(abs(wrong - logits(c, weights, ids)[69:72])), 1e-4)

    def test_graph_faults(self):
        settings, _ = checkpoint(self.folder, 8)
        c = to_config(settings, 256)
        sizes = {name: (1, math.prod(shape)) if len(shape) == 1 or name.endswith(".filter") else shape
                 for name, shape in read_hf.shapes(c).items() if len(shape) < 3}

        def proof(written):
            graph = decoder.write_graph(written, "max", (8, 4, 1))
            prove_graph(graph, c, ExpertWeights(sizes))

        proof(c)
        for fault in (dict(unrotated=()), dict(shared_layers=())):
            with self.subTest(fault=fault), self.assertRaises(Differs):
                proof(replace(c, **fault))
        with self.assertRaisesRegex(Refused, "scales q or k"):
            proof(replace(c, q_scale=1.))

    def test_experts_and_faults(self):
        file, c, w, ids = self.build(8)
        target = logits(c, w, ids)[69:72]

        def detect(**changes):
            wrong = list(execute(file.model, ids, 70, 64, **changes))
            self.assertGreater(np.max(abs(wrong - target)), 1e-4)

        for state in ("kv_cache_mc_0", "kv_cache_mr_0"):
            with self.subTest(lost=state):
                detect(lose=state)

        detect(weights=lambda t: np.zeros(t.shape) if t.name == "0.conv_bias" else stored(t))
        detect(weights=lambda t: t.values() * 2 if t.name == "norm" else stored(t))

        # Feed the second addition the residual from before Mamba.
        ops = file.model.signature("decode").graph.operators
        start, middle = [op.inputs[0] for op in ops if op.kind == "odml.rms_norm" and op.inputs[1].name in ("0.in_norm", "0.post_norm")]
        add = next(op for op in ops if op.kind == "ADD" and middle in op.inputs)
        with patch.object(add, "inputs", [start if t is middle else t for t in add.inputs]):
            detect()

        # Exchange the two halves of the packed expert input, including their scales.
        moe = next(op for op in ops if op.kind == "custom operator moe")
        x = moe.inputs
        with patch.object(moe, "inputs", x[:3] + x[5:7] + x[3:5] + x[7:]):
            detect()

        def faulty(t):
            value = stored(t)
            # Every row of a bank has the same scale in this checkpoint.
            if value is not None and value.ndim == 4 and ".expert_" in t.name:
                value = value.copy()
                value[:, [0, 1]] = value[:, [1, 0]]
            return value

        for key in ("attention_multiplier", "embedding_multiplier", "logits_scaling", "residual_multiplier"):
            with self.subTest(missing=key):
                self.assertGreater(np.max(abs(logits(c | {key: 1.}, w, ids)[69:72] - target)), 1e-4)
        detect(weights=faulty)

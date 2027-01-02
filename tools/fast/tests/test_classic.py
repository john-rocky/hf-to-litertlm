"""Compare the packed decoder to the equations on the original checkpoint arrays."""
import ast
import json
import math
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import makers
from test_granite import execute
from test_original import Folder, write_original
from fast import check_rounding, check_texts, open_length, read_hf, read_lm
from fast.check_text import TEXT
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.check_products import Products
from fast.decoder import Call, write_graph
from fast.errors import Refused, Unusable
from fast.given import Open, largest_room
from fast.hf_config import to_config
from fast.record import Config

CLASSES = dict(gpt2="GPT2LMHeadModel", phi="PhiForCausalLM", gpt_neox="GPTNeoXForCausalLM", llama="LlamaForCausalLM")


def checkpoint(folder, kind, parallel=True, prefix="", **options):
    c = dict(model_type=kind, architectures=[CLASSES[kind]], vocab_size=128, bos_token_id=1, eos_token_id=2)
    if kind == "gpt2":
        c.update(n_embd=64, n_head=2, n_layer=2, n_positions=256, n_inner=96, layer_norm_epsilon=.0003,
                 activation_function="gelu_new", scale_attn_by_inverse_layer_idx=True, reorder_and_upcast_attn=True)
        root, table, norm = prefix + "h.", prefix + "wte", prefix + "ln_f"
        shapes = {prefix + "wpe.weight": (256, 64)}
        if options.get("tie_word_embeddings") is False:
            shapes["lm_head.weight"] = (128, 64)
        layer = {"ln_1": (64,), "ln_2": (64,), "attn.c_attn": (64, 192), "attn.c_proj": (64, 64),
                 "mlp.c_fc": (64, 96), "mlp.c_proj": (96, 64)}
    else:
        c.update(hidden_size=64, num_attention_heads=2, num_hidden_layers=2, max_position_embeddings=256,
                 intermediate_size=96, layer_norm_eps=.0003, tie_word_embeddings=False)
        shapes = {"lm_head.weight": (128, 64)}
        root, table, norm = "model.layers.", "model.embed_tokens", "model.final_layernorm"
        layer = {"input_layernorm": (64,)}
        if kind == "gpt_neox":
            c.update(use_parallel_residual=parallel, rotary_pct=.25 if parallel else 1., rotary_emb_base=2000., hidden_act="gelu")
            root, table, norm = "gpt_neox.layers.", "gpt_neox.embed_in", "gpt_neox.final_layer_norm"
            shapes = {"embed_out.weight": (128, 64)}
            layer.update({"post_attention_layernorm": (64,), "attention.query_key_value": (192, 64),
                          "attention.dense": (64, 64), "mlp.dense_h_to_4h": (96, 64), "mlp.dense_4h_to_h": (64, 96)})
        else:
            layer.update({f"self_attn.{x}_proj": (64, 64) for x in "qkv"})
            if kind == "phi":
                c.update(partial_rotary_factor=.5, rope_theta=3000., hidden_act="gelu_new", qk_layernorm=False)
                shapes["lm_head.bias"] = (128,)
                layer.update({"self_attn.dense": (64, 64), "mlp.fc1": (96, 64), "mlp.fc2": (64, 96)})
            else:
                del c["layer_norm_eps"]
                c.update(attention_bias=True, mlp_bias=True, rms_norm_eps=.0003, rope_theta=10000.)
                norm = "model.norm"
                layer.update({"post_attention_layernorm": (64,), "self_attn.o_proj": (64, 64),
                              "mlp.gate_proj": (96, 64), "mlp.up_proj": (96, 64), "mlp.down_proj": (64, 96)})
    c.update(options)
    shapes[table + ".weight"] = (128, 64)
    for name, shape in {norm: (64,), **{f"{root}{i}.{k}": v for i in range(2) for k, v in layer.items()}}.items():
        shapes[name + ".weight"] = shape
        if kind != "llama" or len(shape) == 2 and c["mlp_bias" if ".mlp." in name else "attention_bias"]:
            shapes[name + ".bias"] = shape[-1:] if kind == "gpt2" else shape[:1]
    return save(folder, c, shapes)


def save(folder, c, shapes):
    kind = c["model_type"]
    rng = np.random.default_rng(16)
    w = {}
    for name, shape in shapes.items():
        if len(shape) == 1:
            value = rng.normal(float(name.endswith(".weight")), .08, shape)
        else:
            value = rng.integers(-88, 89, shape)
            rows = value.T if kind == "gpt2" and ".h." in "." + name else value
            rows[np.arange(len(rows)), rng.integers(rows.shape[1], size=len(rows))] = 127
            value = value / 1024
        w[name] = value.astype("<f4")
    write_original(folder, "llama", w)
    (folder / "config.json").write_text(json.dumps(c))
    if kind != "llama":
        (folder / "chat_template.jinja").unlink()
    path = folder / "tokenizer.json"
    tokens = json.loads(path.read_text())
    words = list(dict.fromkeys(TEXT.split() + [f"word{i}" for i in range(125)]))[:125]
    vocab = [t["content"] for t in tokens["added_tokens"]] + words
    tokens["model"]["vocab"] = {w: i for i, w in enumerate(vocab)}
    tokens["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    path.write_text(json.dumps(tokens))
    return c, w


def logits(c, weights, tokens):
    """Run a whole causal prefix in float64 without the writer's names, splits or cache."""
    kind = c["model_type"]
    gpt, phi, llama = kind == "gpt2", kind == "phi", kind == "llama"
    w = {k.removeprefix("transformer."): v.astype("f8") for k, v in weights.items()}
    heads = c["n_head" if gpt else "num_attention_heads"]
    eps = c["layer_norm_epsilon" if gpt else "rms_norm_eps" if llama else "layer_norm_eps"]

    def norm(x, name):
        if not llama:
            x = x - x.mean(-1, keepdims=True)
        return x * w[name + ".weight"] / np.sqrt((x*x).mean(-1, keepdims=True) + eps) + w.get(name + ".bias", 0)

    def fc(x, name):
        m = w[name + ".weight"]
        return x @ (m if gpt else m.T) + w.get(name + ".bias", 0)

    if gpt:
        h = w["wte.weight"][tokens] + w["wpe.weight"][:len(tokens)]
        root, last = "h.", "ln_f"
    elif kind == "gpt_neox":
        h = w["gpt_neox.embed_in.weight"][tokens]
        root, last = "gpt_neox.layers.", "gpt_neox.final_layer_norm"
    else:
        h = w["model.embed_tokens.weight"][tokens]
        root, last = "model.layers.", "model.norm" if llama else "model.final_layernorm"
    n, width = h.shape
    d = width // heads
    if not gpt:
        r = int(d * c.get("partial_rotary_factor", c.get("rotary_pct", 1.)))
        base = c.get("rope_theta", c.get("rotary_emb_base"))
        angle = np.arange(n)[:, None, None] / base ** (np.arange(0, r, 2) / r)

        def rotate(x):
            a, b = np.split(x[:, :, :r], 2, axis=-1)
            return np.concatenate([a*np.cos(angle) - b*np.sin(angle), b*np.cos(angle) + a*np.sin(angle), x[:, :, r:]], -1)

    for i in range(c["n_layer" if gpt else "num_hidden_layers"]):
        p = f"{root}{i}."
        x = norm(h, p + ("ln_1" if gpt else "input_layernorm"))
        if gpt:
            q, k, v = np.split(fc(x, p + "attn.c_attn"), 3, -1)
            out, up, down = "attn.c_proj", "c_fc", "c_proj"
        elif kind == "gpt_neox":
            q, k, v = fc(x, p + "attention.query_key_value").reshape(n, heads, 3, d).transpose(2, 0, 1, 3)
            out, up, down = "attention.dense", "dense_h_to_4h", "dense_4h_to_h"
        else:
            q, k, v = (fc(x, p + f"self_attn.{part}_proj") for part in "qkv")
            out, up, down = ("self_attn.dense", "fc1", "fc2") if phi else ("self_attn.o_proj", "up_proj", "down_proj")
        q, k, v = [a.reshape(n, heads, d) for a in (q, k, v)]
        if not gpt:
            q, k = rotate(q), rotate(k)
        scores = np.einsum("thd,shd->hts", q, k)
        if c.get("scale_attn_weights", True):
            scores /= math.sqrt(d)
        if c.get("scale_attn_by_inverse_layer_idx"):
            scores /= i + 1
        scores[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        y = np.einsum("hts,shd->thd", prob / prob.sum(-1, keepdims=True), v)
        attention = fc(y.reshape(n, width), p + out)
        if not phi:
            x = norm(h if c.get("use_parallel_residual") else h + attention, p + ("ln_2" if gpt else "post_attention_layernorm"))
        a = fc(x, p + "mlp." + up)
        if llama:
            gate = fc(x, p + "mlp.gate_proj")
            a *= gate / (1 + np.exp(-gate))
        elif c.get("activation_function" if gpt else "hidden_act") == "gelu":
            a *= .5 * (1 + np.vectorize(math.erf)(a / math.sqrt(2)))
        else:
            a *= .5 * (1 + np.tanh(math.sqrt(2 / math.pi) * (a + .044715 * a**3)))
        h = h + attention + fc(a, p + "mlp." + down)
    y = norm(h, last)
    if gpt:
        return y @ w["wte.weight" if c.get("tie_word_embeddings", True) else "lm_head.weight"].T
    return fc(y, "embed_out" if kind == "gpt_neox" else "lm_head")


def sparse(folder, source):
    """Use every published shape and dtype, including scalar and byte mask buffers."""
    (folder / "config.json").write_bytes((source / "config.json").read_bytes())
    header, offset = {}, 0
    for key, (count, first, last) in json.loads((source / "tensors.json").read_text()).items():
        name, desc = key.split(" ", 1)
        dtype, shape = ast.literal_eval(desc)
        names = [name.replace("*", str(i)) for i in range(count)]
        assert first in names and last in names
        for tensor in names:
            end = offset + math.prod(shape) * {"F16": 2, "F32": 4, "U8": 1}[dtype]
            header[tensor] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
            offset = end
    raw = json.dumps(header).encode()
    with (folder / "model.safetensors").open("wb") as file:
        file.write(len(raw).to_bytes(8, "little") + raw)
        file.truncate(file.tell() + offset)


class Classic(Folder):
    def test_minicpm_training_settings(self):
        write_original(self.folder, "qwen3_5_text")
        outer = dict(model_type="minicpmv4_6", architectures=["MiniCPMV4_6ForConditionalGeneration"],
                     text_config=json.loads((self.folder / "config.json").read_text()))
        expected = to_config(outer)
        for field in (dict(finetuning_task="chat"), dict(gradient_checkpointing=False)):
            with self.subTest(field=field):
                self.assertEqual(to_config(outer | field), expected)
        with self.assertRaisesRegex(Refused, "unknown"):
            to_config(outer | dict(unknown=False))

    def test_legacy_zero_bias(self):
        raw, _ = checkpoint(self.folder, "llama", attention_bias=0, mlp_bias=0)
        for config in (to_config(raw), read_hf.read_model(self.folder).config):
            for flag in (config.qkv_bias, config.o_bias, config.mlp_bias):
                self.assertIs(flag, False)
        self.assertFalse(check_rounding._original(self.folder)[1])

    def test_generation_from_config(self):
        from fast import metadata
        from fast.template_render import PLAIN

        raw, _ = checkpoint(self.folder, "gpt2", do_sample=True, temperature=.5, top_p=.75, top_k=7, suppress_tokens=[3, 5])

        def read():
            sections, _, _ = metadata.describe(self.folder, to_config(raw), PLAIN)
            return metadata.LlmMetadata.FromString(sections[0][2])

        meta = read()
        self.assertEqual(list(meta.suppress_tokens.ids), [3, 5])
        sampler = meta.sampler_params
        self.assertEqual((sampler.temperature, sampler.p, sampler.k), (.5, .75, 7))
        (self.folder / "generation_config.json").write_text("{}")
        self.assertFalse(read().suppress_tokens.ids)

    def test_published(self):
        files = [makers.folders()[name] / "tensors.json" for name in ("distilgpt2", "gpt2", "japanese-gpt-neox-small", "phi-2", "pythia-160m")]
        for path in files:
            with self.subTest(folder=path.parent.name):
                sparse(self.folder, path.parent)
                old = read_hf.read_model(self.folder)
                c = old.config
                self.assertEqual(Config.from_dict(c.as_dict()), c)
                self.assertTrue(c.layer_norm_bias and c.ungated)
                found, extra, _, _, tied = check_rounding._original(self.folder)
                self.assertFalse(extra)
                self.assertEqual(tied, old.kind == "gpt2")
                self.assertEqual(len(found), len(old.weights) + len(old.vectors))
                self.assertEqual(found[0, "q"].data.shape, old.weights["0.q"].shape)
                if old.kind == "gpt2":
                    self.assertLessEqual(c.cache, 1024)
                    self.assertIs(old.weights["embed"], old.weights["head"])
                    with self.assertRaisesRegex(Unusable, "position table"):
                        read_hf.read_model(self.folder, 1028)

    def test_settings(self):
        wrong = dict(gpt2=dict(add_cross_attention=True, scale_attn_weights=1, reorder_and_upcast_attn="yes",
                               n_inner=-1, activation_function="relu", layer_norm_epsilon=0, tie_word_embeddings=0),
                     phi=dict(qk_layernorm=True, partial_rotary_factor=2, rope_scaling={"type": "linear"}, rope_theta=0),
                     gpt_neox=dict(use_parallel_residual=1, rotary_pct=0, hidden_act="silu", rotary_emb_base=-1))
        for kind, options in wrong.items():
            settings = dict(model_type=kind, architectures=[CLASSES[kind]])
            for key, value in (options | dict(unknown_setting="text", mlp_bias=False)).items():
                with self.subTest(kind=kind, key=key), self.assertRaises(Refused):
                    to_config(settings | {key: value})
        for attention, mlp in ((True, False), (False, True)):
            checkpoint(self.folder, "llama", attention_bias=attention, mlp_bias=mlp)
            original = read_hf.read_model(self.folder)
            self.assertEqual("0.o_bias" in original.vectors, attention)
            self.assertEqual("0.gate_bias" in original.vectors, mlp)
        write_original(self.folder, "qwen3_5_text", router_aux_loss_coef=.001)
        original = read_hf.read_model(self.folder)
        inner = json.loads((self.folder / "config.json").read_text())
        wrapped = dict(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"],
                       text_config=inner, router_aux_loss_coef=.002)
        self.assertEqual(to_config(wrapped), original.config)

    def test_open_positions(self):
        raw = json.loads((makers.of_kind("gpt2") / "config.json").read_text())
        c = to_config(raw, 1024)
        self.assertLessEqual(largest_room(to_config(raw, Open()).cache), c.learned_positions)
        with self.assertRaisesRegex(Unusable, "position table.*--context open:768"):
            to_config(raw, Open(1024))
        with self.assertRaisesRegex(Refused, "learned position"):
            read_lm.with_tables(None, replace(c, cache=1031), None)
        self.assertLessEqual(largest_room(to_config(raw, Open(768)).cache), c.learned_positions)

    def test_open_retry(self):
        raw, _ = checkpoint(self.folder, "gpt2")
        c = to_config(raw, Open(256))
        self.assertEqual(largest_room(c.cache), 256)
        with self.assertRaisesRegex(Refused, "position table"):
            open_length.written(replace(c, ffn=257), lambda cfg: write_graph(cfg, lengths=(8, 1)))

    def test_gpt_settings(self):
        raw, _ = checkpoint(self.folder, "gpt2")
        c = to_config(raw)
        for name in ("gelu", "gelu_fast", "gelu_pytorch_tanh", "gelu_new"):
            with self.subTest(name):
                actual = to_config(raw | dict(activation_function=name))
                self.assertEqual(actual.activation, "gelu" if name == "gelu" else "gelu_tanh")
        summary = dict(summary_type="first", summary_use_proj=False, summary_activation="tanh",
                       summary_first_dropout=.2, summary_last_dropout=.3, summary_proj_to_labels=False)
        self.assertEqual(to_config(raw | summary), c)

    def test_bias_flags(self):
        for kind in CLASSES:
            raw, _ = checkpoint(self.folder, kind)
            for key in ("attention_bias", "mlp_bias"):
                for value in ("true", 1):
                    with self.subTest(kind=kind, key=key, value=value):
                        (self.folder / "config.json").write_text(json.dumps(raw | {key: value}))
                        for read in (read_hf.read_model, check_rounding._original):
                            with self.assertRaisesRegex(Refused, f"{key}.*true or false|true or false.*{key}"):
                                read(self.folder)

    def test_back_bias(self):
        from fast.container import Source
        from fast.flow import Flow
        from fast.graph import Graph
        from fast.old_graph import Model
        from fast.roles import Roles

        raw, _ = checkpoint(self.folder, "llama")
        c = replace(to_config(raw), back=True)
        linear = Call.linear

        def biased(call, x, name, rows, bias=False, pad=False):
            return linear(call, x, name, rows, bias or name == "back", pad)

        def weight(g, name, shape):
            return g.constant(np.arange(math.prod(shape)), shape, shared=False, name=name)

        with patch.object(Call, "linear", biased), patch.object(Graph, "weight", weight):
            graph = write_graph(c, lengths=(8, 1))
        with self.assertRaisesRegex(Refused, "back correction cannot have a bias"):
            Roles(Flow(Model(Source(graph)).signature("decode")), ())

    def build(self, kind, context=256, **settings):
        from test_original import run_model

        c, w = checkpoint(self.folder, kind, **settings)
        out = self.folder / "result.litertlm"
        code, log = run_model(self.folder, out, "--bits", 8, "--context", context, "--prompt-lengths", "64,8", "--threads", 1)
        self.assertEqual(code, 0, log)
        if kind != "llama":
            self.assertIn("--template plain", log)
        packed = read_lm.read(out)
        packed.prove()
        self.assertEqual(packed.config.parallel_mlp, c.get("use_parallel_residual", False))
        slots = packed.config.cache
        room = largest_room(slots)
        graph = packed.model if room == slots else packed._short_model({slots: room})
        ids = np.random.default_rng(59).integers(3, 128, room if room != slots else 73)
        target = logits(c, w, ids)
        for length in (64, 8):
            for n in (1, 2, 5, 6, 70, len(ids) - 2):
                actual = list(execute(graph, ids, n, length))
                np.testing.assert_allclose(actual, target[n-1:n+2], atol=1e-6, rtol=1e-6)
        return out, packed, ids, target, c, w

    def test_serial(self):
        self.build("gpt_neox", parallel=False)

    def damage(self, built, name):
        out, packed, ids, target, _, _ = built
        t = next(t for t in packed.decode.graph.tensors if t.name == name)
        at, size, _ = t.place
        data = bytearray(out.read_bytes())
        rows = np.frombuffer(data, np.uint8, count=size, offset=at).reshape(t.shape[0], -1)
        if name == "position":
            rows[:] = np.roll(rows, 1, axis=0)
        elif name == "0.qkv":
            rows[:] = rows.reshape(3, 2, 32, -1).swapaxes(0, 1).reshape(rows.shape)
        else:
            rows.fill(0)
        path = self.folder / "damaged.litertlm"
        path.write_bytes(data)
        self.assertFalse(check_rounding.compare_with_original(File(path), self.folder, 1).passed)
        wrong = list(execute(read_lm.read(path).model, ids, 70, 8))
        self.assertGreater(np.max(abs(wrong - target[69:72])), 1e-4)

    def wrong_setting(self, built, setting, field):
        out, _, ids, target, c, w = built
        original = read_hf.read_model(self.folder, 256)
        other = replace(original, config=replace(original.config, **{field: False}))
        line, _ = AgainstTheOriginal(File(out), other, 1).run()
        self.assertFalse(line.passed)
        wrong = logits(c | {setting: False}, w, ids)
        self.assertGreater(np.max(abs(wrong[69:72] - target[69:72])), 1e-4)

    def test_llama(self):
        built = self.build("llama")
        for bias in ("0.o_bias", "0.gu_bias", "0.down_bias"):
            with self.subTest(bias=bias):
                self.damage(built, bias)

    def test_gpt(self):
        built = self.build("gpt2", prefix="transformer.")
        self.damage(built, "position")
        self.wrong_setting(built, "scale_attn_by_inverse_layer_idx", "inverse_layer_scale")

    def test_untied_gpt(self):
        out, packed, *_ = self.build("gpt2", context="open:256", activation_function="gelu", tie_word_embeddings=False)
        self.assertEqual(largest_room(packed.config.cache), packed.config.learned_positions)
        self.assertEqual(packed.config.activation, "gelu")
        self.assertTrue(check_rounding.compare_with_original(File(out), self.folder, 1).passed)

    def test_missing_gpt_head(self):
        raw, _ = checkpoint(self.folder, "gpt2")
        (self.folder / "config.json").write_text(json.dumps(raw | dict(tie_word_embeddings=False)))
        for read in (read_hf.read_model, check_rounding._original):
            with self.assertRaisesRegex(Refused, "lm_head.weight"):
                read(self.folder)

    def test_fixed_texts(self):
        out, *_ = self.build("gpt2")
        original = read_hf.read_model(self.folder, 256)
        cut = [[3] * check_texts.LONGEST]
        with patch("fast.check_original.in_own_process", return_value=(cut, None)):
            line = check_texts.compare_texts(out, original, Products(File(out), original), 1)
        self.assertTrue(line.passed, line.sentence)
        self.assertEqual(len(cut[0]), original.config.learned_positions)

    def test_parallel(self):
        built = self.build("gpt_neox")
        self.damage(built, "0.qkv")
        self.wrong_setting(built, "use_parallel_residual", "parallel_mlp")

    def test_phi(self):
        built = self.build("phi")
        for bias in ("head_bias", "0.in_norm_bias"):
            with self.subTest(bias=bias):
                self.damage(built, bias)

    def test_graph_forms(self):
        from fast.prove import Weights
        from fast.prove_new import prove_graph

        for kind in ("gpt2", "gpt_neox", "phi", "llama"):
            raw, _ = checkpoint(self.folder, kind)
            if kind == "gpt2":
                raw["n_layer"] = 6  # Include divisors other than powers of two.
            c = to_config(raw, 256)
            shapes = {k: (1, *s) if len(s) == 1 else s for k, s in read_hf.shapes(c).items()}
            for form in ("max", "plain", "products"):
                with self.subTest(kind=kind, form=form):
                    graph = write_graph(c, dict(form=form, prompt=dict(end="logits")), (8, 4, 1))
                    prove_graph(graph, c, Weights(shapes))
            if kind in ("gpt2", "gpt_neox"):
                faulty = replace(c, inverse_layer_scale=False) if kind == "gpt2" else replace(c, parallel_mlp=False)
                graph = write_graph(faulty, "max", (8, 4, 1))
                with self.assertRaises(Refused):
                    prove_graph(graph, c, Weights(shapes))

    def test_flags(self):
        raw, _ = checkpoint(self.folder, "gpt2", scale_attn_weights=False)
        self.assertEqual(to_config(raw).q_scale, 1.)
        self.assertEqual(to_config(raw).activation_note, "fp32")
        self.assertIsNone(to_config(raw | dict(reorder_and_upcast_attn=False)).activation_note)
        c, _ = checkpoint(self.folder, "llama", mlp_bias=False)
        path = self.folder / "config.json"
        for change in (dict(mlp_bias=True), dict(attention_bias=False)):
            path.write_text(json.dumps(c | change))
            self.assertRaises(Refused, read_hf.read_model, self.folder)
            self.assertRaises(Refused, check_rounding._original, self.folder)

    def test_short_position_table(self):
        from fast.text_inputs import in_pieces

        tokens = list(range(1 + 24 * 511))
        pieces = in_pieces([tokens], positions=256)
        self.assertEqual(len(pieces), 48)
        self.assertTrue(all(p[0] == tokens[0] and len(p) == 256 for p in pieces))
        self.assertEqual([x for p in pieces for x in p[1:]], tokens[1:1 + 48 * 255])

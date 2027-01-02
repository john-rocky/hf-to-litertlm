"""Small Nemotron-H models in the original checkpoint layout."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import write_original

from fast import decoder, mamba, mamba_step, text_inputs
from fast.check_text import TEXT
from fast.graph import Graph, OP
from fast.errors import Refused
from fast.hf_config import to_config
from fast.prove import Weights
from fast.prove_new import prove_graph
from fast.read_hf import read_model, shapes
from fast.record import Config


def settings(pattern="M-*-", groups=2, tied=False):
    return dict(model_type="nemotron_h", architectures=["NemotronHForCausalLM"], hybrid_override_pattern=pattern,
                hidden_size=64, intermediate_size=96, vocab_size=128, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=4096, head_dim=16, n_groups=groups, mamba_num_heads=max(4, groups),
                mamba_head_dim=16, ssm_state_size=32, tie_word_embeddings=tied, layer_norm_epsilon=1e-5, eos_token_id=2)


def checkpoint(folder, pattern="M-*-", groups=2, tied=False, **changes):
    config = settings(pattern, groups, tied) | changes
    heads = config["mamba_num_heads"]
    width = heads * config["mamba_head_dim"]
    channels = width + 2 * groups * config["ssm_state_size"]
    sizes = {"backbone.embeddings.weight": (128, 64), "backbone.norm_f.weight": (64,)}
    if not tied:
        sizes["lm_head.weight"] = (128, 64)
    kinds = {
        "M": {"in_proj.weight": (width + channels + heads, 64), "conv1d.weight": (channels, 1, 4), "conv1d.bias": (channels,),
              "A_log": (heads,), "dt_bias": (heads,), "D": (heads,), "norm.weight": (width,), "out_proj.weight": (64, width)},
        "*": {key + "_proj.weight": (n, 64) for key, n in zip("qkvo", (64, 32, 32, 64))},
        "-": {"up_proj.weight": (96, 64), "down_proj.weight": (64, 96)},
    }
    for i, block in enumerate(pattern):
        prefix = f"backbone.layers.{i}."
        sizes[prefix + "norm.weight"] = (64,)
        sizes.update({prefix + "mixer." + name: size for name, size in kinds[block].items()})
    rng = np.random.default_rng(42)
    weights = {k: rng.normal(1 if "norm" in k or k.endswith(".D") else -3 if k.endswith("dt_bias") else 0, .06, s).astype("f4")
               for k, s in sizes.items()}
    write_original(folder, "llama", weights)
    (folder / "config.json").write_text(json.dumps(config))
    return weights


def proof(c, form="max", lengths=(8, 4, 1)):
    sizes = {k: (1, math.prod(s)) if len(s) == 1 or k.endswith(".filter") else s for k, s in shapes(c).items()}
    return prove_graph(decoder.write_graph(c, form, lengths), c, Weights(sizes))


class Models(unittest.TestCase):
    def test_cache_as_wide_as_a_head(self):
        from test_original import run_model
        from fast import model
        from fast.check_file import File
        from fast.cache_layout import slots_first
        from fast.check_model import AgainstTheOriginal
        from fast.check_run import Program

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            weights = checkpoint(folder, "M*", head_dim=128)
            config = (folder / "config.json").read_bytes()
            rng = np.random.default_rng(18)
            for role, shape in zip("qkvo", ((512, 64), (256, 64), (256, 64), (64, 512))):
                weights[f"backbone.layers.1.mixer.{role}_proj.weight"] = rng.normal(0, .03, shape).astype("f4")
            write_original(folder, "llama", weights)
            (folder / "config.json").write_bytes(config)
            new = folder / "model.litertlm"
            with mock.patch.object(model, "LENGTHS", (64, 16)), mock.patch.object(model, "check_template", return_value=("checked", True, None)):
                run_model(folder, new, "--bits", 4, "--context", 128, "--threads", 1)
            file, original = File(new), read_model(folder, 128)
            logits, control = AgainstTheOriginal(file, original, 1).run()
            self.assertTrue(logits.passed, logits)
            self.assertTrue(control.passed, control)
            run = Program.run

            def transposed(program, *args):
                results = run(program, *args)
                key = program.outputs["kv_cache_k_1"]
                if key in results:
                    results[key] = results[key].swapaxes(2, 3)
                return results

            with mock.patch.object(Program, "run", transposed):
                self.assertFalse(AgainstTheOriginal(file, original, 1).run()[0].passed)
            for part, axis in (("k", 2), ("v", 3)):
                shape = [1, 128, 16, 16]
                shape[axis] = 128
                cache, name = np.empty(shape), f"kv_cache_{part}_1"
                self.assertEqual(slots_first(cache, 128, name, file).strides[0], cache.strides[axis])
                with self.assertRaisesRegex(Refused, "can not tell"):
                    slots_first(cache, 128, name)
            with self.assertRaisesRegex(Refused, "can not tell"):
                slots_first(cache, 128, "kv_cache_other_1", file)

    def test_schedules(self):
        for i, pattern in enumerate(("M-*-", "MM*-M", "-M", "*M-", "M", "M*")):
            c = to_config(settings(pattern, (1, 2, 8)[i % 3]), 256)
            self.assertEqual(Config.from_dict(c.as_dict()), c)
            self.assertLess(proof(c, ("max", "rows", "plain", "products", "published", "max")[i]), 1e-10)
        for form in ("plain", "published", "max", "products", "rows"):
            with self.subTest(form=form):
                self.assertLess(proof(to_config(settings("*M-*") | dict(num_attention_heads=10), 256), form, (7, 2, 1)), 1e-10)
        self.assertLess(proof(replace(c, heads=2), {"form": "rows", "prompt": {"end": "logits"}}, (64, 13, 2)), 1e-10)

    def test_sizes(self):
        c = to_config(settings("M-*", 8) | dict(mamba_head_dim=64, ssm_state_size=128, head_dim=128), 256)
        self.assertLess(proof(c, "rows"), 1e-10)
        for wrong in (*(dict(mamba_head_dim=n) for n in (8, 48, 96, 112, 256)), dict(ssm_state_size=48), dict(ssm_state_size=2048)):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(Refused, "mamba_head_dim of 16, 32, 64, 80 or 128"):
                to_config(settings("M-*", 8) | wrong, 256)
        self.assertLess(proof(to_config(settings("M-*") | dict(mamba_head_dim=16, ssm_state_size=128), 256)), 1e-10)

    def test_long_prompt_and_large_steps(self):
        c = to_config(settings("-M") | dict(max_position_embeddings=8192), 8192)
        stand_in = mamba.stand_in

        def large(weights, name):
            stand_in(weights, name)
            if name.endswith(".dt_bias"):
                weights.made[name] = np.array([-100., 2., 40., 100.])

        with mock.patch.object(mamba, "stand_in", large):
            self.assertLess(proof(c, "max", (4096, 128, 16)), 1e-10)

    def test_null_attention_width(self):
        base = settings("M*")
        self.assertEqual(to_config(base | dict(attention_head_dim=None, head_dim=32), 256).head_dim, 16)
        del base["head_dim"]
        self.assertEqual(to_config(base | dict(attention_head_dim=None), 256).head_dim, 16)
        self.assertEqual(to_config(base, 256).head_dim, 128)

    def test_epsilon_in_float32(self):
        for eps in (1e-45, 2**-149, 3.4028235e38):
            with self.subTest(eps=eps):
                self.assertEqual(to_config(settings("M") | dict(layer_norm_epsilon=eps), 256).norm_eps, float(np.float32(eps)))
        for eps in (1e-50, 2**-150, 1e40, 10**400, True, float("nan")):
            with self.subTest(eps=eps), self.assertRaisesRegex(Refused, r"^[^.]*layer_norm_epsilon[^.]*[.]$"):
                to_config(settings("M") | dict(mamba_head_dim=80, layer_norm_epsilon=eps), 256)

    def test_settings(self):
        base = settings()
        c = to_config(base, 256)
        del base["hybrid_override_pattern"]
        base["layers_block_type"] = ["mamba", "mlp", "attention", "mlp"]
        self.assertEqual(to_config(base, 256), c)
        del base["layers_block_type"]
        base["layer_types"] = ["linear_attention", "mlp", "full_attention", "mlp"]
        self.assertEqual(to_config(base, 256), c)
        for change in (dict(num_hidden_layers=2), dict(hybrid_override_pattern="*M--"), dict(use_bias=True),
                       dict(layer_types=["x"]), dict(mamba_n_groups=1), dict(n_groups=3), dict(mamba_d_conv=3),
                       dict(mlp_hidden_act="silu"), dict(mamba_dt_limit=[0, 1]), dict(qk_norm=True), dict(hidden_size=True)):
            with self.subTest(change=change), self.assertRaises(Refused):
                to_config(base | change, 256)
        with self.assertRaisesRegex(Refused, "state to carry"):
            to_config(settings("-"), 256)
        with self.assertRaisesRegex(Refused, "^Give one consistent number of experts in config[.]json[.]$"):
            to_config(base | dict(layer_types=["moe", "mlp"]), 256)

    def test_repeated_settings(self):
        base = settings("M*", 8)
        del base["n_groups"], base["ssm_state_size"], base["layer_norm_epsilon"]
        default = to_config(base, 256)
        self.assertEqual(shapes(default), shapes(to_config(base | dict(n_groups=4, ssm_state_size=256), 256)))
        with self.assertRaisesRegex(Refused, "mamba_num_groups"):
            to_config(base | dict(mamba_num_groups=4, mamba_state_dim=256), 256)
        for key, name, value, other in (("norm_eps", "layer_norm_epsilon", 1e-5, 1e-6),
                                         ("rms_norm_eps", "layer_norm_epsilon", 1e-5, 1e-6),
                                         ("mamba_state_dim", "ssm_state_size", 128, 256),
                                         ("mamba_num_groups", "n_groups", 8, 4)):
            with self.subTest(key=key):
                self.assertEqual(to_config(base | {key: value}, 256), default)
                self.assertRaisesRegex(Refused, key, to_config, base | {key: other}, 256)
                explicit = base | {name: other}
                self.assertEqual(to_config(explicit | {key: other}, 256), to_config(explicit, 256))
                self.assertRaisesRegex(Refused, key, to_config, explicit | {key: value}, 256)
        self.assertEqual(to_config(base | dict(mamba_n_groups=4, mamba_num_groups=4), 256).groups, 4)

    def test_prediction_schedule(self):
        base = settings()
        prediction = base | dict(num_nextn_predict_layers=1)
        for fields in (dict(mtp_layers_block_type=["attention", "moe"]), dict(mtp_layers_block_type=["full_attention", "moe"]),
                       dict(mtp_hybrid_override_pattern="*E")):
            self.assertEqual(to_config(prediction | fields, 256), to_config(base, 256))
        for fields in (dict(mtp_layers_block_type=["moe", "attention"]), dict(mtp_hybrid_override_pattern="M*"),
                       dict(num_nextn_predict_layers=2, mtp_layers_block_type=["attention", "moe"])):
            self.assertRaises(Refused, to_config, prediction | fields, 256)

    def test_model_prefix(self):
        self.check_names("model.embeddings.weight")

    def test_old_embedding(self):
        for name in ("backbone.embedding.weight", "model.embedding.weight"):
            with self.subTest(name=name):
                self.check_names(name)

    def check_names(self, name):
        from fast.check_rounding import _original
        from fast.read_hf import read_head

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            weights = checkpoint(folder, tied=True)
            config = (folder / "config.json").read_bytes()
            renamed = {name.replace("backbone.", "model."): data for name, data in weights.items()}
            renamed[name] = renamed.pop("model.embeddings.weight")
            source = mock.Mock(folder=folder, read=["model.safetensors"])

            def write(data):
                write_original(folder, "llama", data)
                (folder / "config.json").write_bytes(config)

            old = read_model(folder)
            blocks = old.config.blocks
            rows = {k: v.rows(0, v.shape[0]).copy() for k, v in old.weights.items()}
            checked = {k: v.data.copy() for k, v in _original(folder, blocks)[0].items()}
            write(renamed)
            current = read_model(folder)
            for key, weight in current.weights.items():
                np.testing.assert_array_equal(weight.rows(0, weight.shape[0]), rows[key])
            found, extra, *_ = _original(folder, blocks)
            self.assertFalse(extra)
            self.assertEqual(checked.keys(), found.keys())
            for key, tensor in found.items():
                np.testing.assert_array_equal(tensor.data, checked[key])
            table = read_head(source, rows["embed"].shape)
            np.testing.assert_array_equal(table.rows(0, len(rows["embed"])), rows["embed"])
            write(renamed | {"backbone.embeddings.weight": rows["embed"]})
            self.assertRaises(Refused, read_model, folder)
            self.assertRaises(Refused, _original, folder, blocks)
            self.assertRaises(Refused, read_head, source, rows["embed"].shape)

    def test_indexed_output_table(self):
        from fast.find_model import Source
        from fast.read_hf import INDEX, read_head

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            file = "part.safetensors"
            table = np.arange(128 * 64, dtype="<f4").reshape(128, 64)
            for name, other in (("model.embeddings.weight", "backbone.embeddings.weight"),
                                ("backbone.embeddings.weight", "model.embeddings.weight")):
                with self.subTest(name=name):
                    (folder / INDEX).write_text(json.dumps(dict(weight_map={name: file, "unused": "other.safetensors"})))
                    source = Source(folder, "local")
                    source.missing()
                    write_original(folder, "llama", {name: table}, file, **settings(tied=True))
                    found = read_head(source, table.shape)
                    np.testing.assert_array_equal(found.rows(0, len(table)), table)
                    self.assertEqual(source.read, [file])
                    write_original(folder, "llama", {name: table, other: table}, file, **settings(tied=True))
                    self.assertRaisesRegex(Refused, "index", read_head, source, table.shape)

    def test_rows(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            weights = checkpoint(folder, tied=True)
            model = read_model(folder, 256)
            self.assertIs(model.weights["head"], model.weights["embed"])
            prefix = "backbone.layers.0.mixer."
            parts = [model.weights["0." + k] for k in ("z", "channels", "dt")]
            actual = np.vstack([w.rows(0, w.shape[0]) for w in parts])
            np.testing.assert_array_equal(actual, weights[prefix + "in_proj.weight"])
            for role, expected in (("filter", weights[prefix + "conv1d.weight"].T), ("skip", weights[prefix + "D"]),
                                   ("rate", (-np.exp(weights[prefix + "A_log"].astype("f8"))).astype("<f4"))):
                actual = np.frombuffer(model.vectors["0." + role].codes(0, 1), "<f4")
                np.testing.assert_array_equal(actual, expected.ravel())

    def test_rate_steps(self):
        from types import SimpleNamespace
        from fast import check_nemotron

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            weights = checkpoint(folder)
            logs = weights["backbone.layers.0.mixer.A_log"]
            expected = np.array([-math.exp(float(x)) for x in logs], "<f4")
            source = check_nemotron.original(folder, settings(), "M-*-")[0]
            np.testing.assert_array_equal(source[0, "rate"].data.ravel(), expected)
            sub = SimpleNamespace(operators=[SimpleNamespace(inputs=[0])], tensors=[SimpleNamespace(name=b"0.rate")])
            graph = SimpleNamespace(subgraph=lambda _: sub, constant=lambda _: stored)
            for step in (-4, -3, -1, 0, 1, 3, 4, None):
                stored = expected.copy()
                if step is None:
                    stored[0] *= 1.000001
                else:
                    stored.view("<i4")[0] += step
                faults = list(check_nemotron.compare_gains(graph, "decode", {"0.rate": source[0, "rate"]}))
                self.assertEqual(bool(faults), step is None or abs(step) > 3, step)

    def test_input_sums(self):
        with tempfile.TemporaryDirectory() as path, ThreadPoolExecutor(1) as pool:
            folder = Path(path)
            checkpoint(folder)
            model = read_model(folder, 256)
            pieces = [[1, 7, 3, 5], [1, 4, 9, 8]]
            sums = {(i, group): total.whole() for i, group, total in text_inputs.Reading(model, pieces, pool, lambda message: None)}
            self.assertEqual(set(sums), {(0, "channels"), (0, "o"), (1, "gate up"), (1, "down"), (2, "qkv"), (2, "o"),
                                         (3, "gate up"), (3, "down"), (None, "head")})
            for key, width in (((1, "down"), 96), ((0, "o"), 64), ((2, "o"), 64)):
                self.assertEqual(sums[key].shape, (width, width))
            # z, channels and dt all read the same normalized vectors. Count each vector once.
            expected = text_inputs.Sum(64)
            gain = np.frombuffer(model.vectors["0.in_norm"].codes(0, 1), "<f4")
            for ids in pieces:
                x = model.weights["embed"].rows(0, 128)[ids]
                expected.add(x / np.sqrt(np.mean(x ** 2, axis=1, keepdims=True) + np.float32(1e-5)) * gain)
            np.testing.assert_allclose(sums[0, "channels"], expected.whole(), atol=1e-4, rtol=1e-5)

    def test_faults(self):
        c = to_config(settings("MM*-"), 256)
        weight, each = Graph.weight, Graph.each
        result, norm = decoder.Call.result, decoder.Call.norm_in_front
        rms, split = mamba_step.rms_norm, mamba_step.split
        project = decoder.qkv_norm_rope

        def swapped(g, name, shape):
            if name.startswith(("0.", "1.")):
                name = str(1 - int(name[0])) + name[1:]
            return weight(g, name, shape)

        def shared(call, x, name):
            if name == "0.in_norm":
                call.first = norm(call, x, name)
                return call.first
            return call.first if name == "1.in_norm" else norm(call, x, name)

        def full(g, x, gain, config):
            original = g.shapes[x]
            flat = g.reshape(x, [1, original[1], 64])
            return g.reshape(rms(g, flat, g.constant(np.ones(64), [64]), config), original)

        def groups(g, x, widths):
            u, b, q = split(g, x, widths)
            order = g.integers(np.roll(np.arange(64), 32).tolist())
            return u, g.gather(b, order, 2), g.gather(q, order, 2)

        def sign(g, name, shape):
            w = weight(g, name, shape)
            return g.multiply(w, g.number(-1)) if name.endswith(".rate") else w

        def no_skip(g, name, shape):
            return g.constant(np.zeros(4), shape) if name.endswith(".skip") else weight(g, name, shape)

        def no_square(g, code, x, options=None):
            return x if code == OP.SQUARE else each(g, code, x, options)

        def rotated(g, row, pos, config, scale, turn, gains):
            return project(g, row, pos, config, scale, True, gains)

        def states(call, name, x):
            if name.startswith("kv_cache_mr_"):
                name = name[:-1] + str(1 - int(name[-1]))
            result(call, name, x)

        activate, layer = mamba_step.activated, mamba_step.layer

        def delayed(g, z, kind):
            if g.shapes[z][-1] != 64:
                return activate(g, z, kind)
            g.gate = activate(g, z, kind)
            return g.number(1)

        def after(call, i, x, last):
            y = layer(call, i, x, last)
            return None if last else call.g.multiply(y, call.g.gate)

        for owner, method, fault in ((Graph, "weight", swapped), (decoder.Call, "norm_in_front", shared),
                                     (mamba_step, "rms_norm", full), (mamba_step, "split", groups), (Graph, "weight", sign),
                                     (Graph, "weight", no_skip), (Graph, "each", no_square), (decoder, "qkv_norm_rope", rotated),
                                     (decoder.Call, "result", states)):
            with self.subTest(fault=fault.__name__), mock.patch.object(owner, method, fault), self.assertRaises(Refused):
                proof(c)
        with mock.patch.multiple(mamba_step, activated=delayed, layer=after), self.assertRaises(Refused):
            proof(c)


    def test_fp16_without_mamba(self):
        from test_file import fast

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            checkpoint(folder, pattern="*-")
            old, new = folder / "old.litertlm", folder / "new.litertlm"
            code, text = fast("model", folder, old, "--bits", 8, "--context", 256, "--no-test", "--threads", 1)
            self.assertEqual(code, 0, text)
            for command in (("look", old), ("file", old, new, "--no-test")):
                code, text = fast(*command, "--form", "activations.fp16")
                self.assertEqual(code, 3, text)
                self.assertIn("Nemotron-H", text)
                self.assertEqual(list(folder.glob("new*")), [])

    def test_commands(self):
        def run(*args):
            result = subprocess.run([sys.executable, HERE.parent / "fast.py", *args], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            return result.stdout

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            cpu = "--threads", "1", "--no-gpu"
            for bits, pattern, groups, width in ((8, "M-*-", 8, 64), (4, "MM*-M", 2, 16)):
                checkpoint(folder, pattern, groups, bits == 4, mamba_head_dim=width)
                data = folder / "tokenizer.json"
                tokenizer = json.loads(data.read_text())
                tokenizer["pre_tokenizer"] = {"type": "WhitespaceSplit"}
                words = list(dict.fromkeys(TEXT.split() + [f"word{i}" for i in range(125)]))[:125]
                vocab = ["<unk>", "<|start|>", "<|end|>", *words]
                tokenizer["model"]["vocab"] = {w: i for i, w in enumerate(vocab)}
                data.write_text(json.dumps(tokenizer))
                file = folder / f"{bits}.litertlm"
                options = []
                if bits == 4:
                    text = folder / "text.json"
                    text.write_text(json.dumps([[" ".join(words[i] for i in np.random.default_rng(s).integers(0, 125, 510)), "word1"]
                                                for s in range(25)]))
                    options = ["--spread", "--scales", "row", "--rounding", "text", "--text", text]
                log = run("model", folder, file, "--bits", str(bits), "--context", "256", *cpu, *options)
                self.assertIn("answers   ok", log)
                self.assertIn(pattern, run("look", file))
                if bits == 8:
                    run("test", folder, file, *cpu)
                    run("file", file, folder / "changed.litertlm", "--form", "decode:attention.two_products", "--form", "activations.fp32", *cpu)


if __name__ == "__main__":
    unittest.main()

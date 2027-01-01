"""LFM checkpoints, router arithmetic and the state carried across prompt calls."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, convolutions, decoder, model, moe_layer, prompt_lengths, read_hf, read_lm, simulate
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.container import Source
from fast.errors import Differs, Refused
from fast.graph import INT32, Model, OP, tfl
from fast.hf_config import to_config
from fast.old_graph import Model as Reader
from fast.prove_new import ExpertWeights, prove_graph
from fast.quantize import to_bfloat16
from fast.reading import read_plainly
from fast.record import Config
from tests import router_files
from tests.router_files import checkpoint
from tests.test_expert_weights import cli
from tests.test_original import BASE, OWN, Folder, run_model, tensors

KIND = "lfm2_moe"
SETTINGS = {k: v for k, v in (BASE | OWN[KIND]).items() if v is not None}
SETTINGS.update(model_type=KIND, architectures=["Lfm2MoeForCausalLM"], vocab_size=259, rope_theta=5_000_000.)
del SETTINGS["tie_word_embeddings"]


def fixture(folder):
    w = tensors(KIND)
    del w["lm_head.weight"]
    w["model.embed_tokens.weight"] = np.random.default_rng(42).normal(0, .1, (259, 64)).astype("f4")
    for name in w:
        if name.endswith("expert_bias"):
            w[name] -= 1
    checkpoint(folder, SETTINGS, w)
    return w


def independent(weights, ids):
    """Use only the original names and the equations of the four fixture layers."""
    w = {k: v.astype("f8") for k, v in weights.items()}
    table = w["model.embed_tokens.weight"]
    h = table[ids]
    n = len(ids)
    phase = np.outer(np.arange(n), 5_000_000. ** (-np.arange(8) / 8))

    def norm(x, name):
        return w[name + ".weight"] * x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)

    def rotate(x):
        a, b = np.split(x, 2, axis=-1)
        return x * np.tile(np.cos(phase), 2) + np.concatenate((-b, a), -1) * np.tile(np.sin(phase), 2)

    def mlp(x, p):
        gate = x @ w[p + "w1.weight"].T
        up = x @ w[p + "w3.weight"].T
        return (gate / (1 + np.exp(-gate)) * up) @ w[p + "w2.weight"].T

    for layer in range(4):
        p = f"model.layers.{layer}."
        x = norm(h, p + "operator_norm")
        if layer == 2:
            a = p + "self_attn."
            q, k, v = [(x @ w[a + j + "_proj.weight"].T).reshape(n, -1, 16).transpose(1, 0, 2) for j in "qkv"]
            q = rotate(norm(q, a + "q_layernorm"))
            k = rotate(norm(k, a + "k_layernorm"))
            scores = q @ np.repeat(k, 2, 0).swapaxes(1, 2) / 4
            scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf
            prob = np.exp(scores - scores.max(-1, keepdims=True))
            y = (prob / prob.sum(-1, keepdims=True)) @ np.repeat(v, 2, 0)
            h += y.transpose(1, 0, 2).reshape(n, -1) @ w[a + "out_proj.weight"].T
        else:
            a = p + "conv."
            b, gate, value = np.split(x @ w[a + "in_proj.weight"].T, 3, 1)
            padded = np.pad(b * value, ((2, 0), (0, 0)))
            y = sum(padded[j:j+n] * w[a + "conv.weight"][:, 0, j] for j in range(3))
            h += (gate * y) @ w[a + "out_proj.weight"].T
        x = norm(h, p + "ffn_norm")
        p += "feed_forward."
        if layer < 2:
            h += mlp(x, p)
        else:
            scores = 1 / (1 + np.exp(-(x @ w[p + "gate.weight"].T)))
            ids = np.argsort(-(scores + w[p + "expert_bias"]))[:, :4]
            chosen = np.take_along_axis(scores, ids, axis=1)
            shares = chosen / (chosen.sum(1, keepdims=True) + 1e-6) * 1.25
            for expert in range(8):
                tokens, positions = np.where(ids == expert)
                h[tokens] += shares[tokens, positions, None] * mlp(x[tokens], p + f"experts.{expert}.")
    return norm(h, "model.embedding_norm") @ table.T


class Lfm(Folder):
    def test_half(self):
        for tokens in (1, 1024):
            for flush in (True, False):
                self.assertLess(half_error(tokens, flush), .002)

    def test_float(self):
        w = fixture(self.folder)
        ids = np.random.default_rng(7).integers(3, 259, 40).tolist()
        reference = independent(w, ids)
        for original in read_hf.read_model(self.folder, 256), check_checkpoint.original(self.folder, 256):
            c = original.config
            self.assertEqual((c.ffn, c.expert_layers, c.conv_layers), (96, (2, 3), (0, 1, 3)))
            self.assertIs(original.weights["embed"], original.weights["head"])
            self.assertEqual(c, Config.from_dict(c.as_dict()))
            np.testing.assert_allclose(next_scores(original, ids, 1), reference, atol=2e-5, rtol=0)

        with patch.object(router_files, "TOKENS", np.asarray(ids)):
            results = router_files.float_graph(original)([16, 20, 1, 0, 0, 0])
            self.assertIn(39, results)
            for i, scores in results.items():
                np.testing.assert_allclose(scores, reference[i], rtol=0, atol=2e-5)

    def test_lengths(self):
        c = replace(to_config(SETTINGS, 4096), prefill_input="tokens")
        self.assertEqual(prompt_lengths.of_a_new_file(c), [1024, 128, 64, 16])
        with self.assertRaisesRegex(prompt_lengths.BadLengths, "1024"):
            prompt_lengths.check([2048], c)

    def test_unsupported(self):
        fixture(self.folder)
        for key, value in dict(use_expert_bias=False, norm_topk_prob=False, hidden_act="gelu", scoring_func="softmax",
                               layer_types=["conv", "conv", "unknown", "conv"], num_dense_layers=-1).items():
            with self.subTest(key=key):
                before = set(self.folder.iterdir())
                (self.folder / "config.json").write_text(json.dumps(SETTINGS | {key: value}))
                with self.assertRaisesRegex(Refused, key) as caught:
                    run_model(self.folder, self.folder / "refused.litertlm", "--bits", 4, "--threads", 1)
                self.assertEqual(str(caught.exception).count("."), 2 if "config.json" in str(caught.exception) else 1)
                self.assertEqual(set(self.folder.iterdir()), before)
                with self.assertRaisesRegex(Refused, key):
                    check_checkpoint.original(self.folder, 256)

    def test_commands_and_damage(self):
        weights = fixture(self.folder)
        path = self.folder / "model.litertlm"
        cpu = "--threads", 1, "--no-gpu"
        result = cli("model", self.folder, path, "--bits", 4, "--context", 256, *cpu)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for name in ("weights", "kernels", "logits", "control", "limits", "prompts", "agreement", "sums", "answers"):
            self.assertIn(name, result.stdout)
        self.assertIn("8 experts", cli("look", path).stdout)
        other = self.folder / "other.litertlm"
        result = cli("file", path, other, "--form", "attention.two_products", "--no-test", *cpu)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(compare_with_original(File(other), self.folder, 1).passed)
        pieces = [dict(id="trial", kind="en", given="This is the first sentence.", rest="Which tokens come next?")]
        alone = read_plainly(path, pieces, threads=1)
        guided = read_plainly(path, pieces, str(self.folder), threads=1, numbers=True)
        np.testing.assert_allclose(alone["pieces"][0]["scores"], guided["pieces"][0]["scores"], atol=1e-5)
        old = read_lm.read(path)
        for name in old.model.signature_names:
            ops = [op.kind for op in old.model.signature(name).graph.operators]
            self.assertIn("odml.short_conv_step", ops)
            self.assertNotIn("GATHER_ND", ops)
            self.assertNotIn("SELECT_V2", ops)

        def damaged(changes):
            checkpoint(self.folder, SETTINGS, weights | changes)
            line = compare_with_original(File(path), self.folder, 1)
            self.assertFalse(line.passed, line)
            return str(line.details)

        p = "model.layers.2.feed_forward.experts.7."
        gate, up = p + "w1.weight", p + "w3.weight"
        self.assertIn("expert 7", damaged({gate: weights[up], up: weights[gate]}))
        self.assertIn("expert 7", damaged({gate: weights[gate][::-1]}))
        checkpoint(self.folder, SETTINGS | dict(intermediate_size=256), weights)
        with self.assertRaisesRegex(Refused, "shape"):
            read_hf.read_model(self.folder)

    def test_large_routers(self):
        weights = fixture(self.folder)
        for n in (32, 64):
            rng = np.random.default_rng(n)
            settings = SETTINGS | dict(num_experts=n, routed_scaling_factor=1.)
            for layer in (2, 3):
                prefix = f"model.layers.{layer}.feed_forward."
                weights[prefix + "expert_bias"] = rng.normal(0, .1, n).astype("f4")
                weights[prefix + "gate.weight"] = rng.normal(0, .1, (n, 64)).astype("f4")
                for e in range(8, n):
                    for role in ("w1", "w2", "w3"):
                        name = f"{prefix}experts.{e}.{role}.weight"
                        weights[name] = weights[f"{prefix}experts.{e % 8}.{role}.weight"]
            checkpoint(self.folder, settings, weights)
            path = self.folder / f"{n}.litertlm"
            rc, log = run_model(self.folder, path, "--context", 256, "--bits", 4, "--threads", 1)
            self.assertEqual(rc, 0, log)
            line = compare_with_original(File(path), self.folder, 1)
            self.assertTrue(line.passed, line)

    def test_graph_faults(self):
        fixture(self.folder)
        original = read_hf.read_model(self.folder, 256)
        c = original.config

        def proof():
            sizes = {key: w.shape for key, w in (original.weights | original.vectors).items()}
            graph = decoder.write_graph(c, "max", (16, 4))
            prove_graph(graph, c, ExpertWeights(sizes, {"head": "embed"}))

        proof()
        choose, step = moe_layer.choose, convolutions.step

        def wrong(call, layer, x):
            if not call.decode or layer != 2:
                return choose(call, layer, x)
            g, m = call.g, c.mixture
            scores = g.linear(x, g.weight("2.expert_router", [m.experts, c.hidden]))
            prob = g.each(OP.LOGISTIC, scores)
            corrected = g.add(prob, g.weight("2.expert_bias", [1, 1, m.experts]))
            count = g.constant([m.chosen], [], INT32)
            shape = [1, 1, m.chosen]
            values = g.op(OP.TOPK_V2, [corrected, count], shape, options=tfl.TopKV2OptionsT())
            ids = g.tensor(shape, INT32)
            g.sub.operators[-1].outputs.append(ids)
            if fault == "bias in shares":
                logs = g.each(OP.LOG, values)
                extra = g.constant([np.log(m.epsilon)], [1, 1, 1])
                shares = g.slice(g.softmax(g.concat([logs, extra], 2)), [0, 0, 0], shape)
            else:
                shares = moe_layer.picked(g, prob, ids)
            return ids, g.multiply(shares, g.number(m.total))

        def delayed(g, *args):
            y, state = step(g, *args)
            _, t, h = g.shapes[y]
            if t > 1:
                zero = g.constant(np.zeros(h), [1, 1, h])
                y = g.slice(g.concat([zero, y], 1), [0, 0, 0], [1, t, h])
            return y, state

        for fault in ("bias in shares", "no division"):
            with self.subTest(fault=fault), patch.object(moe_layer, "choose", wrong), self.assertRaises(Differs):
                proof()
        with patch.object(convolutions, "step", delayed), self.assertRaises(Differs):
            proof()

    def test_text_rounding(self):
        fixture(self.folder)
        pieces = np.random.default_rng(16).integers(3, 259, (8, 64))
        pieces[:, 0] = 1
        for bits in (4, 8):
            path = self.folder / f"text{bits}.litertlm"
            with self.subTest(bits=bits), patch.object(model, "text_pieces", return_value=pieces.tolist()):
                rc, log = run_model(self.folder, path, "--context", 128, "--bits", bits, "--threads", 1, "--rounding", "text")
                self.assertEqual(rc, 0, log)
                line = compare_with_original(File(path), self.folder, 1)
                self.assertTrue(line.passed, line)
                if bits == 8:
                    # Plain expert scales are all representable in bfloat16.
                    scales = read_lm.read(path).matrices["2.expert_down_scales"].tensor.values().astype("f4")
                    self.assertTrue(np.any(scales != to_bfloat16(scales)))


def half_error(tokens, flush):
    """Round every router output and constant, starting with the projected scores."""
    c = to_config(SETTINGS | dict(num_experts=32, routed_scaling_factor=1.), 256)
    m = Model()
    g = m.graph("trial")
    x = g.tensor([1, tokens, c.hidden])
    form = SimpleNamespace(choice="top", router="apart")
    ids, shares = moe_layer.choose(SimpleNamespace(g=g, c=c, form=form, t=tokens), 0, x)
    m.signature(g, {"x": x}, {"ids": ids, "shares": shares})
    graph = Reader(Source(m.serialize())).signature("trial").graph

    def half(value):
        if value.dtype.kind != "f":
            return value
        y = simulate.half(value)
        if flush:
            y[abs(y) < 2**-14] = 0
        return y

    scores = np.random.default_rng(9).uniform(-22, 10, (1, tokens, 32))
    scores[:, :min(tokens, 5)] = np.array([-14., -16., -20., -80., 0.])[:tokens, None]
    scores[:, 5:tokens//2] -= 14
    scores = half(scores)
    values = {graph.operators[0].outputs[0]: scores}
    for op in graph.operators[1:]:
        def read(t):
            if t in values:
                return values[t]
            if t.name.endswith("expert_bias"):
                return np.linspace(-.25, .25, 32).reshape(t.shape).astype("f2").astype("f8")
            return half(t.values().astype(simulate.number_type(t)))
        result = simulate.COMPUTE[op.kind](op, *map(read, op.inputs))
        outputs = result if isinstance(result, (tuple, list)) else (result,)
        values.update((t, half(y)) for t, y in zip(op.outputs, outputs, strict=True))
    ids, shares = (values[t] for t in graph.outputs)
    p = 1 / (1 + np.exp(-np.take_along_axis(scores, ids, axis=-1)))
    return np.max(abs(shares - p / (p.sum(-1, keepdims=True) + 1e-6)))

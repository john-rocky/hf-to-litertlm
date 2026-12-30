"""Check ungated experts against their definition and against the released CPU runtime."""
import hashlib
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import litert_lm as lm
import numpy as np

from fast import forms, metadata, mixtures, moe_layer, pack, read_lm
from fast.check_file import File
from fast.container import Source
from fast.decoder import write_graph
from fast.errors import Differs, Refused
from fast.expert_weights import Bank, Tables
from fast.experts import branches
from fast.fields import Graph
from fast.graph import OP
from fast.grouped_experts import choice, grouped
from fast.moe import unpack
from fast.old_graph import Model
from fast.plain_experts import plain
from fast.prove import LIMIT
from fast.prove_new import prove_graph
from fast.read_hf import shapes
from fast.record import Config, Mixture
from fast.reference import ACTIVATIONS, decoder
from fast.simulate import run
from tests.test_expert_checks import Array, byte_tokenizer
from tests.test_moe_layer import ATTENTION, LENGTHS, MIX, MIXED, SIZES, stand_weights
from tests.test_original import Folder, write_original

NEW = replace(MIX, shares="sigmoid", gate=False, bias=True, total=2.5, block=32)


def config(m=NEW):
    return mixtures.UngatedConfig(**(SIZES | dict(layers=2, cache=128, vocab=259)), activation="relu2", expert_layers=(0, 1), mixture=m)


def bank(name, values, path):
    weights = []
    for e, value in enumerate(values):
        w = Array(value, path)
        w.name, w.offset = name, e * value.nbytes
        weights.append(w)
    return Bank(weights)


def library(weights, prefix, x, m):
    """The original router and experts, with one group and no latent projection."""
    p = prefix + "expert_"
    result = []
    for token in x:
        scores = 1 / (1 + np.exp(-(weights[p + "router"] @ token)))
        corrected = scores + (weights[p + "bias"] if m.bias else 0)
        indices = np.argsort(-corrected, kind="stable")[:m.chosen]
        shares = scores[indices]
        if m.total:
            shares = shares / (shares.sum() + 1e-20) * m.total
        y = np.zeros_like(token)
        for e, share in zip(indices, shares):
            up = weights[p + "up"][e] @ token
            y += share * (weights[p + "down"][e] @ np.square(np.maximum(0, up)))
        result.append(y)
    return np.array(result)


class Dense:
    def __init__(self, value):
        self.value = value

    def times(self, x):
        return x @ self.value.T


def logits(c, weights, tokens, experts):
    def weight(name):
        if name.endswith(".moe"):
            return lambda x: experts(name.removesuffix("moe"), x)
        return Dense(weights[name]) if weights[name].ndim == 2 else weights[name]

    slots = np.arange(len(tokens))
    allowed = slots[:, None] >= slots
    empty = lambda *args: np.zeros((c.kv_heads, len(tokens), c.head_dim))
    return list(decoder(c, weight, weights["embed"][tokens], slots, slots, allowed, empty, empty))[-1]


class Runtime(Folder):
    def test_cpu_scores(self):
        c = config()
        path = self.folder / "test.litertlm"
        write_original(self.folder, "llama", vocab_size=c.vocab)
        byte_tokenizer(self.folder / "tokenizer.json")
        sections, _, _ = metadata.describe(self.folder, c)
        rng = np.random.default_rng(42)
        matrices, original = {}, {}
        with ThreadPoolExecutor(2) as pool:
            tables = Tables(c.mixture, pool, 2)
            for name, shape in shapes(c).items():
                mean = 1. if name.endswith("norm") else 0.
                values = original[name] = rng.normal(mean, .04, shape).astype("f4")
                if len(shape) == 3:
                    matrices.update(tables.tables(name, bank(name, values, path)))
                else:
                    matrices[name] = Array(values.reshape(-1, shape[-1]), path)
            graph = write_graph(c, {"prompt": {"input": "tokens"}}, LENGTHS)
            pack.write_file(path, graph, matrices, sections, runtime=forms.EXPERT_RUNTIME)

        file = File(path).decoder
        stored = original.copy()
        for t in file.subgraph("decode").tensors:
            name = t.name.decode().removeprefix("weight:")
            if ".expert_" in name:
                dtype = "i1" if name.endswith("_codes") else "<f2" if name.endswith("_scales") else "<f4"
                stored[name] = file.stored(t).view(dtype).reshape(*t.shape[:-1], -1)
        with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=c.cache, cache_dir=str(self.folder), enable_ynnpack=False) as engine:
            front, rest = "a sample", " text"
            tokens = [engine.bos_token_id] if engine.bos_token_id is not None else []
            tokens += engine.tokenize(front)
            target = engine.tokenize(rest)
            with engine.create_session(apply_prompt_template=False) as session:
                session.run_prefill([front])
                actual = session.run_text_scoring([rest]).token_scores[0]
        ids = tokens + target
        def from_file(p, x):
            def matrix(part, e):
                codes = stored[p + "expert_" + ("up" if part == "gate" else part) + "_codes"]
                scales = stored[p + "expert_" + part + "_scales"]
                return unpack(codes, scales, e, np.empty((1, c.mixture.width if part == "down" else c.hidden)))

            router = x @ stored[p + "expert_router"].T
            by_expert = grouped(x, router, c.mixture, ACTIVATIONS[c.activation], matrix, pool, stored[p + "expert_bias"], stored=True)
            result = plain(c, stored.__getitem__, p, x)
            np.testing.assert_allclose(by_expert, result, atol=1e-12, rtol=1e-12)
            return result

        with ThreadPoolExecutor(2) as pool:
            scores = logits(c, stored, ids, from_file)
        rows = scores[len(tokens) - 1:-1]
        expected = rows[np.arange(len(target)), target] - np.log(np.exp(rows).sum(-1))
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)
        author = logits(c, original, ids, lambda p, x: plain(c, original.__getitem__, p, x, stored=False))
        reference = logits(c, original, ids, lambda p, x: library(original, p, x, c.mixture))
        np.testing.assert_allclose(author, reference, atol=1e-12, rtol=1e-12)
        old = read_lm.read(path)
        self.assertEqual(old.config.expert_layers, c.expert_layers)
        self.assertLess(old.prove(), LIMIT)
        copied = write_graph(old.config, lengths=LENGTHS, experts=old.experts)
        old.experts.compare(Model(Source(copied)), Graph(Source(copied), 0, len(copied)), named=True)


def faulty(fault):
    write = moe_layer.write

    def change(call, layer, x):
        g, m = call.g, call.c.mixture
        if layer or not (call.t > 1 if fault == "one hot" else call.decode):
            return write(call, layer, x)
        start = len(g.sub.operators)
        result = write(call, layer, x)
        op = g.sub.operators.pop()
        ops = {g.model.schema.operatorCodes[o.opcodeIndex].builtinCode: o for o in g.sub.operators[start:]}
        if fault == "bias in shares":
            ops[OP.MAXIMUM].inputs[0] = ops[OP.TOPK_V2].outputs[0]
        if fault == "unnormalized":
            ops[OP.MUL].inputs[0] = ops[OP.MAXIMUM].inputs[0]
        if fault == "total":
            op.inputs[1] = ops[OP.SOFTMAX].outputs[0]
        if fault == "factor":
            op.inputs[9] = g.constant(np.ones(m.experts), [1, 1, 1, m.experts])
        if fault == "scales":
            op.inputs[4], op.inputs[6] = op.inputs[6], op.inputs[4]
            g.sub.tensors[op.inputs[3]].quantization.details.scales = op.inputs[4]
        if fault == "choice":
            ops[OP.TOPK_V2].inputs[0] = ops[OP.LOGISTIC].outputs[0]
        if fault == "order":
            op.inputs[1] = g.gather(op.inputs[1], g.integers(range(m.chosen - 1, -1, -1)), axis=2)
        if fault == "one hot":
            first = next(o for o in g.sub.operators[start:] if g.model.schema.operatorCodes[o.opcodeIndex].builtinCode == OP.SUB)
            first.inputs[1] = g.constant(np.arange(m.experts) + 1, [1, 1, m.experts])
        # Leave no dead readers that the structural check would reject before comparing numbers.
        needed = set(op.inputs)
        for o in reversed(g.sub.operators[start:]):
            if needed.intersection(o.outputs):
                needed.update(o.inputs)
            else:
                g.sub.operators.remove(o)
        g.sub.operators.append(op)
        return result

    return change


class Proof(unittest.TestCase):
    def test_graphs(self):
        for bias, total, block, bits in product((False, True), (0., 2.5), (0, 32), (4, 8)):
            c = config(replace(NEW, bias=bias, total=total, block=block, bits=bits))
            with self.subTest(m=c.mixture):
                graph = write_graph(c, lengths=LENGTHS)
                self.assertLess(prove_graph(graph, c, stand_weights(c)), LIMIT)
                model = Model(Source(graph))
                for name in model.signature_names:
                    for part in branches(model.signature(name)):
                        op = part.moe
                        self.assertEqual(op.attributes["activation"], "gelu_tanh")
                        self.assertIs(op.inputs[3], op.inputs[5])
                        self.assertEqual(op.inputs[3].name, op.inputs[6].name.replace("_scales", "_codes"))
                        self.assertEqual(op.inputs[3].quantization.table(5).number(0), op.inputs[4].index)
                        np.testing.assert_array_equal(op.inputs[-1].values(), 1/16)
                        self.assertTrue(all(len(t.shape) <= 4 for o in part.operators for t in o.outputs))

    def test_graph_faults(self):
        c = config()
        for fault in ("bias in shares", "unnormalized", "total", "factor", "scales", "choice", "order", "one hot"):
            with self.subTest(fault=fault):
                with patch.object(moe_layer, "write", faulty(fault)):
                    graph = write_graph(c, lengths=LENGTHS)
                with self.assertRaises(Differs):
                    prove_graph(graph, c, stand_weights(c))

    def test_original_and_missing_square(self):
        rng = np.random.default_rng(108)
        x = rng.normal(size=(8, SIZES["hidden"]))
        for bias, total in product((False, True), (0., 5.)):
            c = config(replace(NEW, bias=bias, total=total))
            w = {k: rng.normal(0, .08, s) for k, s in shapes(c).items() if k.startswith("0.expert_")}
            expected = library(w, "0.", x, c.mixture)
            with self.subTest(m=c.mixture), ThreadPoolExecutor(2) as pool:
                def check():
                    answers = plain(c, w.__getitem__, "0.", x, stored=False)
                    np.testing.assert_allclose(answers, expected, rtol=1e-12, atol=1e-12)

                check()
                matrix = lambda part, e: w["0.expert_" + part][e]
                answers = grouped(x, x @ w["0.expert_router"].T, c.mixture, ACTIVATIONS[c.activation], matrix, pool, w.get("0.expert_bias"))
                np.testing.assert_allclose(answers, expected, rtol=1e-12, atol=1e-12)
                with patch.dict(ACTIVATIONS, relu2=lambda x: np.maximum(x, 0.)), self.assertRaises(AssertionError):
                    check()

    def test_old_graph(self):
        # These graphs must stay the same to the last byte.
        for c, digest in (
            (ATTENTION, "61ceda1aa65a9c68817fe6b4b4d7f9164bef737e391d160aba09f43c55566c86"),
            (MIXED, "1ac8756bdc54e1c20a385eae6829af1e010dbded865e072201f99883d72417cf"),
            (replace(ATTENTION, mixture=replace(MIX, shares="sigmoid")), "208cddaa45af85aea0a55010f92dfc638fde7caf52d3592f8292a675c7edd4f8"),
        ):
            self.assertEqual(hashlib.sha256(write_graph(c, lengths=LENGTHS)).hexdigest(), digest)


def route(model, name, scores, bias, half=False):
    part = branches(model.signature(name))[0]
    part.inputs = part.operators[0].outputs
    part.operators = part.operators[1:-1]
    part.outputs = part.moe.inputs[1:3]
    correction = lambda t: bias[None, None] if t.name.endswith(".expert_bias") else None
    with np.errstate(over="ignore", divide="raise", invalid="raise"):
        shares, ids = run(part, [scores[None]], correction, half_width=half)
    return ids[0], shares[0]


class Routing(unittest.TestCase):
    def test_single_and_prompt(self):
        scores = np.random.default_rng(43).normal(size=(8, 8))
        scores[0] = [-np.log(999), 1, 1, 1, 0, 0, 0, -1000]
        scores[1] = -1000
        bias = np.array([30., 0, 0, 0, 0, 0, 0, 0])
        for total in (0., 2.5):
            c = config(replace(NEW, total=total))
            model = Model(Source(write_graph(c, lengths=LENGTHS)))
            for half in (False, True):
                with self.subTest(total=total, half=half):
                    ids, shares = route(model, "prefill_8", scores, bias, half)
                    single = [route(model, "decode", row[None], bias, half) for row in scores]
                    np.testing.assert_array_equal(ids, np.vstack([i for i, s in single]))
                    np.testing.assert_array_equal(shares, np.vstack([s for i, s in single]))
                    np.testing.assert_array_equal(ids[0], [0, 1, 2])
                    self.assertTrue(np.isfinite(shares).all())
                    order, expected = choice(scores, c.mixture, bias, stored=True)
                    np.testing.assert_array_equal(ids, order)
                    np.testing.assert_allclose(shares, expected, rtol=.005 if half else 1e-12)
                    if total:
                        np.testing.assert_allclose(shares.sum(-1), total, rtol=.001)
                    else:
                        self.assertAlmostEqual(shares[0, 0], .001, places=6)
                        np.testing.assert_array_equal(shares[1], 0.)


class Rounding(Folder):
    def test_scales_and_codes(self):
        for bits, block in product((4, 8), (0, 32, 64, 128)):
            m = replace(NEW, bits=bits, block=block)
            width = 128
            values = np.random.default_rng(42).normal(0, .1, (m.experts, m.width, width)).astype("f4")
            values[0, 0] = np.linspace(-.001, .001, width)
            values[0, 1] = 0
            name = "0.expert_up"
            with self.subTest(m=m), ThreadPoolExecutor(2) as pool:
                tables = Tables(m, pool, 2).tables(name, bank(name, values, self.folder))
                self.assertEqual(set(tables), {name + "_codes", name + "_scales", "0.expert_gate_scales"})

                def numbers(key, dtype):
                    table = tables["0.expert_" + key]
                    data = np.frombuffer(table.codes(0, table.shape[0]), dtype)
                    return data.reshape(m.width, m.experts, -1).swapaxes(0, 1)

                scales = numbers("up_scales", "<f2").astype("f4") * 8
                gate = numbers("gate_scales", "<f2").astype("f4")
                np.testing.assert_array_equal(gate, scales * 128)
                self.assertTrue(np.all((scales >= 2**-11) & (scales <= 65504/128)))
                np.testing.assert_array_equal(scales[0, :2], 2**-11)
                codes = numbers("up_codes", "i1")
                if bits == 4:
                    codes = np.stack([(codes << 4) >> 4, codes >> 4], axis=-1).reshape(values.shape)
                steps = np.repeat(scales, block or width, axis=-1)
                low, high = (-8, 7) if bits == 4 else (-127, 127)
                np.testing.assert_array_equal(codes, np.clip(np.rint(values / steps), low, high))
                error = np.abs(values - codes * steps)
                self.assertLessEqual(error[0, :2].max(), 2**-12)

    def test_too_large(self):
        values = np.full((8, 256, 128), 1e6, "f4")
        with ThreadPoolExecutor(2) as pool:
            for bits in (4, 8):
                tables = Tables(replace(NEW, bits=bits), pool, 2)
                with self.assertRaises(Refused):
                    tables.tables("0.expert_up", bank("up", values, self.folder))["0.expert_up_codes"].codes(0, 1)


class Records(unittest.TestCase):
    def test_dictionary(self):
        old = ATTENTION.as_dict()
        self.assertEqual(old["mixture"], dict(experts=8, chosen=3, width=256, shares="chosen", bits=4, block=0, gate=True, bias=False, total=0.))
        self.assertEqual(Config.from_dict(old), ATTENTION)
        self.assertEqual(mixtures.UngatedConfig.from_dict(config().as_dict()), config())
        self.assertEqual(replace(NEW, gate=True, bias=False, total=0.), replace(MIX, shares="sigmoid", block=32))
        for change in (dict(gate=0), dict(bias=1), dict(total=True), dict(total=-1), dict(total=np.nan), dict(total=np.inf),
                       dict(shares="chosen", bias=True), dict(shares="all", total=2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(MIX, **change)
        with self.assertRaises(ValueError):
            write_graph(replace(ATTENTION, mixture=NEW), lengths=LENGTHS)

    def test_settings(self):
        sizes = dict(num_experts_per_tok=3, moe_intermediate_size=256)
        self.assertEqual(mixtures.read(sizes | dict(num_experts=8)), Mixture(8, 3, 256))
        settings = sizes | dict(mlp_hidden_act="relu2", norm_topk_prob=True, routed_scaling_factor=2.5, n_group=1, topk_group=1, mlp_bias=False, moe_latent_size=None)
        for key in ("num_experts", "num_local_experts", "n_routed_experts"):
            self.assertEqual(mixtures.read(settings | {key: 8}), replace(NEW, bits=8, block=0))
        settings["n_routed_experts"] = 8
        self.assertEqual(mixtures.read(settings | dict(norm_topk_prob=False, routed_scaling_factor=1.)).total, 0)
        for change in (dict(n_group=2), dict(topk_group=2), dict(mlp_bias=True), dict(mlp_hidden_act="unknown"), dict(moe_latent_size=32), dict(num_experts=4),
                       dict(norm_topk_prob=False), dict(num_experts_per_tok=12), dict(moe_intermediate_size=None), dict(routed_scaling_factor=0)):
            with self.subTest(change=change), self.assertRaises(Refused):
                mixtures.read(settings | change)


if __name__ == "__main__":
    unittest.main()

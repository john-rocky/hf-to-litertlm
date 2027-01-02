"""Prove generated mixtures with stand-in weights and check what the reader sees."""
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from flatbuffers import flexbuffers

from fast import forms, moe_layer, padded, prove, simulate
from fast.container import Source
from fast.decoder import write_graph
from fast.errors import Differs, Refused
from fast.experts import PAIRS, branches
from fast.graph import INT32, OP, filled, tfl
from fast.moe import MOE
from fast.old_graph import Model
from fast.prove import LIMIT, Weights
from fast.prove_new import prove_graph
from fast.read_hf import shapes
from fast.record import Config, ExpertConfig, ExpertLinearConfig, Mixture

LENGTHS = (8, 1)
SIZES = dict(layers=4, hidden=128, heads=4, kv_heads=2, head_dim=32, ffn=96, vocab=53, cache=48, theta=1e4, norm_eps=1e-6)
MIX = Mixture(experts=8, chosen=3, width=256, shares="chosen", bits=4, block=0)
ATTENTION = ExpertConfig(**SIZES, expert_layers=(1, 2, 3), mixture=MIX)
MIXED = ExpertLinearConfig(
    **SIZES, expert_layers=(0, 1, 2, 3), shared_layers=(0, 1, 2, 3), gated_shared=(0, 1, 2, 3), shared_width=64, mixture=MIX,
    conv_layers=(0, 1, 2), linear_keys=1, linear_heads=2, linear_value=16, log_rate=True,
)


def stand_weights(c):
    sizes = {name: s if len(s) == 2 else (1, *s) for name, s in shapes(c).items()}
    for i in c.shared_layers:
        for key in ("gate", "up"):
            sizes[f"{i}.{key}"] = (c.shared_width, c.hidden)
        sizes[f"{i}.down"] = (c.hidden, c.shared_width)
    for i in c.gated_shared:
        sizes[f"{i}.shared_gate"] = (1, c.hidden)
    for i in c.conv_layers:
        sizes[f"{i}.filter"] = (1, 4 * c.channels)
    return Weights(sizes)


def with_gaps(run, gaps, chosen, padded_rows=False):
    def measured(graph, inputs, weights, kernels=None, watch=None, **kwargs):
        name = next(name for name in graph.model.signature_names if graph.model.signature(name).graph is graph)
        names = {o.outputs[0] for o in graph.operators if o.kind == "FULLY_CONNECTED" and o.inputs[1].name.endswith(".expert_router")}
        real = slice(None)
        if padded_rows:
            mask = next(v for t, v in zip(graph.inputs, inputs) if t.name == "mask")
            real = (mask if mask.dtype.kind == "b" else mask == 0)[0, 0].any(axis=-1)

        def watch_scores(tensor, value):
            if tensor in names:
                scores = np.sort(value[0, real], axis=-1)
                gap = scores[:, -chosen] - scores[:, -chosen - 1]
                relative = gap / np.maximum(np.abs(scores).max(axis=-1), np.finfo("f8").tiny)
                gaps.setdefault(name, []).extend(relative)
            if watch:
                watch(tensor, value)

        return run(graph, inputs, weights, kernels, watch_scores, **kwargs)

    return measured


def checked(c, form="published"):
    graph, gaps = write_graph(c, form, LENGTHS), {}
    with patch.object(prove, "run", with_gaps(prove.run, gaps, c.mixture.chosen)):
        with patch.object(padded, "run", with_gaps(padded.run, gaps, c.mixture.chosen, padded_rows=True)):
            worst = prove_graph(graph, c, stand_weights(c))
    return worst, {name: min(values) for name, values in gaps.items()}


def faulty(fault):
    write = moe_layer.write

    def wrong(call, layer, x):
        g, c = call.g, call.c
        if layer != 2 or not call.decode:
            return write(call, layer, x)
        m = c.mixture
        if fault in ("count", "shares"):
            change = dict(chosen=m.chosen - 1) if fault == "count" else dict(shares="chosen" if m.shares == "all" else "all")
            call.c = replace(c, mixture=replace(m, **change))
            try:
                return write(call, layer, x)
            finally:
                call.c = c
        first = len(g.sub.operators)
        y = write(call, layer, x)
        router, op = g.sub.operators[first], g.sub.operators[-1]
        if fault == "gate and up":
            op.inputs[3:7] = op.inputs[5:7] + op.inputs[3:5]
        elif fault == "before norm":
            norm = next(o for o in g.sub.operators[:first] if x in o.outputs)
            router.inputs[0] = norm.inputs[0]
        elif fault == "reversed numbers":
            numbers = op.inputs[2]
            places = g.integers(range(m.chosen - 1, -1, -1))
            op.inputs[2] = g.op(OP.GATHER, [numbers, places], g.shapes[numbers], INT32, filled(tfl.GatherOptionsT(), axis=2))
            g.sub.operators.remove(op)
            g.sub.operators.append(op)
        elif fault == "another layer":
            other = next(o for o in g.sub.operators[:first] if o.opcodeIndex == op.opcodeIndex)
            op.inputs[3:9] = other.inputs[3:9]
        elif fault == "factor":
            factors = np.ones(m.experts)
            factors[0] = .5
            op.inputs[9] = g.constant(factors, [1, 1, 1, m.experts])
        elif fault == "activation":
            attrs = flexbuffers.Loads(bytes(op.customOptions))
            attrs["activation"] = "gelu"
            op.customOptions = np.frombuffer(flexbuffers.Dumps(attrs), "u1")
        return y

    return wrong


class Proof(unittest.TestCase):
    def test_padding_sizes(self):
        for n, k, width in ((1, 1, 4), (6, 6, 8), (7, 2, 8), (25, 4, 28)):
            with self.subTest(experts=n):
                c = replace(ATTENTION, mixture=replace(MIX, experts=n, chosen=k))
                aligned = replace(c, mixture=replace(c.mixture, experts=width))
                self.assertEqual(forms.expert_bytes(c), forms.expert_bytes(aligned))
                model = Model(Source(write_graph(c, lengths=LENGTHS)))
                part = branches(model.signature("decode"))[0]
                self.assertEqual((part.choice.real, part.n), (n, width))
                self.assertEqual(part.moe.attributes["num_active_experts"], k)
                self.assertEqual(part.moe.inputs[-1].shape[-1], width)

    def test_padding_loses_even_to_zero(self):
        x = np.array([[-400, -300, -200, -500, -1], [-7, -6, -5, -4, -3]], "f4")
        number_type = simulate.number_type
        for rule in ("chosen", "all"):
            m = replace(MIX, experts=5, chosen=2, shares=rule)
            c = replace(ATTENTION, mixture=m)
            model = Model(Source(write_graph(c, lengths=(2,))))
            part = branches(model.signature("prefill_2"))[0]
            part.inputs = part.router.outputs
            part.operators = part.operators[1:-1]
            probabilities = next(o.outputs[0] for o in part.operators if o.kind == "SOFTMAX")
            part.outputs = [probabilities, part.choice.scores, *part.routed]
            for dtype in ("f4", "f2"):
                with self.subTest(rule=rule, dtype=dtype):
                    scores = np.pad(x.astype(dtype), ((0, 0), (0, 3)))[None]
                    with patch.object(simulate, "number_type", lambda t: np.dtype(dtype).type if t.type == "FLOAT32" else number_type(t)):
                        probs, ranks, shares, ids = simulate.run(part, [scores], lambda t: None)
                    self.assertEqual(probs.dtype, dtype)
                    np.testing.assert_array_equal(probs[..., 5:], 0)
                    self.assertTrue((ranks[..., 5:] < 0).all())
                    self.assertTrue((ids < 5).all())
                    np.testing.assert_array_equal(shares[0, 0], [1, 0])
                    np.testing.assert_array_equal(ids[0, 1], [4, 3])
                    real = scores[..., :5]
                    weights = np.exp(real - real.max(-1, keepdims=True))
                    expected = np.take_along_axis(weights / weights.sum(-1, keepdims=True), ids, -1)
                    if rule == "chosen":
                        expected /= expected.sum(-1, keepdims=True)
                    np.testing.assert_allclose(shares, expected, rtol=np.finfo(dtype).eps * 2)

    def agree(self, c, form="published"):
        worst, gaps = checked(c, form)
        self.assertLess(worst, LIMIT)
        self.assertEqual(set(gaps), {"decode", "prefill_1", "prefill_8"})
        for name, gap in gaps.items():
            with self.subTest(signature=name):
                self.assertGreater(gap, 1e-3)

    def test_linear_attention_with_shared_experts(self):
        for bits, block in ((4, 0), (4, 32), (4, 64), (4, 128), (8, 0), (8, 32), (8, 64)):
            with self.subTest(bits=bits, block=block):
                self.agree(replace(MIXED, mixture=replace(MIX, bits=bits, block=block)))

    def test_attention_without_shared_experts(self):
        for shares in ("chosen", "all", "sigmoid"):
            with self.subTest(shares=shares):
                self.agree(replace(ATTENTION, mixture=replace(MIX, shares=shares)))

    def test_gelu_and_prompt_logits(self):
        self.agree(replace(ATTENTION, activation="gelu"), {"prompt": {"end": "logits"}})

    def test_faults(self):
        faults = (
            ("gate and up", "chosen"), ("count", "chosen"), ("shares", "chosen"), ("shares", "all"), ("shares", "sigmoid"), ("before norm", "chosen"),
            ("reversed numbers", "chosen"), ("another layer", "chosen"), ("factor", "chosen"), ("activation", "chosen"),
        )
        for fault, shares in faults:
            with self.subTest(fault=fault, shares=shares):
                c = replace(ATTENTION, mixture=replace(MIX, shares=shares))
                with patch.object(moe_layer, "write", faulty(fault)):
                    graph = write_graph(c, lengths=LENGTHS)
                with self.assertRaises(Refused if fault == "before norm" else Differs):
                    prove_graph(graph, c, stand_weights(c))


class Reader(unittest.TestCase):
    def test_branches(self):
        for c, form in (
            (MIXED, "published"),
            (replace(MIXED, mixture=replace(MIX, block=32)), "published"),
            (replace(MIXED, mixture=replace(MIX, bits=8, block=64, shares="all")), "published"),
            (replace(ATTENTION, activation="gelu", mixture=replace(MIX, block=128)), {"prompt": {"end": "logits"}}),
        ):
            model = Model(Source(write_graph(c, form, LENGTHS)))
            self.assertEqual(set(model.signature_names), {"decode", "prefill_1", "prefill_8"})
            for name in model.signature_names:
                call = model.signature(name)
                expected = [i for i in c.expert_layers if i < c.layers - 1 or "logits" in call.outputs]
                with self.subTest(name=name, mixture=c.mixture):
                    found = branches(call)
                    self.assertEqual(len(found), len(expected))
                    for i, part in zip(expected, found, strict=True):
                        self.check_branch(c, i, call, part)

    def check_branch(self, c, layer, call, part):
        m, h = c.mixture, c.hidden
        n, k, f, t = m.experts, m.chosen, m.width, call.inputs["input_pos"].shape[0]
        op = part.moe
        self.assertEqual(op.kind, MOE)
        model = call.graph.model
        self.assertEqual([version for code, version in zip(model.codes, model.versions) if code == MOE], [1])
        self.assertEqual(op.attributes, dict(activation=c.activation, hidden_dim=f, model_dim=h, num_active_experts=k,
                                             num_experts=n, renormalized_top_weights=True, weight_type=f"int{m.bits}"))
        self.assertEqual([(x.shape, x.type) for x in op.inputs[:3]], [((1, t, h), "FLOAT32"), ((1, t, k), "FLOAT32"), ((1, t, k), "INT32")])
        self.assertEqual((op.outputs[0].shape, op.outputs[0].type), ((1, t, h), "FLOAT32"))
        self.assertEqual((op.inputs[-1].shape, op.inputs[-1].type), ((1, 1, 1, n), "FLOAT32"))
        np.testing.assert_array_equal(op.inputs[-1].values(), np.ones((1, 1, 1, n)))
        self.assertEqual(set(part.weights), {"router", *PAIRS})
        router = part.weights["router"]
        self.assertEqual((router.shape, router.type, router.place), ((n, h), "FLOAT32", None))
        self.assertEqual(part.router.inputs, [op.inputs[0], router, None])
        self.assertEqual(part.router.outputs[0].shape, (1, t, n))
        self.assertEqual([o.kind for o in part.operators],
                         ["FULLY_CONNECTED", "TOPK_V2", "SOFTMAX", MOE] if m.shares == "chosen" else ["FULLY_CONNECTED", "SOFTMAX", "TOPK_V2", MOE])
        first, second = part.operators[1:3]
        top, softmax = (first, second) if m.shares == "chosen" else (second, first)
        self.assertEqual(first.inputs[0], part.router.outputs[0])
        self.assertEqual(second.inputs[0], first.outputs[0])
        self.assertEqual((top.inputs[1].type, top.inputs[1].values().item()), ("INT32", k))
        self.assertEqual(op.inputs[1:3], [second.outputs[0], top.outputs[1]])
        self.assertEqual(softmax.option(0, "f"), 1.0)
        for key, x in part.weights.items():
            self.assertEqual(x.name, f"weight:{layer}.expert_{key}")
        for (rows, width), codes, scales in zip(((f, h), (f, h), (h, f)), op.inputs[3:9:2], op.inputs[4:9:2]):
            block = m.block or width
            self.assertEqual((codes.shape, codes.type, codes.place), ((rows, n, 1, width), f"INT{m.bits}", None))
            self.assertEqual((scales.shape, scales.type, scales.place), ((rows, n, 1, width // block), "FLOAT16", None))
            q = codes.quantization
            self.assertEqual((len(q.numbers(2, "f")), len(q.numbers(3, "q")), q.number(4, "B")), (0, 0, tfl.QuantizationDetails.BlockwiseQuantization))
            details = q.table(5)
            self.assertEqual((details.number(0), details.number(1), details.number(2)), (scales.index, -1, block))
            self.assertEqual(details.numbers(3).tolist(), [1, 1, 1, block])
        at = call.graph.operators.index(op)
        self.assertTrue(all(call.graph.operators.index(o) < at for o in part.operators[:-1]))
        readers = [o for o in call.graph.operators[at + 1:] if op.outputs[0] in o.inputs]
        self.assertEqual(len(readers), 1)
        self.assertEqual((readers[0].kind, readers[0].inputs[1]), ("ADD", op.outputs[0]))


class Records(unittest.TestCase):
    def test_invalid_mixtures(self):
        for change in (dict(experts=5, chosen=6), dict(chosen=9), dict(block=48), dict(block=32, width=40), dict(bits=2), dict(shares="some"),
                       dict(experts=0), dict(chosen=0), dict(width=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(MIX, **change)
        with self.assertRaises(ValueError):
            replace(ATTENTION, hidden=40, mixture=replace(MIX, block=32))

    def test_round_trip(self):
        for config in (ATTENTION, MIXED):
            for c in (config, replace(config, mixture=None)):
                with self.subTest(config=type(c).__name__, mixture=c.mixture):
                    d = c.as_dict()
                    self.assertEqual("mixture" in d, c.mixture is not None)
                    self.assertEqual(Config.from_dict(d), c)
                    self.assertEqual(Config.from_dict(json.loads(json.dumps(d))), c)

    def test_neither_mixture_nor_copy(self):
        with self.assertRaises(ValueError):
            write_graph(replace(ATTENTION, mixture=None), lengths=LENGTHS)


if __name__ == "__main__":
    unittest.main()

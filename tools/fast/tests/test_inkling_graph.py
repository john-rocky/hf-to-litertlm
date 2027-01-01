from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import contract, decoder, graph, inkling_attention, moe_layer, old_graph, pack, read_hf, simulate
from fast.check_conditions import _inkling
from fast.condition import Row
from fast.container import Source
from fast.expert_weights import Bank
from fast.hf_config import to_config
from fast.inkling_attention import positions
from fast.inkling_graph import Call
from fast.model_rounding import Rounding
from fast.prove_new import ExpertWeights, prove_graph
from inkling_fixture import checkpoint, settings
from test_original import Folder


class Proof(Folder):
    def test_long_positions(self):
        c = replace(to_config(settings()), cache=1048576, floor=8192)
        model = graph.Model()
        call = Call(model.graph("decode"), c, 1)
        call.pos = call.port("input_pos", [1], graph.INT32)
        call.mask = call.port("mask", [1, 1, 1, c.cache], graph.BOOL)
        positions(call)
        model.signature(call.g, call.inputs, dict(tau=call.tau))
        sub = old_graph.Model(Source(model.serialize())).signature("decode").graph
        mask = np.ones((1, 1, 1, c.cache), bool)
        for p in (8191, 8192, 65518, 65519, c.cache-1):
            expected = 1 + c.alpha * np.log(max(1, (p+1) / c.floor))
            for half, tolerance in ((False, 1e-7), (True, .001)):
                tau, = simulate.run(sub, [np.array([p], "i4"), mask], lambda t: None, single=True, half_width=half)
                self.assertAlmostEqual(tau.item(), expected, delta=tolerance)

    def rounded(self, c, bits, weights, pool):
        options = SimpleNamespace(bits=bits, scales="32", table=8, output_bits=bits, threads=2)
        original = SimpleNamespace(config=c, weights=weights)
        return Rounding(options, None).plain(original, pool)

    def test_eighth_expert(self):
        c = to_config(settings())
        c = replace(c, hidden=2304, mixture=replace(c.mixture, experts=128, chosen=8))
        w = np.zeros((128, c.hidden), "<f4")
        w[:7, 0] = 1
        w[7, :2] = .010009765625, 1
        w[8, :2] = .009765625, .25
        path = self.folder / "router"
        (w.view("<u4") >> 16).astype("<u2").tofile(path)
        source = read_hf.Weight(path, "router", "BF16", w.shape, 0)
        model = graph.Model()
        call = Call(model.graph("decode"), c, 1)
        x = call.port("x", [1, 1, c.hidden])
        ids, shares = moe_layer.choose(call, 0, x)
        model.signature(call.g, call.inputs, dict(ids=ids, shares=shares))
        with ThreadPoolExecutor(2) as pool:
            for bits in (4, 8):
                matrices = self.rounded(c, bits, {"0.expert_router": source}, pool)
                matrices["0.expert_bias"] = Row(np.zeros(128, "<f4"))
                bound = pack.Binder(model.serialize(), matrices)
                sub = old_graph.Model(Source(b"".join(bound.graph()))).signature("decode").graph
                router = sub.operators[0].inputs[1]
                self.assertEqual((router.type, router.shape), ("FLOAT32", w.shape))
                np.testing.assert_array_equal(router.values(), w)
                chosen, _ = simulate.run(sub, [w[:1, None]], lambda t: None, single=True)
                np.testing.assert_array_equal(np.sort(chosen.ravel()), np.arange(8))

    def test_controllers(self):
        original = checkpoint(self.folder)
        model = read_hf.read_model(self.folder)
        c = model.config
        w = np.zeros((c.rank, 2*c.hidden), "<f4")
        w[0, :2] = 1, .03125
        model.weights["2.q_down"] = SimpleNamespace(shape=w.shape, rows=lambda i, n: w[i:i+n])
        with ThreadPoolExecutor(2) as pool:
            made = self.rounded(c, 4, model.weights, pool)
            for layer in range(c.first, c.end):
                for part in ("q", "k", "v", "mlp"):
                    for role in ("down", "control"):
                        m = pack.Weight(f"{layer}.{part}_{role}", made)
                        self.assertEqual((m.bits, m.block, m.scale_bits), (8, 0, 32))
                        self.assertEqual(len(m.scales()), 4*m.shape[0])
            down = made["2.q_down"]
            small = np.frombuffer(down.codes(0, 1), "i1")[1] * np.frombuffer(down.scales(0, 1), "<f4")[0]
            self.assertAlmostEqual(small, 4/127)
            self.assertEqual(made["2.q"].bits, 4)
            for i in range(c.layers):
                router = made[f"{i}.expert_router"]
                self.assertEqual(router.bits, 32)
                self.assertEqual(router.codes(0, router.shape[0]), original[f"layers.{i}.mlp.gate.weight"].tobytes())

    def test_no_axis_is_too_long_for_a_gpu(self):
        """128 rows with 4,096 places each, in one line, were more than WebGPU starts in one direction: it left the operator out, and the replies were wrong."""
        checkpoint(self.folder)
        c = replace(read_hf.read_model(self.folder, 128).config, cache=4096)
        model = old_graph.Model(Source(decoder.write_graph(c, lengths=[128, 1])))
        for name in model.signature_names:
            sub = model.signature(name).graph
            for step in sub.operators:
                for value in step.outputs:
                    self.assertLessEqual(max(value.shape, default=1), inkling_attention.WIDEST, (name, step.kind, value.shape))
        self.assertNotIn("too_wide", [found.check for found in contract.broken(model)])
        with patch.object(inkling_attention, "WIDEST", 128 * 4096):
            model = old_graph.Model(Source(decoder.write_graph(c, lengths=[128, 1])))
        found = [b for b in contract.broken(model) if b.check == "too_wide"]
        self.assertEqual({(b.effect, b.where.split(",")[0]) for b in found}, {(contract.WRONG, "prefill_128")})
        self.assertIn("524,288 places", found[0].text)

    def test_places_in_pieces(self):
        checkpoint(self.folder)
        original = read_hf.read_model(self.folder, 128)
        shapes = {k: v.shape for k, v in (original.weights | original.vectors).items() if not isinstance(v, Bank)}
        c = original.config
        whole = None  # how often the places are looked up when they stay in one line
        for widest, pieces in ((8 * 128, 1), (8 * 128 - 1, 2), (3 * 128, 4), (1, 8)):
            with self.subTest(pieces=pieces), patch.object(inkling_attention, "WIDEST", widest):
                graph = decoder.write_graph(c, lengths=[8, 1])
                found = sum(step.kind == "GATHER" and step.outputs[0].shape == (1, c.heads, 8 // pieces * 128)
                            for step in old_graph.Model(Source(graph)).signature("prefill_8").graph.operators)
                whole = whole or found
                self.assertGreater(whole, c.layers)
                self.assertEqual(found, pieces * whole)
                self.assertLess(prove_graph(graph, c, ExpertWeights(shapes)), 1e-5)

    def test_graph(self):
        data = checkpoint(self.folder)
        original = read_hf.read_model(self.folder, 128)
        shapes = {k: v.shape for k, v in (original.weights | original.vectors).items() if not isinstance(v, Bank)}
        c = original.config
        for bits, block in ((8, 0), (4, 32)):
            c = replace(c, mixture=replace(c.mixture, bits=bits, block=block))
            graph = decoder.write_graph(c, lengths=[8, 4, 1])
            self.assertLess(prove_graph(graph, c, ExpertWeights(shapes)), 1e-5)
            model = old_graph.Model(Source(graph))
            for name in model.signature_names:
                net = contract.Net(model.signature(name))
                self.assertNotIn("left_matrix", [check for check, *_ in net.runtime_inputs()])
            self.assertEqual(list(_inkling(model)), [])

        from fast.inkling_file import constants

        taps = np.frombuffer(constants(original)["1.k_static"].codes(0, 1), "<f4").reshape(4, -1)
        np.testing.assert_array_equal(taps, data["layers.1.attn.k_sconv.static_w"][::-1])
        call = model.signature("decode")
        write = next(o for o in call.graph.operators if o.kind == "odml.cache_update")
        write.inputs[2] = call.inputs["param_tensor"]
        step = next(o for o in call.graph.operators if o.kind == "odml.short_conv_step" and o.attributes.get("num_heads"))
        body = model.graph(step.body)
        reverse = next(o for o in body.operators if o.kind == "GATHER" and o.inputs[0] is body.inputs[2])
        fixed = next(o for o in body.operators if o.kind == "RESHAPE" and o.inputs[0] is reverse.outputs[0])
        fixed.inputs[0] = body.inputs[2]
        self.assertEqual({f.check for f in _inkling(model)}, {"live_range", "tap_order"})

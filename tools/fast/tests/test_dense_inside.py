"""Check the graph, table order and CPU scores when dense projections occupy the last expert slots."""
import hashlib
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import litert_lm as lm
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from fast import forms, metadata, moe_layer, pack, plain_experts
from fast.arguments import form_name
from fast.check_file import File
from fast.container import Source
from fast.decoder import Call, write_graph
from fast.errors import Differs, Refused
from fast.expert_weights import Tables
from fast.experts import branches
from fast.graph import FLOAT32, INT32, Model
from fast.grouped_experts import grouped
from fast.moe import Projection
from fast.old_graph import Model as Reader
from fast.parts import Form
from fast.plain_experts import plain
from fast.prove import LIMIT
from fast.prove_new import prove_graph
from fast.read_hf import shapes
from fast.record import ExpertConfig, Mixture
from fast.reference import ACTIVATIONS
from tests.test_expert_checks import Array, byte_tokenizer
from tests.test_expert_weights import checkpoint
from tests.test_moe_layer import LENGTHS, stand_weights
from tests.test_original import Folder, run_model, write_original
from tests.test_plain_mixtures import bank, logits


class Squared(ExpertConfig):
    # The checkpoint reader for squared ReLU currently requires routed experts alone.
    def __post_init__(self):
        object.__setattr__(self, "activation", "silu")
        super().__post_init__()
        object.__setattr__(self, "activation", "relu2")


def config(n=8, pieces=2, shared=True, gated=True, bits=4, block=32):
    options = {} if gated else dict(gate=False, shares="sigmoid", bias=True, total=2.5)
    m = Mixture(n, 3, 64, bits=bits, block=block, inside=pieces, **options)
    cls = ExpertConfig if gated else Squared
    layers = (0, 1)
    return cls(layers=2, hidden=64, heads=4, kv_heads=2, head_dim=16, ffn=pieces * m.width, vocab=259, cache=128, theta=1e4, norm_eps=1e-6,
               expert_layers=layers, shared_layers=layers, gated_shared=layers if shared else (), shared_width=pieces * m.width, mixture=m)


def apart(c):
    return replace(c, mixture=replace(c.mixture, inside=0))


class Proof(unittest.TestCase):
    def test_graphs(self):
        both = False, True
        for args in product((8, 128), (1, 2, 4), both, both, (4, 8), (0, 32)):
            with self.subTest(args=args):
                c = config(*args)
                graph = write_graph(c, lengths=LENGTHS)
                self.assertLess(prove_graph(graph, c, stand_weights(c)), LIMIT)
                model = Reader(Source(graph))
                m = c.mixture
                for name in model.signature_names:
                    call = model.signature(name)
                    for part in branches(call):
                        op = part.moe
                        self.assertEqual(part.router.inputs[1].shape, (m.experts, c.hidden))
                        self.assertEqual(op.attributes["num_experts"], m.experts + m.inside)
                        self.assertEqual(op.attributes["num_active_experts"], m.chosen + m.inside)
                        self.assertEqual(op.inputs[-1].shape[-1], m.experts + m.inside)
                        add, = [o for o in call.graph.operators if op.outputs[0] in o.inputs]
                        self.assertEqual((add.kind, add.inputs[1]), ("ADD", op.outputs[0]))

    def test_wrong_width_or_missing_dense_part(self):
        c = config()
        for change in (dict(shared_width=127), dict(shared_width=64), dict(shared_layers=(0,))):
            with self.subTest(change=change), self.assertRaises(Refused):
                write_graph(replace(c, **change), lengths=LENGTHS)
        for value in (-1, True, .5):
            with self.assertRaises(ValueError):
                replace(c.mixture, inside=value)

    def test_gate_and_router(self):
        c = config()
        write = moe_layer.write

        def change(call, layer, x):
            g = call.g
            if not call.decode or layer:
                return write(call, layer, x)
            if fault == "no gate":
                call.c = replace(c, gated_shared=())
                y = write(call, layer, x)
                call.c = c
                return y
            first = len(g.sub.operators)
            y = write(call, layer, x)
            if fault == "one gate":
                shares = g.sub.operators[-2]
                shares.inputs[-1] = g.number(1., [1, 1, 1])
            else:
                g.sub.operators[first].inputs[1] = g.tensor([c.mixture.experts + 2, c.hidden], name="weight:0.expert_router")
            return y

        for fault in ("no gate", "one gate", "router"):
            with self.subTest(fault=fault), patch.object(moe_layer, "write", change):
                graph = write_graph(c, lengths=LENGTHS)
                with self.assertRaises(Refused if fault == "router" else Differs):
                    prove_graph(graph, c, stand_weights(c))

    def test_down_pieces_exchanged(self):
        apply = Projection.apply
        c = config()

        def exchange(self, x, ids, scales):
            # The graph calls all the experts together. The plain decoder calls one at a time.
            if len(ids) > 1 and self.average is not None:
                ids = np.where(ids >= c.mixture.experts, ids ^ 1, ids)
            return apply(self, x, ids, scales)

        graph = write_graph(c, lengths=LENGTHS)
        with patch.object(Projection, "apply", exchange), self.assertRaises(Differs):
            prove_graph(graph, c, stand_weights(c))

    def test_unequal_shares(self):
        c = config(shared=False)
        write = moe_layer.write
        append = plain_experts.with_dense

        def weighted(*args, **more):
            ids, shares = append(*args, **more)
            shares[:, -2:] = [.25, .75]
            return ids, shares

        def change(call, layer, x):
            y = write(call, layer, x)
            g, t = call.g, call.t
            ids, shares = g.sub.operators[-3:-1]
            shares.inputs[1] = g.constant([.25, .75] * t, [1, t, 2])
            if wrong:
                ids.inputs[1] = g.constant([9, 8] * t, [1, t, 2], INT32)
            return y

        with patch.object(plain_experts, "with_dense", weighted), patch.object(moe_layer, "write", change):
            wrong = False
            self.assertLess(prove_graph(write_graph(c, lengths=LENGTHS), c, stand_weights(c)), LIMIT)
            wrong = True
            with self.assertRaises(Refused):
                prove_graph(write_graph(c, lengths=LENGTHS), c, stand_weights(c))

    def test_forms(self):
        for pieces in (1, 2, 3, 4, 5):
            c = apart(config(pieces=pieces))
            def chosen(*names):
                form, _ = forms.choose(c, "", 4, switches=list(map(form_name, names)))
                return {p.get("experts", "apart") for p in form.values()}

            self.assertEqual(chosen(), {"apart"})
            with self.assertRaises(forms.LedgerError):
                forms.choose(c, "", 4, switches=["experts.apart"])
            if pieces <= 4:
                self.assertEqual(chosen("experts.with_dense"), {"with_dense"})
            else:
                with self.assertRaises(forms.LedgerError):
                    chosen("experts.with_dense")
        for bad in (replace(c, shared_width=65), replace(c, shared_layers=(1,))):
            with self.assertRaises(forms.LedgerError):
                forms.choose(bad, "", 4, switches=["experts.with_dense"])


def matrix(name, values, path):
    w = Array(values, path)
    w.name, w.offset = name, 0
    return w


def packed(tables):
    return {name: np.frombuffer(table.codes(0, table.shape[0]), "u1").reshape(*table.tensor_shape[:2], -1).copy()
            for name, table in tables.items()}


class Numbers(Folder):
    def test_pieces_and_routed_bytes(self):
        rng = np.random.default_rng(584)
        with ThreadPoolExecutor(2) as pool:
            for pieces, gated, bits, block in product((1, 2, 4), (False, True), (4, 8), (0, 32)):
                m = config(pieces=pieces, gated=gated, bits=bits, block=block).mixture
                for part in (("gate", "up", "down") if gated else ("up", "down")):
                    with self.subTest(m=m, part=part):
                        name = "0.expert_" + part
                        down = part == "down"
                        shape = (96, m.width) if down else (m.width, 96)
                        values = rng.normal(0, .1, (m.experts + pieces, *shape)).astype("f4")
                        original = bank(name, values[:m.experts], self.folder)
                        dense = matrix(part, np.concatenate(values[m.experts:], axis=int(down)), self.folder)
                        with patch.object(dense, "rows", wraps=dense.rows) as read:
                            found = packed(Tables(m, pool, 2).tables(name, original, dense))
                        self.assertEqual([i for call in read.call_args_list for i in range(call.args[0], sum(call.args))], list(range(dense.shape[0])))
                        old = Tables(replace(m, inside=0), pool, 2)
                        routed = packed(old.tables(name, original))
                        whole = Tables(replace(m, inside=0, experts=m.experts + pieces, shares="all", bias=False, total=0., direct=False), pool, 2)  # the same pieces as experts of their own, and filler behind them
                        all_parts = packed(whole.tables(name, bank(name, values, self.folder)))
                        self.assertEqual(found.keys(), routed.keys())
                        for key, data in found.items():
                            np.testing.assert_array_equal(data[:, :m.experts], routed[key])
                            np.testing.assert_array_equal(data, all_parts[key][:, :m.experts + pieces])
                        with self.assertRaises(Refused):
                            Tables(m, pool, 2).tables(name, original, matrix(part, dense.value[:-1], self.folder))

    def test_sum_of_pieces(self):
        rng = np.random.default_rng(12)
        with ThreadPoolExecutor(2) as pool:
            for pieces, gated, shared in product((1, 2, 4), (False, True), (False, True)):
                c = config(pieces=pieces, gated=gated, shared=shared)
                m = c.mixture
                values = {part: rng.normal(0, .1, shape) for part, shape in shapes(c).items() if part.startswith("0.")}
                x = rng.normal(size=(7, c.hidden))
                gate = x @ values["0.shared_gate"].T if shared else None
                scores = x @ values["0.expert_router"].T
                act = ACTIVATIONS[c.activation]

                def part(name, e):
                    if e < m.experts:
                        return values["0.expert_" + name][e]
                    return np.split(values["0." + name], pieces, axis=int(name == "down"))[e - m.experts]

                up = x @ values["0.up"].T
                hidden = act(x @ values["0.gate"].T) * up if gated else act(up)
                dense = hidden @ values["0.down"].T
                if shared:
                    dense /= 1 + np.exp(-gate)
                bias = values.get("0.expert_bias")
                routed = grouped(x, scores, apart(c).mixture, act, part, pool, bias)
                combined = grouped(x, scores, m, act, part, pool, bias, shared_gate=gate)
                np.testing.assert_allclose(combined, routed + dense, atol=1e-12, rtol=1e-12)

    def test_old_file(self):
        checkpoint(self.folder, f=32, s=32)
        path = self.folder / "apart.litertlm"
        # The command line and the hash of the tool in the header change with every edit.
        with patch("fast.model.of_a_model", return_value={}):
            code, text = run_model(self.folder, path, "--threads", 2, "--bits", 4, "--context", 256, "--form", "gate.one_row", "--prompt-lengths", "128,64,16")
        self.assertEqual(code, 0, text)
        # The shared matrices with one block of 32 weights a row hold one 32-bit scale a row. The first two pages hold the notes and the chat template, which can grow.
        self.assertEqual(hashlib.sha256(path.read_bytes()[32768:]).hexdigest(), "a2936d3011f8d1aa0c58902a8ed32d6f0937c693f96a97006556a94b0be29da1")

    def test_model(self):
        for pieces in (1, 2):
            checkpoint(self.folder, f=32, s=32 * pieces)
            path = self.folder / f"dense{pieces}.litertlm"
            report = path.with_suffix(".json")
            code, text = run_model(self.folder, path, "--threads", 2, "--bits", 4, "--context", 256, "--json", report, "--form", "experts.with_dense")
            self.assertEqual(code, 0, text)
            made = json.loads(report.read_text())
            self.assertTrue(made["same_weights"]["same"])
            self.assertEqual(made["config"]["mixture"]["inside"], pieces)
            sub = File(path).decoder.subgraph("decode")
            tensors = {t.name.decode(): t for t in sub.tensors}
            self.assertEqual(tensors["weight:0.expert_up_codes"].shape[1], 8 + pieces)
            self.assertNotIn("0.down", tensors)


class Runtime(Folder):
    def scores(self, path, c, values):
        graph = File(path).decoder
        stored = values.copy()
        for t in graph.subgraph("decode").tensors:
            name = t.name.decode().removeprefix("weight:")
            if name.endswith(("_codes", "_scales")):
                dtype = "i1" if name.endswith("_codes") else "<f2"
                stored[name] = graph.stored(t).view(dtype).reshape(*t.shape[:-1], -1)
        with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=c.cache, cache_dir=str(self.folder), enable_ynnpack=False) as engine:
            front, rest = "a sample", " text"
            tokens = [engine.bos_token_id] if engine.bos_token_id is not None else []
            tokens += engine.tokenize(front)
            target = engine.tokenize(rest)
            with engine.create_session(apply_prompt_template=False) as session:
                session.run_prefill([front])
                actual = session.run_text_scoring([rest]).token_scores[0]
        scores = logits(c, stored, tokens + target, lambda p, x: plain(c, stored.__getitem__, p, x))
        rows = scores[len(tokens) - 1:-1]
        expected = rows[np.arange(len(target)), target] - np.log(np.exp(rows).sum(-1))
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)
        return np.array(actual), expected, stored

    def branch(self, c, stored):
        # The standalone CPU delegate takes GELU and FLOAT32 scales. LiteRT-LM above runs SiLU and FLOAT16.
        c = replace(c, activation="gelu")
        model = Model()
        g = model.graph("decode")
        x = g.tensor([1, 3, c.hidden])
        y = moe_layer.write(Call(g, c, Form(), 3), 0, x)
        model.signature(g, dict(x=x), dict(y=y))
        for tensor in g.sub.tensors:
            if tensor.name.startswith("weight:"):
                value = stored[tensor.name.removeprefix("weight:")]
                if tensor.name.endswith("_scales"):
                    tensor.type, value = FLOAT32, value.astype("f4")
                tensor.buffer = model.buffer(value.tobytes())
        graph = model.serialize()
        runtime = Interpreter(model_content=graph, num_threads=1)
        data = np.random.default_rng(10).normal(size=(1, 3, c.hidden)).astype("f4")
        actual = runtime.get_signature_runner("decode")(x=data)["y"]
        expected = plain(c, stored.__getitem__, "0.", data[0].astype("f8"))
        np.testing.assert_allclose(actual[0], expected, atol=2e-5, rtol=0)

    def test_cpu_scores(self):
        for c in (config(bits=8, block=0), config(pieces=1), config(shared=False, gated=False)):
            with self.subTest(m=c.mixture):
                self.compare_scores(c)

    def compare_scores(self, c):
        write_original(self.folder, "llama", vocab_size=c.vocab)
        byte_tokenizer(self.folder / "tokenizer.json")
        sections, _, _ = metadata.describe(self.folder, c)
        rng = np.random.default_rng(42)
        values = {name: rng.normal(1. if name.endswith("norm") else 0., .05, shape).astype("f4") for name, shape in shapes(c).items()
                  if c.mixture.gate or not name.endswith(".gate")}
        results = []
        with ThreadPoolExecutor(2) as pool:
            for case in (apart(c), c) if c.mixture.gate else (c,):
                tables = Tables(case.mixture, pool, 2)
                path = self.folder / f"test{case.mixture.bits}_{case.mixture.inside}.litertlm"
                matrices = {k: matrix(k, w.reshape(-1, w.shape[-1]), path) for k, w in values.items() if w.ndim < 3}
                for name, w in values.items():
                    if w.ndim == 3:
                        dense = matrices.pop(name.replace(".expert_", ".")) if case.mixture.inside else None
                        matrices.update(tables.tables(name, bank(name, w, path), dense))
                graph = write_graph(case, {"prompt": {"input": "tokens"}}, LENGTHS)
                pack.write_file(path, graph, matrices, sections, runtime=forms.EXPERT_RUNTIME)
                actual, expected, stored = self.scores(path, case, values)
                results.append((actual, expected))
            if c.mixture.bits == 8:
                self.branch(c, stored)
        if not c.mixture.gate:
            return
        (old, before), (new, after) = results
        np.testing.assert_allclose(new - old, after - before, atol=2e-5, rtol=0)
        np.testing.assert_allclose(new, old, atol=.01, rtol=0)


if __name__ == "__main__":
    unittest.main()

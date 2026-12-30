"""Try changes that can escape a proof with only two groups of chosen experts."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_expert_weights, check_experts, check_rounding, moe, moe_layer, plain_experts, read_hf
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.check_run import Program
from fast.check_short import Beginning, own_scores
from fast.decoder import write_graph
from fast.errors import Differs, Refused
from fast.graph import OP
from fast.prove_new import prove_graph
from tests import test_moe_layer, test_plain_mixtures
from tests.test_expert_checks import original, write
from tests.test_expert_weights import checkpoint
from tests.test_moe_layer import ATTENTION, LENGTHS, MIX, stand_weights
from tests.test_original import Folder


def change(fault, decode=True):
    write_layer = moe_layer.write

    def wrong(call, layer, x):
        g, m = call.g, call.c.mixture
        start = len(g.sub.operators)
        result = write_layer(call, layer, x)
        if layer != call.c.layers - 1 or call.decode != decode or not decode and call.t == 1:
            return result
        op = g.sub.operators[-1]
        if fault == "scores":
            top = next(o for o in g.sub.operators[start:] if g.model.schema.operatorCodes[o.opcodeIndex].builtinCode == OP.TOPK_V2)
            top.inputs[0] = g.gather(top.inputs[0], g.integers([1, 0, *range(2, m.experts)]), axis=2)
            g.sub.operators.insert(g.sub.operators.index(top), g.sub.operators.pop())
        else:
            factors = np.full(m.experts, 1. if m.gate else .5)
            factors[0] = fault
            op.inputs[-1] = g.constant(factors, [1, 1, 1, m.experts])
        return result

    return wrong


class Proof(unittest.TestCase):
    def reject(self, c, fault):
        with patch.object(moe_layer, "write", fault):
            graph = write_graph(c, {"prompt": {"end": "logits"}}, LENGTHS)
        with self.assertRaisesRegex(Differs, "expert"):
            prove_graph(graph, c, stand_weights(c))

    def test_last_layer_of_one_signature(self):
        c = replace(ATTENTION, mixture=replace(MIX, experts=16, chosen=2))
        for fault in ("scores", 0, 2):
            for decode in (False, True):
                with self.subTest(fault=fault, decode=decode):
                    self.reject(c, change(fault, decode))

    def test_order_count_and_shares(self):
        for fault in ("reversed numbers", "count", "shares"):
            with self.subTest(fault=fault):
                self.reject(ATTENTION, test_moe_layer.faulty(fault))

    def test_correction(self):
        for fault in ("choice", "bias in shares"):
            with self.subTest(fault=fault):
                self.reject(test_plain_mixtures.config(), test_plain_mixtures.faulty(fault))

    def test_more_experts_than_columns(self):
        c = replace(ATTENTION, mixture=replace(MIX, experts=132, shares="all"))
        seen = {}
        run = plain_experts.run

        def watch(part, inputs, substitute):
            shares, ids = run(part, inputs, substitute)
            seen.setdefault(part, []).extend(ids[0])
            return shares, ids

        with patch.object(plain_experts, "run", watch):
            prove_graph(write_graph(c, lengths=LENGTHS), c, stand_weights(c))
        self.assertEqual(len(seen), 7)  # three decode layers and two in each prompt
        for rows in seen.values():
            for rank in zip(*rows):
                self.assertEqual(set(rank), set(range(c.mixture.experts)))
        self.reject(c, change("scores"))

    def test_false_option(self):
        with self.assertRaisesRegex(Refused, "renormalized_top_weights"):
            moe.options(dict(activation="silu", weight_type="int4", num_experts=8, num_active_experts=2, model_dim=64, hidden_dim=32, renormalized_top_weights=False))


class Files(Folder):
    def setUp(self):
        super().setUp()
        self.path = self.folder / "model.litertlm"
        self.author = original(self.folder / "author", 4, 32, 32, False, False)

    def test_factor_in_weights(self):
        with patch.object(moe_layer, "write", change(2)):
            write(self.path, self.author)
        line = check_rounding.compare_with_original(File(self.path), self.folder / "author", 1)
        self.assertFalse(line.passed)
        self.assertIn("factor", line.sentence)

    def test_unknown_router(self):
        write(self.path, self.author)
        file = File(self.path)
        graph = file.decoder
        sub = graph.subgraph("prefill_16")
        made = {i: op for op in sub.operators for i in op.outputs}
        op = next(op for op in sub.operators if check_experts.is_moe(graph, op))
        product = check_experts.router(graph, sub, op, made)
        product.inputs = list(product.inputs)
        product.inputs[0] = made[op.inputs[0]].inputs[0]
        self.assertFalse(Program(graph, "prefill_16").routers)
        with self.assertRaisesRegex(Refused, "router"):
            AgainstTheOriginal(file, self.author, 1)

    def test_identical_rows_and_busy_experts(self):
        write(self.path, self.author)
        program = Program(File(self.path).decoder, "decode")
        op = next(o for o in program.sub.operators if check_experts.is_moe(program.graph, o))
        row = np.random.default_rng(3).standard_normal((1, 1, 64), dtype="f4")

        def compute(count):
            inputs = np.repeat(row, count, axis=1)
            ids = np.tile(np.array([1, 3], "i4"), (1, count, 1))
            shares = np.full(ids.shape, .5, "f4")
            return check_experts.compute(program, op, dict(zip(op.inputs, (inputs, shares, ids))), 2)

        one = compute(1)
        with patch.object(check_experts, "unpack", wraps=check_experts.unpack) as unpack:
            many = compute(4101)
        self.assertEqual(unpack.call_count, 6)
        np.testing.assert_allclose(many, np.broadcast_to(one, many.shape), rtol=0, atol=1e-6 * np.abs(one).max())  # not every processor gives the same last bit

    def test_shards(self):
        write(self.path, self.author)
        weights = check_rounding._original(self.folder / "author")[0]
        banks = {i: weights[i, "expert weights"] for i in range(4)}
        for i, bank in banks.items():
            for part, sources in bank.parts.items():
                for e, source in sources.items():
                    path = self.folder / f"{i}.{part}.{e}"
                    path.hardlink_to(source.path)
                    source.path = path
        opened, real = [], Path.open

        def limited(path, *args, **kwargs):
            self.assertLess(sum(not f.closed for f in opened), 16)
            opened.append(real(path, *args, **kwargs))
            return opened[-1]

        graph = File(self.path).decoder
        with patch.object(Path, "open", limited), ThreadPoolExecutor(2) as pool:
            faults, _ = check_expert_weights.compare(graph, banks, 4, 4, pool, 2)
        self.assertFalse(faults)
        self.assertTrue(all(f.closed for f in opened))

    def test_vocabulary(self):
        write(self.path, self.author, prompt_logits=True)
        program = Beginning(File(self.path).decoder, "prefill_16")
        ids = np.arange(259)
        with patch.object(check_experts, "unpack", wraps=check_experts.unpack) as unpack:
            scores = own_scores(program, ids, 1)
        self.assertLessEqual(unpack.call_count, 3 * 8 * 3)
        separate = np.concatenate([own_scores(program, ids[i:i + program.count], 1) for i in range(0, len(ids), program.count)])
        np.testing.assert_allclose(scores, separate, atol=1e-4)


class Names(Folder):
    def test_prefixes(self):
        for whole in (False, True):
            with self.subTest(whole=whole):
                checkpoint(self.folder, whole=whole, alter=lambda w: w.update({"model.mtp.x": np.ones(2)}))
                read_hf.read_model(self.folder)

    def test_layout_per_layer(self):
        def split(w):
            prefix = "model.layers.1.mlp.experts."
            for e, pair in enumerate(w.pop(prefix + "gate_up_proj")):
                for part, matrix in zip(("gate", "up"), np.split(pair, 2)):
                    w[prefix + f"{e}.{part}_proj.weight"] = matrix
            for e, matrix in enumerate(w.pop(prefix + "down_proj")):
                w[prefix + f"{e}.down_proj.weight"] = matrix

        expected = checkpoint(self.folder, alter=split)
        model = read_hf.read_model(self.folder)
        for i in (0, 1):
            for part in ("gate", "up", "down"):
                name = f"{i}.expert_{part}"
                np.testing.assert_array_equal(model.weights[name].expert(3), expected[name][3])


if __name__ == "__main__":
    unittest.main()

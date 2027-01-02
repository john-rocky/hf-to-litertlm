"""Small files with routed layers, including a separate bank in the look-ahead layer."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from unittest import mock

import numpy as np

from fast import check_drafts, drafted, drafting, late, moe_layer, small_table
from fast.errors import Refused
from fast.find_model import find_model
from fast.graph import OP
from tests import draft_fixture as fixture, test_draft_kinds as kinds
from tests.test_dflash2 import SMALL


def exchange(choose):
    def swapped(call, layer, x):
        ids, shares = choose(call, layer, x)
        if call.g.sub.name == "verify" and call.t > 1:
            g, k = call.g, call.c.mixture.chosen
            ids = g.concat([g.slice(ids, [0, i, 0], [1, 1, k]) for i in [1, 0, *range(2, call.t)]], 1)
        return ids, shares
    return swapped


def omit(with_dense):
    def routed_only(call, layer, x, chains=None):
        if call.g.sub.name == "verify":
            return call.routed(layer, x, f"{layer}.")
        return with_dense(call, layer, x, chains)
    return routed_only


def earlier(count):
    def too_few(call, w):
        n = count(call, w)
        if call.kind != "verify":
            return n
        g = call.g
        return call.whole(OP.MAXIMUM, [g.subtract(n, g.integers([1])), g.integers([0])], [1])
    return too_few


class Files(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def build(self, source, drafter, context, *forms):
        old = self.folder / "old.litertlm"
        new = self.folder / "new.litertlm"
        result = fixture.model(self.folder, source, old, "--bits", 4, *forms, context=context)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = kinds.arguments(old, drafter, new, "--no-gpu")
        both = drafting.Both(args, find_model(str(drafter)))
        both.read_weights(self.enterContext(ThreadPoolExecutor(1)))
        both.prove()
        self.both, self.args, self.new = both, args, new

    def broken(self, module, name, fault, message):
        b, old = self.both, self.both.plan.old
        with mock.patch.object(module, name, fault(getattr(module, name))):
            graph = drafted.write_drafted(old.config, b.plan._graph_form(), b.plan.lengths, b.drafter, b.drafts,
                                          b.check, experts=old.experts, low_scores=b.plan.low_scores)
        self.assertNotEqual(graph, b.graph)
        with mock.patch.object(b, "graph", graph), self.assertRaisesRegex(Refused, message):
            b.prove()

    def check_file(self):
        self.both.write(self.new)
        lines = dict(islice(check_drafts.lines(self.both, self.new, self.args), 3))
        for line in lines.values():
            self.assertTrue(line.passed, line.sentence)
        numbers = lines["numbers"].details
        self.assertEqual(numbers["added_file_bytes"], self.new.stat().st_size - Path(self.args.old).stat().st_size)
        self.assertGreater(numbers["added_state_bytes"], 0)
        self.assertGreater(numbers["extra_output_bytes"], 0)

    def test_minicpm(self):
        fixture.original_at(self.folder, "language", "minicpm5_moe")
        draft = self.folder / "draft"
        fixture.write_drafter(draft, SMALL | dict(vocab_size=128), fixture.LANGUAGE)
        self.build(self.folder / "language", draft, 256)
        self.broken(moe_layer, "choose", exchange, "expert choices")
        self.broken(moe_layer, "with_dense", omit, "proof")
        self.check_file()
        replies = []
        for mode in ("off", "on"):
            rows, problem, _ = check_drafts.ask(self.new, "cpu", 1, mode)
            self.assertIsNone(problem)
            replies.append([row["tokens"] for row in rows])
        self.assertEqual(*replies)

    def test_qwen(self):
        self.look_ahead()

    def test_padded_look_ahead(self):
        self.look_ahead(5)

    def look_ahead(self, experts=None):
        kind = "qwen3_5_moe_text"
        data = kinds.tensors(kind)
        if experts:
            for name in data:
                if ".mlp.experts." in name or name.endswith(".mlp.gate.weight"):
                    data[name] = data[name][:experts]
        with mock.patch.object(kinds, "tensors", return_value=data):
            kinds.checkpoint(self.folder, kind=kind)
        if experts:
            config = self.folder / "config.json"
            config.write_text(json.dumps(json.loads(config.read_text()) | dict(num_experts=experts)))

        def sample(old, pieces=8, length=512):
            return np.arange(pieces * length).reshape(pieces, length) % old.config.vocab
        with mock.patch.object(small_table, "sample", sample):
            self.build(self.folder, self.folder, 128)
        self.broken(late.LateDrafted, "count", earlier, "proof")
        self.check_file()


class OtherRouters(unittest.TestCase):
    def test_sparse_and_dense_layers(self):
        from dataclasses import replace
        from fast import plain_experts
        from fast.hf_config import TYPES, to_config
        from fast.prove_drafts import prove_drafts, stand_ins
        from fast.prove import Weights
        from fast.read_hf import shapes
        from tests import test_drafted
        from tests.original_settings import BASE, OWN

        for kind in ("qwen3_moe", "qwen3_vl_moe_text", "ernie4_5_moe", "mixtral", "olmoe", "qwen2_moe", "lfm2_moe", "flint"):
            with self.subTest(kind=kind):
                settings = BASE | {"model_type": kind, "architectures": [TYPES[kind].name]} | OWN[kind]
                c = to_config({k: v for k, v in settings.items() if v is not None}, 128)
                c = replace(c, prefill_input="tokens", decode_input="tokens")
                draft = test_drafted.DFLASH if c.shared_layers else test_drafted.DSPARK
                draft = replace(draft, config=replace(draft.config, cache=c.cache, vocab=c.vocab))
                weights = Weights({name: (1, int(np.prod(size))) if len(size) == 1 or name.endswith(".filter") else size
                                   for name, size in shapes(c).items()})
                plain_experts.stand_ins(c, weights)
                graph = drafted.write_drafted(c, "max", (16,), draft, 3)
                prove_drafts(graph, c, draft, 3, stand_ins(weights, draft))

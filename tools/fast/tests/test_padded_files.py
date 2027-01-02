"""Consumers of routers whose stored width includes filling rows."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, draft_experts, drafted, plain_experts, prove_drafts, read_hf, read_lm, simulate, sixteen
from fast.container import Container, Source
from fast.errors import Differs, Refused
from fast.hf_config import TYPES, to_config
from fast.optional_torch import torch
from fast.prove import Weights
from tests import test_drafted
from tests.original_settings import BASE, OWN
from tests.plain_router import sample
from tests.router_files import checkpoint
from tests.test_original import Folder, run_model


def settings(kind, n):
    s = BASE | dict(model_type=kind, architectures=[TYPES[kind].name]) | OWN[kind]
    key = "num_local_experts" if kind == "mixtral" else "num_experts"
    return {k: v for k, v in s.items() if v is not None} | {key: n}


class Files(Folder):
    def build(self, n=5, k=2, *args):
        checkpoint(self.folder, *sample("qwen3_moe", num_experts=n, num_experts_per_tok=k))
        path = self.folder / "model.litertlm"
        code, log = run_model(self.folder, path, "--context", 256, "--bits", 4, "--threads", 1, *args)
        self.assertEqual(code, 0, log)
        return path

    def test_sixteen(self):
        box = Container(self.build())
        call = sixteen.decoder(box).signature("decode")
        with ThreadPoolExecutor(1) as pool:
            walk = sixteen.Walk(call, {"sample": [1, 2, 3]}, pool, box)
            softmax = next(o for o in call.graph.operators if o.kind == "SOFTMAX" and o.inputs[0].shape[-1] == 8)
            row = np.array([[-65504.]*5 + [-np.inf]*3], "f4")
            probabilities, = walk.compute(softmax, [row], 1)
            np.testing.assert_allclose(probabilities, [[.2]*5 + [0.]*3], atol=.0001)
            walk.run()
            self.assertNotIn("failure", walk.details)

            def filler(walk, op, inputs, weight):
                inputs[2][0].flat[0] = 5
                return experts(walk, op, inputs, weight)

            experts = sixteen.experts
            with patch.object(sixteen, "experts", filler), self.assertRaisesRegex(Refused, "expert indices"):
                sixteen.Walk(call, {"sample": [1, 2, 3]}, pool, box).run()

    def test_sixteen_rank(self):
        box = Container(self.build(9, 8, "--form", "experts.by_rank"))
        call = sixteen.decoder(box).signature("decode")
        with ThreadPoolExecutor(1) as pool:
            walk = sixteen.Walk(call, {"sample": [1, 2, 3]}, pool, box)
            walk.run()
            for report in walk.reports[1:]:
                self.assertNotIn("failure", report)

    @unittest.skipUnless(torch, "tune needs PyTorch")
    def test_tune(self):
        from fast import tune_model, tune_file

        old = read_lm.read(self.build())
        teacher = tune_model.Original(read_hf.read_model(self.folder, 256), "cpu")
        student = tune_model.Student(old, teacher)
        x = torch.ones(1, 1, old.config.hidden)
        self.assertTrue(torch.isfinite(student("1.moe")(x)).all())
        for bank in student.banks.values():
            self.assertEqual(len(bank.gain), 5)
            bank.gain.fill_(.25)
        changes = student.changes()
        path = self.folder / "tuned.litertlm"
        tune_file.write(path, old, changes, {})
        tune_file.verify(path, old, changes, {})
        for name in student.banks:
            data = changes[name + "_scales"][0]
            scales = np.frombuffer(data, "<f2").reshape(old.matrices[name + "_scales"].tensor.shape)
            self.assertTrue((scales[:, 5:] == 1).all())
            self.assertTrue((scales[:, :5] > old.matrices[name + "_scales"].tensor.values()[:, :5]).all())

    def draft(self, n):
        c = to_config(settings("qwen3_moe", n), 200)
        c = replace(c, prefill_input="tokens", decode_input="tokens")
        draft = test_drafted.DSPARK
        draft = replace(draft, config=replace(draft.config, cache=c.cache, vocab=c.vocab))
        weights = Weights({name: (1, int(np.prod(size))) if len(size) == 1 else size
                           for name, size in read_hf.shapes(c).items()})
        plain_experts.stand_ins(c, weights)
        graph = drafted.write_drafted(c, "max", (16,), draft, 3)
        return graph, replace(c, mixture=None), draft, 3, prove_drafts.stand_ins(weights, draft)

    def test_cache(self):
        prove_drafts.prove_drafts(*self.draft(197))

    def test_both_wrong(self):
        graph, c, _, _, weights = self.draft(5)

        def wrong(op, scores, count):
            shape = (*scores.shape[:-1], 2)
            return np.ones(shape), np.broadcast_to(np.array([5, 6], "i4"), shape)

        with patch.dict(simulate.COMPUTE, TOPK_V2=wrong), self.assertRaises(Differs):
            draft_experts.choices(prove_drafts.Model(Source(graph)), c, weights)

    def test_declarations(self):
        for kind in ("qwen3_moe", "qwen2_moe", "olmoe", "mixtral", "qwen3_next", "qwen3_5_moe_text"):
            s = settings(kind, 5)
            to_config(s)
            for key, value in dict(router_score_function="sigmoid", capacity_policy="drop",
                                   scoring_func="sigmoid", topk_method="group_limited_greedy").items():
                readers = (to_config, check_checkpoint.dimensions) if kind in check_checkpoint.KINDS else (to_config,)
                for read in readers:
                    with self.subTest(kind=kind, key=key, read=read), self.assertRaisesRegex(Refused, key):
                        read(s | {key: value}, 256)

    def test_normalization(self):
        with self.assertRaisesRegex(Refused, "norm_topk_prob"):
            to_config(settings("qwen3_5_moe_text", 5) | dict(norm_topk_prob=False))

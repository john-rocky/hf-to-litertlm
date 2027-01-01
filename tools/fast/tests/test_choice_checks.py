"""Read back both switches and change one thing at a time in a finished graph."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import read_hf
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.check_weights import compare_weights
from fast.plans import plan_for
from tests import test_expert_weights as weights
from tests.test_expert_checks import graph_lines
from tests.test_original import Folder, run_model

N, K = 16, 8


def change(file, fault):
    g = file.decoder
    sub = g.subgraph("decode")
    routers = [t for t in sub.tensors if t.name.endswith(b".expert_router")]
    if fault in ("router", "gate"):
        file.bytes = file.bytes.copy()
        rows = [g.stored(t).reshape(N + 4, -1) for t in routers]
        if fault == "router":
            rows[0][[0, 1]] = rows[0][[1, 0]]
        else:
            rows[0][N] = rows[1][N]
        for name in g.signatures:
            matrices = [t for t in g.subgraph(name).tensors if t.name.endswith(b".expert_router")]
            if matrices:
                scales = matrices[0].quantization.scale.copy()
                if fault == "router":
                    scales[[0, 1]] = scales[[1, 0]]
                else:
                    scales[N] = routers[1].quantization.scale[N]
                matrices[0].quantization.scale = scales
        return

    def replace(t):
        buffer = g.model.buffers[t.buffer]
        buffer.data = buffer.data.copy()
        return g.constant(t).reshape(t.shape)

    if fault == "gate index":
        gate = next(o for o in sub.operators if g.name(o) == "SLICE" and tuple(sub.tensors[o.outputs[0]].shape) == (1, 1, 1)
                    and g.constant(sub.tensors[o.inputs[1]])[-1] == N)
        replace(sub.tensors[gate.inputs[1]])[2] += 1
    elif fault == "numbers":
        # Swap two indices after the scores have already been gathered.
        moe = next(o for o in sub.operators if g.name(o) == "CUSTOM" and g.model.operatorCodes[o.opcodeIndex].customCode == b"moe")
        gather = deepcopy(next(o for o in sub.operators if g.name(o) == "GATHER" and o.builtinOptions.axis == 2))
        ids = moe.inputs[2]
        order = deepcopy(sub.tensors[gather.inputs[1]])
        order.buffer = len(g.model.buffers)
        buffer = deepcopy(g.model.buffers[1])
        buffer.data = np.array([1, 0, *range(2, K)], "i4").view("u1")
        g.model.buffers.append(buffer)
        gather.inputs = np.array([ids, len(sub.tensors)], "i4")
        sub.tensors.extend([order, deepcopy(sub.tensors[ids])])
        gather.outputs = np.array([len(sub.tensors) - 1], "i4")
        moe.inputs = moe.inputs.copy()
        moe.inputs[2] = gather.outputs[0]
        sub.operators.insert(sub.operators.index(moe), gather)
    else:
        width = N + 4 if fault == "sign" else K
        values = replace(next(t for t in sub.tensors if t.buffer and tuple(t.shape) == (1, N + 4, 1, width)))
        if fault == "sign":
            values[0, 1, 0, 2] *= -1
        elif fault == "place":
            values[0, 2, 0, 1] += 1
        else:
            values[0, N + 1, 0, 0] = 0


class Checks(Folder):
    def setUp(self):
        super().setUp()
        with patch.object(weights, "N", N), patch.object(weights, "K", K):
            weights.checkpoint(self.folder, f=32, s=32)

    def make(self, tag, *switches):
        path = self.folder / (tag + ".litertlm")
        args = [x for name in switches for x in ("--form", name)]
        code, text = run_model(self.folder, path, "--threads", 1, "--bits", 4, "--context", 128, *args)
        self.assertEqual(code, 0, text)
        return path

    def test_faults(self):
        path = self.make("both", "experts.by_rank", "router.with_gate")
        author = read_hf.read_model(self.folder, 128)
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)
        for name, line in graph_lines(path, author):
            self.assertTrue(line.passed, (name, line.sentence))
        for fault in ("router", "gate", "sign", "place", "padding", "gate index", "numbers"):
            with self.subTest(fault=fault):
                file = File(path)
                change(file, fault)
                line = compare_with_original(file, self.folder, 1)
                print(fault, line.sentence)
                self.assertFalse(line.passed)

    def test_corrected_scores(self):
        from tests.choice_model import config, write

        c = config()
        c = replace(c, mixture=replace(c.mixture, shares="sigmoid", bias=True, total=2.5))
        write(self.folder, c, {"biased.litertlm": ["router.with_gate"]})
        old = self.folder / "biased.litertlm"
        plan = plan_for(str(old), ["experts.by_rank"])
        path = self.folder / "rank.litertlm"
        plan.write(path)
        self.assertTrue(plan.compare(path)["same"])
        check = compare_weights(File(old), File(path), 1)
        self.assertTrue(check.passed, check.sentence)

    def test_file(self):
        old = self.make("dense", "experts.with_dense", "router.with_gate")
        plan = plan_for(str(old), ["experts.by_rank"])
        path = self.folder / "rank.litertlm"
        plan.write(path)
        self.assertTrue(plan.compare(path)["same"])
        check = compare_weights(File(old), File(path), 1)
        self.assertTrue(check.passed, check.sentence)
        look = plan_for(str(path), preview=True)
        self.assertEqual(look.report()["experts"]["forms"], ["experts.by_rank", "router.with_gate"])


class Text(Folder):
    def test_rounding(self):
        from fast import check_original, metadata, model
        from tests import test_dense_checks as dense

        path = self.folder / "text.litertlm"
        original = dense.write_original

        def checkpoint(*args, **kwargs):
            return original(*args, **kwargs, num_experts_per_tok=K)

        with patch.object(dense, "write_original", checkpoint):
            author = dense.checkpoint(self.folder, 2)
        with patch.object(model, "text_pieces", return_value=dense.sample()):
            code, text = run_model(self.folder, path, "--threads", 1, "--bits", 4, "--scales", 32, "--context", dense.CONTEXT,
                                   "--rounding", "text", "--form", "experts.by_rank", "--form", "router.with_gate", "--form", "experts.with_dense")
        self.assertEqual(code, 0, text)
        chat = metadata.describe(self.folder, author.config)[2]
        lines = dict(check_original.checks(path, chat, author, 1, True))
        self.assertIn("products", lines)
        for name, line in lines.items():
            self.assertTrue(line.passed, (name, line.sentence))

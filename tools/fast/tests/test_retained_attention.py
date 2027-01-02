"""A discarded tail must not set the error scale for the retained values."""
from types import SimpleNamespace
import unittest

import numpy as np

from fast.check_limits import Limits, compare_limits
from fast.check_short import _record


class Retained(unittest.TestCase):
    def test_another_low_score(self):
        program = SimpleNamespace(attentions={})
        old, new = Limits(None, program), Limits(None, program)
        kernels = [(("Metal", -9000., True), "prompt")]
        _record(old, kernels, 0, np.array([-11000., 0.]))
        _record(new, kernels, 0, np.array([-11000., -9500.]))
        _record(new, kernels, 1, np.array([-11000., 0.]))
        line = compare_limits(old, new)
        self.assertFalse(line.passed)
        self.assertEqual({(f["layer"], f["token"]) for f in line.details["faults"]}, {(0, 1), (1, 0)})

    def test_tail(self):
        def step(name, inputs, out):
            return SimpleNamespace(name=name, inputs=inputs, outputs=[out])

        op = step("odml.sdpa_transposed", [0, 1, 2, 3], 4)
        ops = [op, step("RESHAPE", [4], 5), step("RESHAPE", [5], 6), step("SLICE", [6, 7, 8], 9)]
        shapes = [[1, 1, 1, 2]] * 5 + [[1, 2], [1, 1, 1, 2], [4], [4], [1, 1, 1, 1]]
        tensors = [SimpleNamespace(shape=s) for s in shapes]
        tensors[7].data, tensors[8].data = np.zeros(4, "i4"), np.ones(4, "i4")
        graph = SimpleNamespace(name=lambda s: s.name, constant=lambda t: t.data, stored=lambda t: t.data)
        sub = SimpleNamespace(operators=ops, tensors=tensors)
        program = SimpleNamespace(graph=graph, sub=sub, signature="decode", attentions={0: [(op, False)]}, outputs={"kv_cache_k_0": 1, "result": 9})
        question = SimpleNamespace(start=0, count=1, program=program)
        for kept, fault in ((1., True), (0., False)):
            q = np.array([[[[-10000., 0.]]]])
            k = np.array([[[[1., 100000.]]]])
            v = np.array([[[[kept], [100000.]]]])
            limits = Limits(lambda pos: ("ordinary", 0), program)
            limits.look(question, op, False, [q, k, v, np.ones((1, 1, 1, 1), "?")], SimpleNamespace(map=map))
            self.assertEqual(bool(limits.faults), fault)
        # A constant suffix contributes no difference but would dilute the error.
        question.count = 2
        k = np.array([[[[1., 100000.], [1., 100000.]]]])
        v = np.array([[[[1., 0.], [100000., 100000.]]]])
        mask = np.array([[[[True, False]]]])
        limits = Limits(lambda pos: ("ordinary", 0), program)
        limits.decode = {("prompt", -10000., False)}
        limits.look(question, op, False, [q, k, v, mask], SimpleNamespace(map=map))
        self.assertTrue(limits.faults)

        # The unused slice cannot hide an error on the full path.
        ops.append(step("FULLY_CONNECTED", [5], 10))
        tensors.append(SimpleNamespace(shape=[1, 1]))
        question.count = 1
        k = np.array([[[[1., 0.]]]])
        v = np.array([[[[0.], [1.]]]])
        # A dead full-width reader does not change the retained projection.
        limits = Limits(lambda pos: ("ordinary", 0), program)
        limits.look(question, op, False, [q, k, v, np.ones((1, 1, 1, 1), "?")], SimpleNamespace(map=map))
        self.assertFalse(limits.faults)
        for both in (False, True):
            program.outputs["result"] = 10
            if both:
                program.outputs["part"] = 9
            limits = Limits(lambda pos: ("ordinary", 0), program)
            limits.look(question, op, False, [q, k, v, np.ones((1, 1, 1, 1), "?")], SimpleNamespace(map=map))
            self.assertEqual(next(iter(limits.faults.values()))["difference"], 1.)
            limits.reads = lambda pos: ("ordinary", 1)
            limits.look(question, op, False, [q, k, v, np.ones((1, 1, 1, 1), "?")], SimpleNamespace(map=map))
            self.assertEqual({f["token"] for f in limits.faults.values()}, {0, 1})

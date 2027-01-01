"""Measure the dense score before the router takes the saved input."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fast.check_file import File
from fast.check_logits import Comparison, Question, _multiply
from fast.check_model import ReferenceBranches
from fast.check_run import Program
from tests import choice_model
from tests.test_gate_paths import packed
from tests.test_original import Folder


class Scores(Folder):
    def test_row(self):
        path = self.folder / "joined.litertlm"
        choice_model.write(self.folder, choice_model.config(), {path.name: ["router.with_gate"]})
        self.assertIn("dense gate score", self.changed_row(path))

    def test_packed_row(self):
        path = self.folder / "packed.litertlm"
        packed(self.folder, {path.name: ["experts.with_dense", "router.with_gate"]})
        self.changed_row(path)

    def changed_row(self, path):
        check = Comparison(File(path), File(path), 1)
        program = check.programs[check.new]["decode"]
        matrix = next(p.matrix for group in program.products.values() for p in group if p.router == 0)
        matrix.scales = matrix.scales.copy()
        matrix.scales[-4] *= 1.01
        line, _ = check.run()
        self.assertFalse(line.passed)
        self.assertGreater(max(q.gaps.get("gate_0", 0) for q in check.questions), .005)
        return line.sentence

    def test_input(self):
        self.trial(True, [16384, -16384], [1, 1 - 2**-21], False)

    def test_cancellation(self):
        self.trial(False, [1, -1, 2**-24], [1, 1, 1], True)
        self.trial(False, [1, -1, .01], [1, 1, 1], False)

    def trial(self, joined, weights, values, right):
        path = self.folder / f"scores-{right}.litertlm"
        packed(self.folder, {path.name: ["experts.with_dense"] + ["router.with_gate"] * joined})
        program = Program(File(path).decoder, "decode")
        group = next(group for group in program.products.values() if any(p.router == 0 for p in group))
        router = next(p for p in group if p.router == 0)
        gate = router if joined else next(p for p in group if p.packed_gate)
        m = gate.matrix
        row = m.rows - 4 if joined else 0
        m.codes = m.codes.copy()
        m.codes[row] = 0
        if joined:
            m.codes.view("i1")[row, :2] = [1, -1]
            m.scales = m.scales.copy()
            m.scales[row] = weights[0]
        else:
            m.codes.view("f4")[row, :len(weights)] = weights
        q = Question(program, 0)
        x = np.zeros((1, 1, m.columns), "f4")
        x[0, 0, :len(values)] = 1
        with ReferenceBranches(1) as branches, ThreadPoolExecutor(1) as pool:
            # Add the small product first so the saved sum rounds to zero.
            small = np.float32(0 if joined else 2**-24)
            old = (np.float32(1) + small) - np.float32(1)
            branches.remember(0, x[0], x[0], np.array([[old]], "f4"))
            branches.writing = False
            x[0, 0, :len(values)] = values
            score = (x @ m.floats(row, row + 1).T).item()
            # Libraries add in different orders, so 2**-24 can be lost here.
            self.assertAlmostEqual(score, .0078125 if joined else weights[2], places=6)
            q.values[router.source] = q.values[gate.source] = x
            _multiply([(q, p) for p in ([router] if joined else [gate, router])], pool, None, branches)
        self.assertLess(q.gaps["router_0"], 1e-6)
        self.assertEqual(q.gaps["gate_0"] < 1e-6, right, q.gaps)

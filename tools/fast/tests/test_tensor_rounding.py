"""Text rounding on tensors: several matrices with sums of their own at once, beside one after the other and beside the numpy path."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast import by_inputs

READY = importlib.util.find_spec("torch")
if READY:
    import torch
    from fast import tensor_rounding


@unittest.skipUnless(READY, "needs PyTorch")
class Together(unittest.TestCase):
    def test_together(self):
        make = np.random.default_rng(5)
        sums, matrices = [], []
        for n in range(3):
            x = (make.standard_normal((300, 24)) @ make.standard_normal((24, 64)) + .3 * make.standard_normal((300, 64))).astype("f4")
            sums.append(x.T @ x)
            matrices.append((make.standard_normal((40, 64)) * make.uniform(.2, 2, 64)).astype("f4"))
        for block, half in ((0, False), (0, True), (32, True), (16, False)):
            with self.subTest(block=block, half=half):
                h, w = torch.tensor(np.stack(sums)), torch.tensor(np.stack(matrices))
                inputs = tensor_rounding.Inputs(h, block, .1, half=half)
                codes, scales = tensor_rounding.packed(w, inputs, "all")
                self.assertEqual((codes.shape, scales.shape), ((3, 40, 32), (3, 40, 64 // (block or 64))))
                for i in range(3):
                    one, size = tensor_rounding.packed(w[i], tensor_rounding.Inputs(h[i], block, .1, half=half), "one")
                    reference = by_inputs.Inputs(sums[i].copy(), block, .1, half=half)
                    losses = []
                    for q, s in ((codes[i], scales[i]), (one, size), (None, None)):
                        if q is None:
                            q, s = by_inputs.round_rows(matrices[i], reference)
                        else:
                            q = np.stack((((q << 4).view("i1") >> 4), q.view("i1") >> 4), -1).reshape(40, 64)
                        d = (q.reshape(40, s.shape[1], -1) * s.astype("f4")[:, :, None]).reshape(40, 64) - matrices[i]
                        losses.append(np.square(d[:, reference.order] @ reference.root, dtype="f8").sum())
                    self.assertLess(max(losses) / min(losses), 1.001)


if __name__ == "__main__":
    unittest.main(verbosity=2)

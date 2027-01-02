"""The size of a Mamba step, down to the smallest ones of published models."""

import unittest

import numpy as np

from fast import mamba_step
from fast.graph import OP, Model


class SmallSteps(unittest.TestCase):
    def test_every_size(self):
        """A published model holds steps of 1e-7. log(exp(x) + 1) in 32 bits has lost them."""
        from ai_edge_litert.interpreter import Interpreter

        x = np.concatenate([np.linspace(-18, 20, 4001), [-30., 0., 60., 100.]]).astype("f4")[None]
        model = Model()
        g = model.graph("step")
        a = g.tensor(x.shape)
        model.signature(g, {"x": a}, {"y": mamba_step.small_step(g, a)})
        y = Interpreter(model_content=model.serialize(), num_threads=1).get_signature_runner("step")(x=x)["y"].astype("f8")
        exact = np.logaddexp(0, x.astype("f8"))
        self.assertLess(np.abs(y / exact - 1).max(), 2e-6)
        before = np.log(np.exp(np.minimum(x, 80)) + np.float32(1)).astype("f8")
        self.assertGreater(np.abs(before / exact - 1).max(), .1)

    def test_the_plain_computation(self):
        x = np.linspace(-18, 60, 999)
        exact = np.logaddexp(0, x)
        np.testing.assert_array_equal(mamba_step.steps(np, x, False), exact)
        found = mamba_step.steps(np, x, True)
        self.assertLess(np.abs(found / exact - 1).max(), 2e-7)
        self.assertGreater(np.abs(found / exact - 1).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()

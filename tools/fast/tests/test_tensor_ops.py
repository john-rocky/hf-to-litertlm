"""The recurrences that a device solves in runs of tokens, beside the same ones token by token."""
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
READY = importlib.util.find_spec("torch")
if READY:
    import torch
    from fast import tensor_ops


@unittest.skipUnless(READY, "needs PyTorch")
class Recurrences(unittest.TestCase):
    def setUp(self):
        self.make = torch.Generator().manual_seed(4)

    def random(self, *shape, low=None, high=None):
        x = torch.randn(shape, generator=self.make, dtype=torch.float64)
        return x if low is None else low + (high - low) * torch.sigmoid(x)

    def test_delta_writes(self):
        for front, t, heads, writes, d, m in (((), 71, 2, 1, 16, 8), ((3,), 40, 4, 3, 8, 6), ((2,), 1, 2, 3, 8, 4)):
            k, q = (x / x.norm(dim=-1, keepdim=True) for x in (self.random(*front, t, heads, writes, d), self.random(*front, t, heads, d)))
            v, take = self.random(*front, t, heads, writes, m), self.random(*front, t, heads, writes, low=0, high=1)
            keep, state = self.random(*front, t, heads, low=.5, high=1), self.random(*front, heads, d, m)
            ends = {t - 1, t, t // 3}
            inputs = [x.requires_grad_() for x in (k, q, v, take, keep, state)]
            y, saved = tensor_ops.scan(*inputs, ends)
            slopes = torch.autograd.grad((y.sin().sum() + saved[t].cos().sum()), inputs)
            with mock.patch.object(tensor_ops, "RUN", 1):
                one, states = tensor_ops.scan(*inputs, ends)
            state, plain = state.detach(), []
            for i in range(t):
                state = state * keep[..., i, :, None, None]
                for j in range(writes):
                    key = k[..., i, :, j, :]
                    state = state + key[..., None] * ((v[..., i, :, j, :] - (key[..., None, :] @ state)[..., 0, :]) * take[..., i, :, j, None])[..., None, :]
                plain.append((q[..., i, :, None, :] @ state)[..., 0, :])
                if i + 1 in ends:
                    self.assertTrue(torch.allclose(state, saved[i + 1], atol=1e-10))
                    self.assertTrue(torch.allclose(state, states[i + 1], atol=1e-10))
            for found in y, one:
                self.assertTrue(torch.allclose(torch.stack(plain, -3), found, atol=1e-10))
            wanted = torch.autograd.grad((torch.stack(plain, -3).sin().sum() + state.cos().sum()), inputs[:5])
            for x, z in zip(wanted, slopes):
                self.assertTrue(torch.allclose(x, z, atol=1e-8))

    def test_state_space(self):
        for front, t in ((), 70), ((2,), 33), ((), 1):
            step, rate = self.random(*front, t, 3, low=0, high=2), -self.random(3, low=.1, high=1)
            u, b, query = self.random(*front, t, 3, 5), self.random(*front, t, 3, 4), self.random(*front, t, 3, 4)
            state, plain = self.random(*front, 3, 4, 5), []
            y, saved = tensor_ops.selective(step, rate, u, b, query, state, {t - 1, t})
            for i in range(t):
                state = torch.exp(step[..., i, :] * rate)[..., None, None] * state + b[..., i, :, :, None] * (step[..., i, :, None] * u[..., i, :, :])[..., None, :]
                plain.append(torch.einsum("...hsd,...hs->...hd", state, query[..., i, :, :]))
            self.assertTrue(torch.allclose(torch.stack(plain, -3), y, atol=1e-10))
            self.assertTrue(torch.allclose(state, saved[t], atol=1e-10))

    def test_nothing_kept(self):
        """A gate that forgets everything has no logarithm."""
        k = q = v = torch.ones(5, 1, 1, 4, dtype=torch.float32)
        y, saved = tensor_ops.scan(k, q[:, :, 0], v, torch.ones(5, 1, 1), torch.zeros(5, 1), torch.ones(1, 4, 4), {4, 5})
        self.assertTrue(torch.isfinite(y).all() and torch.isfinite(saved[5]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)

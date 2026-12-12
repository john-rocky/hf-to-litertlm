"""Aurora2 int4 route, expert layout and state on session restart."""
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import remote_code


class Aurora2Int4(unittest.TestCase):
    def test_pinned_routes(self):
        for source in (remote_code.AURORA2_BASE, remote_code.AURORA2_QAT):
            self.assertIn("int4", remote_code.aurora2_recipe(source).recipes)
        for source in (remote_code.AURORA2_SFT, remote_code.AURORA2_QAT + "0"):
            self.assertNotIn("int4", remote_code.aurora2_recipe(source).recipes)
        self.assertNotIn("int4", remote_code.RECIPES["aurora2.5"].recipes)

    def test_fused_experts(self):
        from aurora2_work.int4 import FusedExperts

        rng = torch.Generator().manual_seed(37)
        gu = torch.randn(4, 64, 16, generator=rng)
        down = torch.randn(4, 16, 32, generator=rng)
        x = torch.randn(4, 16, generator=rng)
        ids = torch.tensor([[2], [0], [3], [2]], dtype=torch.int32)
        weights = torch.tensor([[.7], [.3], [.9], [.2]])
        expected = []
        for row, expert, score in zip(x, ids.flatten(), weights, strict=True):
            gate, up = F.linear(row, gu[expert]).chunk(2)
            expected.append(F.linear(F.silu(gate) * up, down[expert]) * score)
        torch.testing.assert_close(FusedExperts(gu, down)(x, weights, ids),
                                   torch.stack(expected), atol=3e-5, rtol=1e-5)

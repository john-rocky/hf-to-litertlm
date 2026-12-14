"""Granite's sequential experts use the same masks with native TOPK_V2 IDs."""
import sys
import unittest
from pathlib import Path

import torch
from transformers import GraniteMoeConfig
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeTopKRouter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert import granite_int32_router


class GraniteRouter(unittest.TestCase):
    @torch.no_grad()
    def test_indices_weights_and_logits(self):
        config = GraniteMoeConfig(hidden_size=4, num_local_experts=4, num_experts_per_tok=2)
        router = GraniteMoeTopKRouter(config)
        router.weight.copy_(torch.eye(4))
        stock = GraniteMoeTopKRouter.forward
        for tokens in (torch.zeros(1, 4), torch.eye(4), torch.tensor([[-2., -1., 1., 2.]])):
            ref_ids, ref_weights, ref_logits = router(tokens)
            with granite_int32_router(config.to_dict()):
                ids, weights, logits = router(tokens)
            self.assertIs(GraniteMoeTopKRouter.forward, stock)
            self.assertEqual(ids.dtype, torch.int32)
            self.assertTrue(torch.equal(ids.long(), ref_ids))
            self.assertTrue(torch.equal(weights, ref_weights))
            self.assertTrue(torch.equal(logits, ref_logits))

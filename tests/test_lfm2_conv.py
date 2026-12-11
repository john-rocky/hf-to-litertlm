"""LFM2 padded prefill and reused Session state agree with a clean, unpadded sequence."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from litert_torch.generative.export_hf.model_ext.lfm2.short_conv import Lfm2ShortConv
from transformers import Lfm2Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert import stock_lfm2_conv


class StockLfm2Conv(unittest.TestCase):
    @torch.no_grad()
    def test_new_sequence_then_padded_continuation_and_decode(self):
        config = Lfm2Config(hidden_size=8, num_hidden_layers=1, layer_types=["conv"], conv_L_cache=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            layer = Lfm2ShortConv(config, 0)
            tokens = torch.randn(1, 6, 8)
        state = torch.zeros(1, 8, 2)
        cache = SimpleNamespace(layers=[SimpleNamespace(conv_states=state)])
        expected = layer(tokens, cache, torch.arange(6))
        expected_state = cache.layers[0].conv_states

        # A previous session has left nonzero history; padded slots contain ordinary tokens.
        cache.layers[0].conv_states = torch.ones_like(state)
        with stock_lfm2_conv({"model_type": "lfm2"}):
            for start, end in ((0, 2), (2, 5), (5, 6)):
                x = tokens[:, start:end]
                positions = torch.arange(start, end)
                if end - start > 1:
                    x = torch.cat((x, torch.ones(1, 4, 8)), dim=1)
                    positions = torch.cat((positions, torch.zeros(4, dtype=torch.long)))
                actual = layer(x, cache, positions, valid_mask=torch.ones_like(positions, dtype=torch.bool))
                torch.testing.assert_close(actual[:, :end - start], expected[:, start:end])
        torch.testing.assert_close(cache.layers[0].conv_states, expected_state)

    def test_other_families_keep_their_forward(self):
        original = Lfm2ShortConv.forward
        with stock_lfm2_conv({"model_type": "llama"}):
            self.assertIs(Lfm2ShortConv.forward, original)

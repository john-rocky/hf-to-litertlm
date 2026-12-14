"""Raon's first prefill ignores both RDA banks and later tokens carry them."""
import unittest

import torch

from raon_work.raon_ext import CHUNK, RaonStatic


class RaonStateTest(unittest.TestCase):
    @torch.no_grad()
    def setUp(self):
        cfg = dict(hidden_size=4, num_hidden_layers=1, vocab_size=32, raon_mhc_streams=2,
                   per_layer_embedding_dim=4, intermediate_size=8, rms_norm_eps=1e-6,
                   rda_decay_rank=2, rda_config=dict(rda_layers=[1], num_heads=1, head_dim=4,
                                                     gate_lower_bound=-1.0))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = RaonStatic(cfg, [CHUNK])
            model.layers[0].mixer.conv_w.normal_()
        self.model = model

    @torch.no_grad()
    def test_padded_prefill_then_continuation_and_decode(self):
        model = self.model
        ids = torch.tensor([[3, 5, 7, 9, 11]])
        clean = {k: torch.zeros(shape) for k, shape in model.state_shapes(CHUNK).items()}
        # Use the single-token recurrence from zero as an independent reference.
        expected = []
        state = clean
        for pos in range(ids.size(1)):
            out = model.run(ids[:, pos:pos+1], torch.tensor([pos]), None, state, decode=True)
            state = out["kv_cache"]
            expected.append((state, out["logits"]))
        for bank in clean:
            with self.subTest(bank=bank):
                state = dict(clean)
                state[bank] = torch.ones_like(state[bank])
                for start, end, decode in ((0, 2, False), (2, 4, False), (4, 5, True)):
                    pad = 0 if decode else CHUNK - (end - start)
                    tokens = torch.nn.functional.pad(ids[:, start:end], (0, pad), value=23)
                    pos = torch.nn.functional.pad(torch.arange(start, end), (0, pad))
                    out = model.run(tokens, pos, None, state, decode=decode, all_logits=True)
                    state = out["kv_cache"]
                    for name, value in state.items():
                        torch.testing.assert_close(value, expected[end-1][0][name])
                    logits = torch.cat([row[1] for row in expected[start:end]], dim=1)
                    torch.testing.assert_close(out["logits"][:, :end-start], logits)

    @torch.no_grad()
    def test_one_token_session_starts_in_decode(self):
        token = torch.tensor([[3]], dtype=torch.int32)
        pos = torch.tensor([0], dtype=torch.int32)
        clean = {k: torch.zeros(shape) for k, shape in self.model.state_shapes(CHUNK).items()}
        fresh = self.model.run(token, pos, None, clean, decode=True)
        for bank in clean:
            with self.subTest(bank=bank):
                dirty = dict(clean)
                dirty[bank] = torch.ones_like(clean[bank])
                reused = self.model.run(token, pos, None, dirty, decode=True)
                for name, expected in fresh["kv_cache"].items():
                    torch.testing.assert_close(reused["kv_cache"][name], expected)
                torch.testing.assert_close(reused["logits"], fresh["logits"])

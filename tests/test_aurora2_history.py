"""Aurora2 starts clean at position zero and carries only real tokens between calls."""
import unittest

import torch

from aurora2_work.aurora2_model import Aurora2


def make_model(gpu):
    cfg = dict(d_model=4, n_layers=0, n_heads=1, n_kv_heads=1, ffn_dim=4, ffn_shared_dim=4,
               head_dim=4, rms_norm_eps=1e-6, logit_softcap=30., rope_theta=10000, vocab_size=32,
               ngram_sizes=[2, 3, 4], ngram_buckets=16384, ngram_dim=4, ngram_seed=1337)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Aurora2(cfg, quantized=False, gpu=gpu)
        for param in model.parameters():
            param.normal_()
        if gpu:
            model.prepare_gpu()
            model.register_buffer("scaled_head", model.tok_emb.weight / cfg["logit_softcap"])
    return model


def dirty_history(clean):
    history = torch.full_like(clean, 23.)
    history.flatten()[:3] = torch.tensor([13., 17., 19.])
    return history


class Aurora2HistoryTest(unittest.TestCase):
    @torch.no_grad()
    def test_new_session_then_continuation_and_decode(self):
        tokens = torch.tensor([[3, 5, 7, 9, 11]], dtype=torch.int32)
        positions = torch.arange(5, dtype=torch.int32)
        for gpu in (False, True):
            with self.subTest(gpu=gpu):
                model = make_model(gpu)
                clean = torch.zeros(model.state_shapes(5)["history"])
                expected = model.embedding(tokens, positions, {"history": clean}, {})
                cache = {"history": dirty_history(clean)}
                for start, end, pad in ((0, 2, 2), (2, 4, 2), (4, 5, 0)):
                    ids = torch.nn.functional.pad(tokens[:, start:end], (0, pad), value=23)
                    pos = torch.nn.functional.pad(positions[start:end], (0, pad))
                    state = {}
                    result = model.embedding(ids, pos, cache, state)
                    torch.testing.assert_close(result[:end-start], expected[start:end])
                    history = torch.cat((clean.flatten()[:3], tokens[0, :end]))[-3:]
                    torch.testing.assert_close(state["history"].flatten()[:3], history)
                    cache = state

    @torch.no_grad()
    def test_one_token_session_starts_in_decode(self):
        token = torch.tensor([[3]], dtype=torch.int32)
        pos = torch.tensor([0], dtype=torch.int32)
        for gpu in (False, True):
            with self.subTest(gpu=gpu):
                model = make_model(gpu)
                clean = torch.zeros(model.state_shapes(1)["history"])
                fresh = model.run(token, pos, None, {"history": clean}, logits=True)
                dirty = dirty_history(clean)
                reused = model.run(token, pos, None, {"history": dirty}, logits=True)
                torch.testing.assert_close(reused["logits"], fresh["logits"])
                expected = dirty.clone()
                expected.flatten()[:3] = torch.tensor([0., 0., 3.])
                torch.testing.assert_close(reused["kv_cache"]["history"], expected)

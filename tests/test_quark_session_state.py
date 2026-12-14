"""A Quark call that starts at position zero ignores convolution rows left by an earlier session."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quark_work"))
import quark_model

CACHE = 16
CFG = dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
           layer_types=["hybrid_sliding", "full_attention"], num_attention_heads=4, head_dim=4,
           num_key_value_heads=2, num_local_key_value_heads=4, rms_norm_eps=1e-6, conv_kernel_size=4,
           sliding_window=8, rope_theta_local=10000.0, rope_theta_global=500000.0)


def build():
    torch.manual_seed(0)
    model = quark_model.Quark(CFG)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    model.register_buffer("local_rope", quark_model.rotary_table(CFG, True, CACHE), persistent=False)
    model.register_buffer("global_rope", quark_model.rotary_table(CFG, False, CACHE), persistent=False)
    return model.eval().requires_grad_(False)


def states(model, dirty):
    out = {name: torch.zeros(shape) for name, shape in model.state_shapes(CACHE).items()}
    if dirty:
        torch.manual_seed(1)
        for name in out:
            if name.startswith("conv_"):
                out[name] = torch.randn(out[name].shape)
    return out


def call(model, positions, state):
    pos = torch.tensor(positions, dtype=torch.int32)
    tokens = (torch.arange(len(positions), dtype=torch.int32) + 3)[None]
    mask = torch.zeros(1, 1, len(positions), CACHE)
    out = model.run(tokens, pos, mask, state, True)
    return out["logits"], out["kv_cache"]


class QuarkSessionState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build()

    def assert_same(self, positions, same):
        clean_logits, clean_state = call(self.model, positions, states(self.model, False))
        dirty_logits, dirty_state = call(self.model, positions, states(self.model, True))
        conv = [name for name in clean_state if name.startswith("conv_")]
        self.assertTrue(conv)
        equal = torch.equal(clean_logits, dirty_logits) and all(
            torch.equal(clean_state[name], dirty_state[name]) for name in conv)
        self.assertEqual(equal, same, positions)

    def test_start_of_session_ignores_old_rows(self):
        # A full first chunk, two padded first chunks, and a one-token opening that enters decode directly.
        for positions in ([0, 1, 2, 3], [0, 1, 0, 0], [0, 0, 0, 0], [0]):
            with self.subTest(positions=positions):
                self.assert_same(positions, True)

    def test_later_calls_keep_the_rows(self):
        # A continuation chunk, a padded continuation chunk whose tail is zero, and a decode step.
        for positions in ([4, 5, 6, 7], [4, 5, 0, 0], [1], [9]):
            with self.subTest(positions=positions):
                self.assert_same(positions, False)


if __name__ == "__main__":
    unittest.main()

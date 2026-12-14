"""An Olala call that starts at position zero ignores recurrent state left by an earlier session."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "olala_work"))
import olala_model

CACHE = 16
CFG = dict(vocab_size=32, hidden_size=16, layers_config=["M", "V", "M"], norm_epsilon=1e-6,
           mamba_headdim=4, mamba_d_state=8, mamba_mimo_dim=2,
           num_attention_heads=4, num_signal_heads_diff=2, head_dim=4, tpa_rank=2, softcap_attn=50.0, slw_wsize=8,
           moe_num_routed_experts=4, moe_routed_input_dim=4, moe_routed_intermediate_size=8,
           moe_num_active_experts=2, moe_routed_scaling_factor=1.0, moe_shared_intermediate_size=16)
RECURRENT = ("angle_", "ssm_", "prev_k_", "prev_v_", "raw_k_", "raw_v_")


def build():
    torch.manual_seed(0)
    model = olala_model.Olala(CFG, quantized=False)
    for tensor in list(model.parameters()) + list(model.buffers()):
        torch.nn.init.normal_(tensor, std=0.3)
    return model.eval().requires_grad_(False)


def states(model, dirty):
    out = {name: torch.zeros(shape) for name, shape in model.state_shapes(CACHE).items()}
    if dirty:
        torch.manual_seed(1)
        for name in out:
            if name.startswith(RECURRENT):
                out[name] = torch.randn(out[name].shape)
    return out


def call(model, positions, state):
    pos = torch.tensor(positions, dtype=torch.int32)
    tokens = (torch.arange(len(positions), dtype=torch.int32) + 3)[None]
    mask = torch.zeros(1, 1, len(positions), CACHE)
    out = model.run(tokens, pos, mask, state, True)
    return out["logits"], out["kv_cache"]


class OlalaSessionState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build()

    def same(self, positions):
        clean_logits, clean_state = call(self.model, positions, states(self.model, False))
        dirty_logits, dirty_state = call(self.model, positions, states(self.model, True))
        self.assertTrue(torch.isfinite(clean_logits).all() and torch.isfinite(dirty_logits).all())
        names = [name for name in clean_state if name.startswith(RECURRENT)]
        self.assertTrue(any(name.startswith("ssm_") for name in names))
        return torch.equal(clean_logits, dirty_logits) and all(
            torch.equal(clean_state[name], dirty_state[name]) for name in names)

    def test_start_of_session_ignores_old_state(self):
        # A full first chunk, a padded first chunk, and a one-token opening that enters decode directly.
        for positions in ([0, 1, 2, 3], [0, 1, 0, 0], [0]):
            with self.subTest(positions=positions):
                self.assertTrue(self.same(positions))

    def test_later_calls_keep_the_state(self):
        # A continuation chunk, a padded continuation chunk whose tail is zero, and a decode step.
        for positions in ([4, 5, 6, 7], [4, 5, 0, 0], [1], [9]):
            with self.subTest(positions=positions):
                self.assertFalse(self.same(positions))


if __name__ == "__main__":
    unittest.main()

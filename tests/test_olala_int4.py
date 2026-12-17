"""The int4 recipe changes Olala's expert tables only, and its graph still gives the float model's answers."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "olala_work"), str(ROOT / "scripts")]
import convert_olala
import int4
import olala_model

CACHE = 16
CFG = dict(vocab_size=64, hidden_size=32, layers_config="MVM", norm_epsilon=1e-6,
           mamba_headdim=4, mamba_d_state=8, mamba_mimo_dim=2,
           num_attention_heads=4, num_signal_heads_diff=2, head_dim=8, tpa_rank=2, softcap_attn=50.0, slw_wsize=8,
           moe_num_routed_experts=4, moe_routed_input_dim=32, moe_routed_intermediate_size=64,
           moe_num_active_experts=2, moe_routed_scaling_factor=1.0, moe_shared_intermediate_size=32)


class OlalaInt4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        model = olala_model.Olala(CFG, False, True)
        for tensor in list(model.parameters()) + list(model.buffers()):
            torch.nn.init.normal_(tensor, std=0.3)
        for name, tensor in model.named_buffers():
            if name.endswith("experts.weight"):
                # four-bit codes with one scale per block of 32, up to three orders of magnitude apart
                codes = torch.randint(-7, 8, tensor.shape).float()
                codes[:, ::32] = 7
                scale = 0.05 * 10 ** (-3 * torch.rand(tensor.shape[0], tensor.shape[1] // 32))
                tensor.copy_(codes * scale.repeat_interleave(32, dim=1))
        cls.model = model.eval().requires_grad_(False)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.float, cls.int4 = (Path(tmp.name) / f"{n}.tflite" for n in ("float", "int4"))
        convert_olala.graph(cls.model, 4, CACHE, cls.float)
        cls.report = int4.quantize(cls.float, cls.int4, CFG)

    def run_graph(self, path):
        from ai_edge_litert.interpreter import Interpreter

        run = Interpreter(model_path=str(path), num_threads=1).get_signature_runner("decode")
        feed = {}
        for name, d in run.get_input_details().items():
            feed[name] = np.zeros(d["shape"], d["dtype"])
            if name.endswith("tokens"):
                feed[name][...] = 5
        return run(**feed)["logits"]

    def test_only_the_expert_tables_are_int4(self):
        self.assertEqual(self.report["tables"], {"prefill_4": {"int4": 4, "int8": 1}, "decode": {"int4": 6, "int8": 1}})
        self.assertLess(self.int4.stat().st_size, self.float.stat().st_size)

    def test_a_float_table_is_refused(self):
        with self.assertRaisesRegex(ValueError, "expected an int8 token table|blockwise int4 expert table"):
            int4.check_tables(self.float, CFG)

    def test_a_width_that_does_not_split_into_blocks_is_refused(self):
        with self.assertRaisesRegex(ValueError, "blocks of 32"):
            int4.quantize(self.float, self.float.with_name("x.tflite"), dict(CFG, moe_routed_input_dim=40))

    def test_the_scale_floor_is_taken_back(self):
        from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uq

        before = uq.tensor_zp_scale_from_min_max
        again = self.int4.with_name("again.tflite")
        int4.quantize(self.float, again, CFG)
        self.assertIs(uq.tensor_zp_scale_from_min_max, before)

    def test_answers_follow_the_float_graph(self):
        want, got = self.run_graph(self.float).ravel(), self.run_graph(self.int4).ravel()
        self.assertGreater(np.dot(want, got) / np.linalg.norm(want) / np.linalg.norm(got), 0.99)


if __name__ == "__main__":
    unittest.main()

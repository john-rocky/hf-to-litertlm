from unittest.mock import patch

import numpy as np

from inkling_fixture import checkpoint, settings
from test_original import Folder
from fast import inkling_weights, read_hf
from fast.errors import Refused
from fast.hf_config import to_config
from fast.inkling_experts import banks


class Reader(Folder):
    def test_unknown(self):
        for field, value in [("q_bias", True), ("swa_head_dim", 24), ("extra", False), ("local_layer_ids", [0, 0]),
                             ("n_shared_experts", 1), ("mlp_up_softcap", float("inf")), ("use_value_norm_no_gamma", 1)]:
            config = settings()
            config["text_config"][field] = value
            self.assertRaisesRegex(Refused, field, to_config, config)
        for override in (dict(core_start=1), dict(core_end=9), dict(is_varloop=True), dict(unknown=0)):
            config = settings()
            config["text_config"]["loop_config"].update(override)
            self.assertRaises(Refused, to_config, config)
        self.assertRaises(Refused, to_config, settings() | {"unexpected": 3})
        self.assertRaises(Refused, to_config, settings() | {"quantization_config": {"quant_algo": "other"}})

    def test_checkpoint(self):
        a = checkpoint(self.folder)
        model = read_hf.read_model(self.folder)
        m = model.vectors["messages"].x.reshape(4, 4, -1)
        np.testing.assert_array_equal(m[:, [0, 3]].reshape(8, -1), a["middle_cycle_cross_pass_queries"])
        np.testing.assert_array_equal(m[:, 1:3].reshape(8, -1), a["middle_cycle_cross_pass_kv_queries"])
        np.testing.assert_array_equal(model.weights["3.expert_up"].expert(2), a["layers.3.mlp.experts.w13_weight"][2, 1::2])
        tensors = read_hf.read_tensors(self.folder)
        with patch.object(inkling_weights, "read_tensors", return_value=tensors):
            tensors["model.llm.extra"] = tensors["model.llm.norm.weight"]
            self.assertRaisesRegex(Refused, "extra", read_hf.read_model, self.folder)
            del tensors["model.llm.layers.1.attn.k_sconv.static_w"]
            self.assertRaisesRegex(Refused, "static_w", read_hf.read_model, self.folder)

    def test_codes(self):
        def entry(name, fmt, data):
            path = self.folder / name
            path.write_bytes(b"pad" + data.tobytes())
            return path, fmt, data.shape, 3

        high = entry("max", "F32", np.array([4, 2], "<f4"))
        divisor = entry("div", "F32", np.array([8], "<f4"))
        data = np.tile(np.array([0x21, 0x7d, 0x89, 0x43], "u1"), (2, 6, 4))
        scale = np.full((2, 6, 2), 0x38, "u1")
        scale[1, 3, 1] = 0x40
        raw = dict(w=entry("w", "U8", data), w_scale=entry("s", "F8_E4M3", scale), w_amax=high, w_outer_scale_denominator=divisor)
        parts = banks(raw, "w", (2, 6, 32), ("gate", "up"), True)
        pattern = [.5, 1, -3, 6, -.5, 0, 1.5, 2]
        np.testing.assert_array_equal(parts["up"].weights[1].rows(1, 1)[0], np.array(pattern * 4) * np.repeat([.25, .5], 16))
        np.testing.assert_array_equal(parts["gate"].expert(0)[2], np.array(pattern * 4) * .5)
        data = np.full((2, 6, 64), 0xb8, "u1")
        scales = np.full((2, 6, 2), [128, 125], "u1")
        raw = dict(w=entry("w", "F8_E4M3", data), w_scale=entry("s", "U8", scales))
        down = banks(raw, "w", (2, 6, 64), ("down",), True)["down"]
        np.testing.assert_array_equal(down.expert(1)[3], np.repeat([-2, -.25], 32))
        scales[1, 0, 0] = 255
        entry("s", "U8", scales)
        self.assertRaises(Refused, down.expert, 1)

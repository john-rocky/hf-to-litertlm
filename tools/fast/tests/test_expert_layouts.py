"""Keep one layout in each layer and use canonical expert numbers."""
import json
from unittest.mock import patch

from fast import check_checkpoint, hf_config, read_hf
from fast.errors import Refused
from tests.corrected_model import settings, shapes
from tests.test_original import Folder


class Layouts(Folder):
    def changed(self, old, new):
        c = settings("minimax_m2")
        (self.folder / "config.json").write_text(json.dumps(c))
        raw = {name: (self.folder / "weights", "F32", list(shape), 0) for name, shape in shapes(c)}
        prefix = "model.layers.0."
        raw[prefix + new] = raw.pop(prefix + old)
        with patch.object(read_hf, "read_tensors", return_value=raw):
            for read in (read_hf.read_model, check_checkpoint.original):
                with self.subTest(reader=read), self.assertRaises(Refused):
                    read(self.folder, 128)

    def test_number(self):
        self.changed("block_sparse_moe.experts.0.w1.weight", "block_sparse_moe.experts.00.w1.weight")

    def test_correction(self):
        self.changed("block_sparse_moe.e_score_correction_bias", "mlp.e_score_correction_bias")

    def test_experts(self):
        self.changed("block_sparse_moe.experts.0.w1.weight", "mlp.experts.0.gate_proj.weight")

    def test_window_after_shortening(self):
        c = settings("dots1") | dict(hidden_size=4096, sliding_window=4050)
        result = hf_config.to_config(c)
        self.assertEqual(result.cache, 4032)
        self.assertEqual(result.window_layers, ())
        self.assertEqual(result, check_checkpoint.dimensions(c, result.cache))

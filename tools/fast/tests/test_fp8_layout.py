"""Declared decoder quantization and hand-written E4M3FN examples."""
import json
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_rounding, read_hf
from fast.errors import Refused
from tests import corrected_model, latent_model
from tests.test_original import Folder, write_original


BLOCKS = dict(quant_method="fp8", weight_block_size=[128, 128], modules_to_not_convert=["gate", "lm_head"])
SCALAR = dict(quant_method="fp8", activation_scheme="static", weight_block_size=None, modules_to_not_convert=["lm_head"])


class Layout(Folder):
    def sources(self, kind):
        if kind == "llama":
            write_original(self.folder, kind)
            return json.loads((self.folder / "config.json").read_text()), read_hf.read_tensors(self.folder)
        model = latent_model if kind == "mistral4" else corrected_model
        c = model.settings(kind)
        raw = {name: (self.folder / "bytes", "F32", list(shape), 0) for name, shape in model.shapes(c)}
        return c, raw

    def compare(self, c, raw, reason=None):
        (self.folder / "config.json").write_text(json.dumps(c))
        with patch.object(read_hf, "read_tensors", return_value=raw):
            for read in (read_hf.read_model, check_checkpoint.original):
                with self.subTest(reader=read):
                    if reason:
                        with self.assertRaisesRegex(Refused, reason):
                            read(self.folder, 128)
                    else:
                        read(self.folder, 128)

    def scaled(self, raw, name, dims):
        path, _, shape, start = raw[name]
        return raw | {name: (path, "F8_E4M3", shape, start), name + "_scale_inv": (path, "F32", dims, 0)}

    def test_blocks(self):
        c, raw = self.sources("minimax_m2")
        c["quantization_config"] = BLOCKS
        name = "model.layers.0.self_attn.q_proj.weight"
        self.compare(c, self.scaled(raw, name, [1, 1]))
        for dims in ([], [1, 1, 1], [2, 1]):
            self.compare(c, self.scaled(raw, name, dims), "scale_inv")
        for key in ("model.layers.0.block_sparse_moe.gate.weight", "lm_head.weight"):
            self.compare(c, self.scaled(raw, key, [1, 1]), "modules_to_not_convert")
        for bad in ("gate", [True], [None]):
            self.compare(c | dict(quantization_config=BLOCKS | dict(modules_to_not_convert=bad)), raw,
                         "modules_to_not_convert")

    def test_scalars(self):
        c, raw = self.sources("mistral4")
        name = "model.layers.0.self_attn.q_b_proj.weight"
        bank = "model.layers.0.mlp.experts.down_proj"
        self.compare(c, self.scaled(raw, name, []), "quantization_config")
        c["quantization_config"] = SCALAR
        self.compare(c, self.scaled(raw, name, [1, 1, 1]), "scale_inv")
        self.compare(c, self.scaled(raw, bank, []), "scale_inv")
        self.compare(c, self.scaled(raw, bank, [12, 1, 1]))
        c = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"], text_config=c)
        wrapped = {"language_model." + k: v for k, v in raw.items()}
        self.compare(c, self.scaled(wrapped, "language_model.lm_head.weight", []), "modules_to_not_convert")
        self.compare(c, wrapped | {"vision_tower.a": (None, "F8_E4M3", [64, 64], 0)})

    def test_non_decoder(self):
        for kind in ("glm4_moe", "minimax_m2", "mistral4"):
            c, raw = self.sources(kind)
            c["num_nextn_predict_layers"] = 1
            self.compare(c, raw | {"model.layers.4.a": (None, "F8_E4M3", [64, 64], 0)})
        c, raw = self.sources("llama")
        scaled = self.scaled(raw, "model.embed_tokens.weight", [])
        self.compare(c, scaled, "quantization_config")
        with patch.object(read_hf, "read_tensors", return_value=scaled), self.assertRaisesRegex(Refused, "quantization_config"):
            check_rounding._original(self.folder)

    def test_values(self):
        # Zero, subnormal, normal, signed and largest finite magnitudes.
        codes = [0, 1, 4, 8, 48, 56, 60, 64, 126, 128, 129, 184, 254]
        values = [0., .001953125, .0078125, .015625, .5, 1., 1.5, 2., 448., -0., -.001953125, -1., -448.]
        c, raw = self.sources("mistral4")
        c["quantization_config"] = SCALAR
        name = "model.layers.0.mlp.experts.down_proj"
        path = self.folder / "bytes"
        shape = (12, 64, 32)
        data = np.resize(np.array(codes, "u1"), shape)
        scales = np.arange(1, 13, dtype="<f4")
        path.write_bytes(data.tobytes() + scales.tobytes())
        raw[name] = path, "F8_E4M3", list(shape), 0
        raw[name + "_scale_inv"] = path, "F32", [12, 1, 1], data.size
        (self.folder / "config.json").write_text(json.dumps(c))
        expected = np.resize(np.array(values, "f4"), shape) * scales[:, None, None]
        with patch.object(read_hf, "read_tensors", return_value=raw):
            for read in (read_hf.read_model, check_checkpoint.original):
                model = read(self.folder, 128)
                bank = model.weights["0.expert_down"]
                for i in (0, 3, 11):
                    np.testing.assert_array_equal(bank.expert(i), expected[i])

    def test_full_exclusion_path(self):
        c, raw = self.sources("mistral4")
        quant = SCALAR | dict(modules_to_not_convert=["language_model.model.layers.0.self_attn"])
        wrapped = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"],
                       text_config=c, quantization_config=quant)
        raw = {"language_model." + k: v for k, v in raw.items()}
        key = "language_model.model.layers.0.self_attn.q_b_proj.weight"
        self.compare(wrapped, self.scaled(raw, key, []), "modules_to_not_convert")

    def test_named_prediction(self):
        for kind in ("mistral4", "minimax_m2"):
            c, raw = self.sources(kind)
            self.compare(c, raw | {"model.mtp.a.weight": (None, "F8_E4M3", [32, 32], 0)})

    def test_keep_the_scale_with_its_original_name(self):
        c, raw = self.sources("mistral4")
        wrapped = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"],
                       text_config=c, quantization_config=SCALAR)
        raw = {"language_model." + k: v for k, v in raw.items()}
        key = "language_model.model.layers.0.self_attn.q_b_proj.weight"
        raw = self.scaled(raw, key, [])
        raw[key.removeprefix("language_model.") + "_scale_inv"] = raw.pop(key + "_scale_inv")
        self.compare(wrapped, raw, "scale_inv")

    def test_skip_visual(self):
        from tests.test_expert_weights import checkpoint

        checkpoint(self.folder, whole=True)
        c = json.loads((self.folder / "config.json").read_text())
        raw = read_hf.read_tensors(self.folder)
        raw["model.visual.x.weight"] = (None, "F8_E4M3", [3, 2], 0)
        self.compare(c, raw)
        with patch.object(read_hf, "read_tensors", return_value=raw):
            self.assertEqual(check_rounding._original(self.folder)[1], [])

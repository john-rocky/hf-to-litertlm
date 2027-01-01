"""Small regressions for checkpoint settings and tensor names."""
import json
from pathlib import Path
from unittest.mock import patch

from fast import check_checkpoint, check_rounding, hf_config, read_hf
from fast.errors import Refused, Unusable
from tests import corrected_model, laguna_model, latent_model
from tests.test_original import Folder

READERS = hf_config.to_config, check_checkpoint.dimensions


class Repairs(Folder):
    def refuse(self, c, key, context=256):
        for read in READERS:
            with self.subTest(reader=read, key=key), self.assertRaisesRegex((Refused, Unusable), key):
                read(c, context)

    def test_solar(self):
        path = Path(__file__).with_name("solar_open_headers.json")
        c = json.loads(path.read_text())["settings"]
        old = c["rope_scaling"]
        new = dict(rope_type="yarn", factor=2., original_max_position_embeddings=65536)
        self.refuse(c | dict(rope_parameters=new | dict(attention_factor=3)), "attention_factor")
        self.refuse(c | dict(rope_parameters={}), "factor")
        self.refuse(c | dict(rope_scaling={k: v for k, v in old.items() if k != "factor"}), "factor")
        self.refuse(c | dict(rope_theta=None), "rope_theta")
        for read in READERS:
            base = read(c, 256)
            self.assertEqual(read(c | dict(rope_parameters=new | dict(extra=None)), 256), base)
            self.assertEqual(read(c | dict(rope_scaling=old | dict(factor=None)), 256), base)
            fraction = read(c | dict(rope_scaling=old | dict(truncate=None)), 256)
            self.assertAlmostEqual(fraction.frequencies[28], .0022832635658974606, places=16)

    def test_extreme_rotations(self):
        c = corrected_model.settings("solar_open")
        for key, value in (("factor", 1e-320), ("beta_fast", 1e308), ("beta_slow", 1e-320),
                           ("attention_factor", 1e200), ("factor", 1e38), ("mscale", 10**400)):
            self.refuse(c | dict(rope_scaling=c["rope_scaling"] | {key: value}), key)
        c = latent_model.settings("mistral4")
        self.refuse(c | dict(rope_parameters=c["rope_parameters"] | dict(mscale_all_dim=1e30)), "mscale_all_dim")

    def test_outer_remark(self):
        text = latent_model.settings("mistral4")
        text.pop("rope_interleave", None)
        outer = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"],
                     text_config=text, rope_interleave=False)
        for read in READERS:
            self.assertTrue(read(outer, 256).latent.interleave)
        text.pop("rms_norm_eps", None)
        for read in READERS:
            self.assertEqual(read(outer | dict(auto_map={}, rms_norm_eps=1e-6), 256), read(text, 256))
        self.refuse(outer | dict(text_config=text | dict(rope_interleave=True)), "rope_interleave")
        self.refuse(outer | dict(hidden_act="other", text_config=text | dict(hidden_act="silu")), "hidden_act")

    def test_bad_wrapper(self):
        from tests.test_head4 import command, tiny_file

        new = self.folder / "new.litertlm"
        tiny_file.write_tiny_file(new)
        text, _ = corrected_model.checkpoint(self.folder, "glm4_moe")
        outer = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"], text_config=text)
        for c in (outer, outer | dict(model_type=[]), outer | dict(text_config=text | dict(model_type=[])), {}):
            self.refuse(c, "model_type")
            (self.folder / "config.json").write_text(json.dumps(c))
            for read in (read_hf.read_settings, read_hf.read_model, check_rounding._original,
                         lambda p: check_checkpoint.original(p, 128)):
                with self.assertRaisesRegex(Refused, "model_type"):
                    read(self.folder)
            self.assertIn("model_type", command("test", self.folder, new, code=3))

    def test_head_only(self):
        from tests.test_head4 import Head

        case = Head()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.make(tie=False)
        c = dict(model_type="custom", text_config=dict(vocab_size=len(case.values), hidden_size=64))
        (case.folder / "config.json").write_text(json.dumps(c))
        self.assertFalse(case.convert()["head"]["tied"])
        self.refuse(c, "model_type")

    def test_laguna(self):
        c, _ = laguna_model.checkpoint(self.folder)
        rope = c["rope_parameters"]
        full = rope["full_attention"]
        original = "original_max_position_embeddings"
        expected = hf_config.to_config(c, 256)
        for read in READERS:
            for changes in (dict(num_heads=4), dict(auto_map={}), dict(max_position_embeddings=262144.),
                            dict(rope_parameters=rope | dict(full_attention=full | {original: 8192.}))):
                self.assertEqual(read(c | changes, 256), expected)
        self.refuse(c | dict(moe_router_logit_softcapping=None), "moe_router_logit_softcapping")
        self.refuse(c | dict(rope_parameters=rope | dict(full_attention=full | {original: 8192.5})), original)
        self.refuse(c | dict(num_heads=8), "num_heads")
        self.refuse(c | dict(auto_map=[]), "auto_map")
        self.refuse(c | dict(rope_scaling=rope | dict(full_attention=full | dict(factor=3))), "full_attention.factor")
        nested = rope | dict(full_attention=full | dict(factor=None, truncate=None))
        changed = c | dict(rope_parameters=nested)
        self.assertEqual(hf_config.to_config(changed, 256), check_checkpoint.dimensions(changed, 256))

    def headers(self, c, raw, reason=None):
        (self.folder / "config.json").write_text(json.dumps(c))
        with patch.object(read_hf, "read_tensors", return_value=raw):
            for read in (read_hf.read_model, check_checkpoint.original):
                with self.subTest(reader=read):
                    if reason:
                        with self.assertRaisesRegex(Refused, reason):
                            read(self.folder, 128)
                    else:
                        read(self.folder, 128)

    def test_prediction_layers(self):
        for kind in ("deepseek_v3", "glm4_moe"):
            model = latent_model if kind == "deepseek_v3" else corrected_model
            c, _ = model.checkpoint(self.folder, kind)
            raw = read_hf.read_tensors(self.folder)
            raw["model.layers.4.x"] = (None, "F8_E4M3", [32, 32], 0)
            bad = c | dict(num_nextn_predict_layers=0, num_mtp_layers=1)
            self.refuse(bad, "num_mtp_layers")
            self.headers(bad, raw, "num_mtp_layers")
            self.headers(c | dict(num_nextn_predict_layers=1, num_mtp_layers=1), raw)
        self.headers(c | dict(num_nextn_predict_layers=0, mtp_extra_layers=1), raw, "mtp_extra_layers")

    def test_laguna_predictor(self):
        c, _ = laguna_model.checkpoint(self.folder)
        raw = read_hf.read_tensors(self.folder)
        entry = (None, "F8_E4M3", [32, 32], 0)
        self.headers(c, raw | {"model.mtp.hidden.weight": entry, "mtp.example": entry})
        self.headers(c, raw | {"model.mtp_other.hidden.weight": entry}, "quantization_config")

    def test_query_width(self):
        for kind in ("glm4_moe", "dots1"):
            c, _ = corrected_model.checkpoint(self.folder, kind)
            for value in ({}, dict(head_dim=None)):
                c.pop("head_dim", None)
                c.update(value)
                (self.folder / "config.json").write_text(json.dumps(c))
                with patch.object(read_hf, "read_tensors", side_effect=AssertionError):
                    self.assertEqual(read_hf.read_settings(self.folder, 128)[2].head_dim, 16)
                self.assertEqual(check_checkpoint.dimensions(c, 128).head_dim, 16)
                self.headers(c, read_hf.read_tensors(self.folder), "head_dim 16.*32")

    def test_context(self):
        c = latent_model.settings("glm4_moe_lite") | dict(max_position_embeddings=64, q_lora_rank=64)
        # Only a size of the heads is never taken: with another one the proof runs at full length.
        self.assertEqual(hf_config.to_config(c).cache, 64)
        c = corrected_model.settings("dots1") | dict(head_dim=128)
        self.refuse(c, "--context", 128)

    def test_shorter_window(self):
        from tests.test_laguna import public

        c = public("S-2.1") | dict(hidden_size=4096, sliding_window=4050)
        config = hf_config.to_config(c)
        self.assertEqual((config.cache, config.window, config.window_layers), (4032, 0, ()))
        for read in READERS:
            self.assertEqual(read(c, config.cache), config)

    def test_layer_number(self):
        c, _ = corrected_model.checkpoint(self.folder, "minimax_m2")
        raw = read_hf.read_tensors(self.folder)
        key = "model.layers.0.block_sparse_moe.experts.0.w1.weight"
        entry = raw.pop(key)
        for number in ("00", "٠"):
            name = key.replace("layers.0.", f"layers.{number}.")
            self.headers(c, raw | {name: entry}, "layer number")

"""Legacy Phi-3 LongRoPE on TeeZee/Phi-3-mini-128k-instruct-LASER at 9539ca35501aa49a67ad2a2bd63379a6a233f7dc."""
import copy
import json
import sys
import unittest
from pathlib import Path

import torch
from transformers import AutoConfig, Phi3Config
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert


SOURCE = Path(__file__).with_name("fixtures") / "phi3"


class Phi3LongRoPE(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((SOURCE / "config.json").read_text())

    def test_verified_config_and_export_source(self):
        raw = copy.deepcopy(self.cfg)
        self.assertEqual(raw["rope_scaling"]["type"], "su")
        with convert.phi3_longrope_source(SOURCE, self.cfg) as (source, cfg):
            self.assertEqual(json.loads((source / "config.json").read_text()), cfg)
            rope, original = convert.longrope_rope(cfg)
            self.assertEqual(original, 4096)
            self.assertEqual(rope, {"rope_type": "longrope", "original_max_position_embeddings": original,
                                    "short_factor": raw["rope_scaling"]["short_factor"],
                                    "long_factor": raw["rope_scaling"]["long_factor"]})
        self.assertEqual(self.cfg, raw)
        self.assertEqual(json.loads((SOURCE / "config.json").read_text()), raw)

    def test_canonical_and_other_scaling_types_unchanged(self):
        for kind in ["longrope", "yarn", "linear", "dynamic"]:
            for key in ["type", "rope_type"]:
                with self.subTest(kind=kind, key=key):
                    rope = dict(self.cfg["rope_scaling"])
                    del rope["type"]
                    rope.update({key: kind, "original_max_position_embeddings": 4096})
                    cfg = dict(self.cfg, rope_scaling=rope)
                    expected = copy.deepcopy(cfg)
                    with convert.phi3_longrope_source(SOURCE, cfg) as (source, actual):
                        self.assertEqual(source, SOURCE)
                        self.assertEqual(actual, expected)

    def test_without_rope_scaling(self):
        factors = self.cfg.pop("rope_scaling")
        del factors["type"]
        canonical = dict(factors, rope_type="longrope", original_max_position_embeddings=4096)
        for fields in [{}, {"rope_parameters": canonical}]:
            with self.subTest(fields=fields.keys()):
                cfg = dict(self.cfg, **fields)
                expected = copy.deepcopy(cfg)
                with convert.phi3_longrope_source(SOURCE, cfg) as (source, actual):
                    self.assertEqual(source, SOURCE)
                    self.assertEqual(actual, expected)

    def test_short_and_long_frequencies_and_attention_factor(self):
        fields = copy.deepcopy(self.cfg)
        factors = fields.pop("rope_scaling")
        original = fields["original_max_position_embeddings"]
        reference = Phi3Config(**fields, rope_parameters={
            "rope_type": "longrope", "original_max_position_embeddings": original,
            "short_factor": factors["short_factor"], "long_factor": factors["long_factor"],
        })
        with convert.phi3_longrope_source(SOURCE, self.cfg) as (source, _):
            loaded = AutoConfig.from_pretrained(source, trust_remote_code=False)
            self.assertEqual(loaded.rope_parameters, reference.rope_parameters)
            compute = ROPE_INIT_FUNCTIONS["longrope"]
            for length in (None, original, original + 1):
                with self.subTest(length=length):
                    actual, scale = compute(loaded, torch.device("cpu"), seq_len=length)
                    expected, expected_scale = compute(reference, torch.device("cpu"), seq_len=length)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(scale, expected_scale)

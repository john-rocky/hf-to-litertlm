"""Compare settings without opening the public weights."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from fast import check_checkpoint, hf_config, hf_corrected
from fast.errors import Refused, Unusable
from tests.corrected_model import CLASSES, settings


class Agreement(unittest.TestCase):
    def compare(self, c, context=256, reason=None):
        if reason:
            for read in (hf_config.to_config, check_checkpoint.dimensions):
                with self.subTest(reader=read), self.assertRaisesRegex((Refused, Unusable), reason):
                    read(c, context)
        else:
            expected = hf_config.to_config(c, context)
            self.assertEqual(expected, check_checkpoint.dimensions(c, context))

    def test_public(self):
        for kind in CLASSES:
            path = Path(__file__).with_name(kind + "_headers.json")
            c = json.loads(path.read_text())["settings"]
            self.compare(c)
            for key, value in dict(num_attention_heads=0, topk_group=2, head_dim=None,
                                   rope_theta=None, max_position_embeddings=128).items():
                with self.subTest(kind=kind, key=key):
                    reason = "positions|max_position_embeddings" if key == "max_position_embeddings" else key
                    if key == "head_dim" and kind != "glm4_moe":
                        reason = None
                    self.compare(c | {key: value}, reason=reason)

    def test_independent(self):
        for kind in CLASSES:
            c = settings(kind)
            config = hf_config.to_config(c, 256)
            with patch.object(hf_corrected, "settings", side_effect=AssertionError), \
                    patch("fast.hf_config.check", side_effect=AssertionError), \
                    patch("fast.check_checkpoint.read_rotation", side_effect=AssertionError):
                self.assertEqual(check_checkpoint.dimensions(c, 256), config)

    def test_yarn(self):
        c = settings("solar_open")
        rope = c["rope_scaling"]
        for k, v in (("factor", 0), ("factor", -1), ("factor", "2"), ("factor", float("inf")),
                     ("original_max_position_embeddings", 0), ("beta_slow", -1), ("attention_factor", "bad")):
            with self.subTest(key=k, value=v):
                self.compare(c | dict(rope_scaling=rope | {k: v}), reason=k)
        for change in (dict(factor=None), dict(mscale=.5, mscale_all_dim=2), dict(attention_factor=1.5)):
            self.compare(c | dict(rope_scaling=rope | change))
        self.compare(c | dict(rope_scaling=rope | dict(llama_4_scaling_beta=.1)), 4100, "positions")
        wrong = dict(type="llama3", original_max_position_embeddings=128, factor=2, low_freq_factor=1, high_freq_factor=4)
        self.compare(c | dict(rope_scaling=wrong), reason="llama3|rope_type")

    def test_small(self):
        for kind in CLASSES:
            c = settings(kind)
            for key in ("vocab_size", "num_key_value_heads", "rms_norm_eps", "num_experts_per_tok"):
                with self.subTest(kind=kind, key=key):
                    self.compare(c | {key: None}, reason=None if kind == "dots1" and key == "num_key_value_heads" else key)
            with self.subTest(kind=kind, key="head_dim"):
                self.compare(c | {"head_dim": None})  # the hidden size divided by the heads

    def test_bad_expert_counts(self):
        for kind in CLASSES:
            c = settings(kind)
            with self.subTest(kind=kind):
                self.compare(c | dict(num_experts_per_tok=13), reason="num_experts_per_tok")
                if kind != "minimax_m2":
                    self.compare(c | dict(n_shared_experts=0), reason="n_shared_experts")
                if kind in ("glm4_moe", "dots1"):
                    self.compare(c | dict(first_k_dense_replace=4), reason="first_k_dense_replace")

    def test_null_original_length(self):
        c = settings("solar_open") | dict(rope_scaling=dict(type="yarn", factor=2.), original_max_position_embeddings=None)
        self.compare(c, reason="original_max_position_embeddings")

"""Check each reader against the configuration classes, including incomplete settings."""
import json
from pathlib import Path
import unittest

from fast import check_checkpoint, hf_experts
from fast.errors import Refused, Unusable
from fast.hf_config import to_config
from tests.plain_router import CLASSES, sample
from tests.test_original import BASE, OWN

READERS = to_config, check_checkpoint.dimensions
PUBLIC = json.loads(Path(__file__).with_name("expert_configs.json").read_text())
# Transformers 5.27.1, removing one field at a time from each configuration.
KEYS = ("vocab_size hidden_size num_hidden_layers num_attention_heads num_key_value_heads "
        "max_position_embeddings rms_norm_eps intermediate_size num_experts_per_tok").split()
EXPECTED = {
    "lfm2_moe": dict(vocab_size=65536, hidden_size=2048, num_hidden_layers=32, num_attention_heads=32,
                     num_key_value_heads=8, max_position_embeddings=128000, norm_eps=1e-5, intermediate_size=7168,
                     num_experts_per_tok=4, num_experts=32, num_dense_layers=2, moe_intermediate_size=1792,
                     conv_L_cache=3, conv_bias=False, norm_topk_prob=True, use_expert_bias=True),
    "mixtral": dict(zip(KEYS, (32000, 4096, 32, 32, 8, 131072, 1e-5, 14336, 2)), num_local_experts=8),
    "olmoe": dict(zip(KEYS, (50304, 2048, 16, 16, 16, 4096, 1e-5, 2048, 8)), num_experts=64),
    "qwen3_moe": dict(zip(KEYS, (151936, 2048, 24, 32, 4, 32768, 1e-6, 6144, 8)),
                      num_experts=128, moe_intermediate_size=768),
    "qwen2_moe": dict(zip(KEYS, (151936, 2048, 24, 16, 16, 32768, 1e-6, 5632, 4)),
                      num_experts=60, moe_intermediate_size=1408, shared_expert_intermediate_size=5632),
}


class Defaults(unittest.TestCase):
    def test_dynamic_qwen3(self):
        raw = sample("qwen3_moe")[0]
        for key, name in (("rope_parameters", "rope_type"), ("rope_scaling", "type")):
            with self.subTest(key=key):
                settings = raw | {key: {name: "dynamic", "factor": 2., "rope_theta": 10_000_000}}
                checked = check_checkpoint.dimensions(settings, 256)
                self.assertEqual(checked.theta, 10_000_000)
                self.assertEqual(checked, to_config(settings, 256))

    def test_one_missing_key(self):
        small = [sample(k)[0] for k in CLASSES]
        small += [BASE | OWN[k] | dict(model_type=k, architectures=[name]) for k, name in CLASSES.items()]
        for i, settings in enumerate(PUBLIC + small):
            kind = settings["model_type"]
            defaults = EXPECTED[kind].copy()
            if kind == "olmoe" and settings["num_attention_heads"] == 4:
                defaults["num_key_value_heads"] = 4
            for key, value in defaults.items():
                missing = settings.copy()
                missing.pop(key, None)
                explicit = missing | {key: value}
                for read, fill in zip(READERS, (hf_experts.with_defaults, check_checkpoint.with_defaults)):
                    with self.subTest(case=i, kind=kind, key=key, reader=read.__name__):
                        self.assertEqual(fill(missing)[key], value)
                        # Some defaults cannot form integral groups or pairs with the remaining sizes.
                        h, heads, kv = (explicit[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads"))
                        if (heads % kv or "head_dim" not in explicit and h % (2 * heads)
                                or kind == "lfm2_moe" and len(settings["layer_types"]) != explicit["num_hidden_layers"]):
                            self.assertRaises(Refused, read, missing, 252)
                            self.assertRaises(Refused, read, explicit, 252)
                        else:
                            self.assertEqual(read(missing, 252), read(explicit, 252))

    def test_public_settings(self):
        for s in PUBLIC:
            with self.subTest(kind=s["model_type"]):
                self.assertEqual(to_config(s, 252), check_checkpoint.dimensions(s, 252))
                if "rms_norm_eps" not in s:
                    for read in READERS:
                        self.assertEqual(read(s, 252).norm_eps, 1e-5)

    def test_null_heads(self):
        for kind in CLASSES:
            settings = sample(kind)[0] | dict(num_key_value_heads=None)
            for read in READERS:
                with self.subTest(kind=kind, reader=read.__name__):
                    if kind in ("olmoe", "mixtral"):
                        self.assertEqual(read(settings, 252).kv_heads, 4)
                    else:
                        self.assertRaisesRegex(Refused, "num_key_value_heads", read, settings, 252)


class Conflicts(unittest.TestCase):
    def refused(self, settings, key, context=256):
        for read in READERS:
            with self.subTest(reader=read.__name__, key=key, value=settings.get(key)):
                with self.assertRaisesRegex((Refused, Unusable), key):
                    read(settings, context)

    def test_no_shared_expert(self):
        s = sample("qwen3_moe")[0]
        for read in READERS:
            self.assertEqual(read(s | dict(shared_expert_intermediate_size=0), 256), read(s, 256))
        for value in (32, -1, True, False, 0., "0"):
            self.refused(s | dict(shared_expert_intermediate_size=value), "shared_expert_intermediate_size")

    def test_query_and_key_norms_are_already_on(self):
        s = sample("qwen3_moe")[0]
        for read in READERS:
            plain = read(s, 256)
            self.assertEqual(plain.qk_norm, "before")
            for flag in (True, False):
                self.assertEqual(read(s | dict(use_qk_norm=flag), 256), plain)
        self.refused(s | dict(use_qk_norm=1), "use_qk_norm")
        self.refused(sample("mixtral")[0] | dict(use_qk_norm=True), "use_qk_norm")

    def test_theta_and_epsilon(self):
        s = sample("qwen3_moe")[0]
        self.refused(s | dict(rope_theta=9000, rope_parameters=dict(rope_theta=8000)), "rope_theta")
        for value in (0, -1, float("inf"), -float("inf"), float("nan")):
            self.refused(s | dict(rms_norm_eps=value), "rms_norm_eps")
            self.refused(s | dict(rope_theta=value), "rope_theta")
            for key in ("rope_parameters", "rope_scaling"):
                self.refused(s | {key: dict(rope_theta=value)}, "rope_theta")

    def test_scaling(self):
        s = sample("qwen2_moe")[0]
        old = dict(type="yarn", factor=2., original_max_position_embeddings=512)
        self.refused(s | dict(rope_scaling=old, rope_parameters=dict(rope_type=None)), "rope_type")
        for read in READERS:
            plain = read(s, 256)
            for change in (dict(rope_parameters=dict(rope_type="default", partial_rotary_factor=1)),
                           dict(partial_rotary_factor=1)):
                self.assertEqual(read(s | change, 256), plain)

    def test_unsupported_values(self):
        for kind in CLASSES:
            s = sample(kind)[0]
            for key, value in dict(scoring_func="sigmoid", rope_interleaved=True, extra_multiplier=2,
                                   unknown_list=[1], unsupported=True, partial_rotary_factor=.5).items():
                self.refused(s | {key: value}, key)
            for read in READERS:
                self.assertEqual(read(s | dict(comment="example", disabled=False), 256), read(s, 256))
            self.refused(s | dict(max_position_embeddings=128), "max_position_embeddings")

    def test_windows(self):
        s = sample("olmoe")[0] | dict(max_position_embeddings=8192)
        for key, value in dict(use_sliding_window=True, sliding_window=64, max_window_layers=2,
                               layer_types=["sliding_attention"] * 4, window_size=128).items():
            self.refused(s | {key: value}, key, 8192)
        self.refused(sample("mixtral")[0] | dict(use_sliding_window=False), "use_sliding_window")

    def test_mlp_list_only_confirms_the_schedule(self):
        for kind in CLASSES:
            s = sample(kind)[0]
            s.pop("decoder_sparse_step", None)
            s.pop("mlp_only_layers", None)
            self.refused(s | dict(mlp_layer_types=["dense", "sparse"] * 2), "mlp_layer_types")
            for read in READERS:
                self.assertEqual(read(s | dict(mlp_layer_types=["sparse"] * 4), 256), read(s, 256))

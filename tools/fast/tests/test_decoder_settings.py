"""Boundary cases for the two checkpoint readers."""
import unittest

from fast import check_checkpoint, hf_config
from fast.errors import Refused
from tests.latent_model import settings

READERS = hf_config.to_config, check_checkpoint.dimensions


class Compressed(unittest.TestCase):
    def test_groups(self):
        c = settings("deepseek_v3")
        for read in READERS:
            for key in ("n_group", "topk_group"):
                with self.subTest(key=key, reader=read), self.assertRaisesRegex(Refused, "groups"):
                    read({k: v for k, v in c.items() if k != key}, 128)

    def test_rank(self):
        for kind, rank in (("deepseek_v3", 1536), ("glm4_moe_lite", 768), ("mistral4", 1024)):
            c = settings(kind)
            del c["q_lora_rank"]
            for read in READERS:
                with self.subTest(kind=kind, reader=read):
                    self.assertEqual(read(c, 128).latent.query, rank)
                    self.assertIsNone(read(c | dict(q_lora_rank=None), 128).latent.query)


class Dots(unittest.TestCase):
    c = dict(model_type="dots1", architectures=["Dots1ForCausalLM"], num_hidden_layers=63,
             n_routed_experts=12, n_shared_experts=1, num_experts_per_tok=3,
             max_position_embeddings=8192, use_sliding_window=False)

    def test_whole(self):
        for key in ("rope_parameters", "rope_scaling", None):
            for f in (.5, None, 0):
                fraction = dict(partial_rotary_factor=f)
                c = self.c | ({key: fraction} if key else fraction)
                for read in READERS:
                    with self.subTest(key=key, f=f, reader=read), self.assertRaisesRegex(Refused, "partial_rotary_factor"):
                        read(c, 128)

    def test_windows(self):
        for read in READERS:
            with self.subTest(reader=read):
                result = read(self.c, 8192)
                self.assertEqual((result.window, result.window_layers), (4096, (62,)))
                self.assertFalse(read(self.c | dict(sliding_window=None), 8192).window_layers)
                self.assertFalse(read(self.c | dict(layer_types=["full_attention"] * 63), 8192).window_layers)


class SourceHeads(unittest.TestCase):
    def test_inconsistent(self):
        for kind in ("glm4_moe_lite", "deepseek_v3", "mistral4"):
            c = settings(kind)
            for key, value in dict(num_key_value_heads=1, head_dim=32, qk_head_dim=None,
                                   num_local_experts=4, n_shared_experts=None, norm_topk_prob=1,
                                   intermediate_size=1.5, max_position_embeddings=128.5,
                                   partial_rotary_factor=1 if kind == "mistral4" else .4,
                                   layer_types=["sliding_attention"] * 4).items():
                for read in READERS:
                    with self.subTest(kind=kind, key=key, reader=read), self.assertRaisesRegex(Refused, key):
                        read(c | {key: value}, 128)

    def test_aliases_and_nulls(self):
        for kind in ("deepseek_v3", "mistral4"):
            c = settings(kind)
            for read in READERS:
                with self.subTest(kind=kind, reader=read):
                    base = read(c, 128)
                    del_alias = dict(c, num_local_experts=c["n_routed_experts"], num_key_value_heads=None)
                    del del_alias["n_routed_experts"]
                    self.assertEqual(base, read(del_alias, 128))
                    self.assertFalse(read(c | dict(rope_interleave=None), 128).latent.interleave)
        for read in READERS:
            with self.assertRaisesRegex(Refused, "num_key_value_heads"):
                read(settings("glm4_moe_lite") | dict(num_key_value_heads=None), 128)

    def test_rotary(self):
        c = settings("mistral4")
        rp = c["rope_parameters"]
        for read in READERS:
            for key, value in dict(partial_rotary_factor=1., max_position_embeddings=1, factor=0,
                                   rope_theta=0, original_max_position_embeddings=None,
                                   llama_4_scaling_beta=None).items():
                with self.subTest(key=key, reader=read), self.assertRaisesRegex(Refused, key):
                    read(c | dict(rope_parameters=rp | {key: value}), 128)
            with self.subTest(reader=read):
                rope = rp | dict(partial_rotary_factor=.4, mscale_all_dim=None, attention_factor=1.5)
                result = read(c | dict(rope_parameters=rope, rope_scaling=rope), 128)
                self.assertEqual(result.rope_gain, 1.5)
                self.assertAlmostEqual(result.q_scale, 20 ** -.5)

    def test_nested_tie(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from fast import check_rounding, read_hf
        from tests.latent_model import checkpoint

        with tempfile.TemporaryDirectory() as place:
            path = Path(place)
            inner, _ = checkpoint(path, "mistral4", tie_word_embeddings=True)
            outer = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"], text_config=inner)
            raw = read_hf.read_tensors(path)
            del raw["lm_head.weight"]
            (path / "config.json").write_text(json.dumps(outer))
            with patch.object(read_hf, "read_tensors", return_value=raw):
                for read in (read_hf.read_model, check_checkpoint.original):
                    result = read(path, 128)
                    self.assertIs(result.weights["head"], result.weights["embed"])
                    self.assertEqual(result.kind, "mistral4")
                self.assertTrue(check_rounding._original(path)[-1])
            outer["tie_word_embeddings"] = False
            for read in (hf_config.language_part, lambda x: check_checkpoint.dimensions(x, 128)):
                with self.assertRaisesRegex(Refused, "tie_word_embeddings"):
                    read(outer)


class Cache(unittest.TestCase):
    def test_ambiguous(self):
        from fast.errors import Unusable

        for kind in ("glm4_moe_lite", "deepseek_v3", "mistral4"):
            c = settings(kind) | dict(kv_lora_rank=120)
            with self.subTest(kind=kind), self.assertRaisesRegex(Unusable, "from a model dimension.*--context 132"):
                hf_config.to_config(c, 128)
            with self.subTest(kind=kind), self.assertRaisesRegex(Refused, "also a size"):
                check_checkpoint.dimensions(c, 128)

    def test_other_sizes(self):
        from fast.lengths import other_sizes

        c = settings("glm4_moe_lite") | dict(num_attention_heads=2, num_key_value_heads=2, q_lora_rank=4096,
                                           kv_lora_rank=192)
        result = hf_config.to_config(c)
        self.assertIn(384, other_sizes(result))
        self.assertEqual(result.cache, 4032)


class Conflicts(unittest.TestCase):
    def test_malformed(self):
        from tests.corrected_model import settings as corrected

        for c in (settings("glm4_moe_lite"), corrected("glm4_moe")):
            for key, value in (("layer_types", 1), ("layer_types", [{}]), ("auto_map", 1)):
                for read in READERS:
                    with self.subTest(reader=read, key=key), self.assertRaisesRegex(Refused, key):
                        read(c | {key: value}, 128)

    def test_wrapper(self):
        text = settings("mistral4")
        wrapper = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"])
        for changes in (dict(architectures=["WrongClass"]), dict(num_attention_heads=3)):
            if "architectures" in changes:
                outer = wrapper | dict(text_config=text | changes)
            else:
                outer = wrapper | dict(text_config=text) | changes
            for read in (hf_config.language_part, lambda c: check_checkpoint.dimensions(c, 128)):
                with self.subTest(reader=read, changes=changes), self.assertRaisesRegex(Refused, next(iter(changes))):
                    read(outer)

    def test_defaults(self):
        for kind in ("glm4_moe_lite", "deepseek_v3", "mistral4"):
            c = settings(kind)
            bare = {k: c[k] for k in ("model_type", "architectures", "n_group", "topk_group")}
            base = hf_config.to_config(bare, 128)
            self.assertEqual(check_checkpoint.dimensions(bare, 128), base)
            self.assertEqual((base.head_dim, base.turned), (320 if kind == "mistral4" else 576, 64))

    def test_incomplete_yarn_score_scale(self):
        c = settings("mistral4")
        for read in READERS:
            with self.subTest(reader=read), self.assertRaisesRegex(Refused, "factor"):
                read(c | dict(rope_parameters=c["rope_parameters"] | dict(factor=None)), 128)

    def test_small_limit(self):
        from fast.errors import Unusable

        c = settings("glm4_moe_lite") | dict(kv_lora_rank=56, max_position_embeddings=64)
        with self.assertRaisesRegex(Unusable, "No context fits"):
            hf_config.to_config(c)

    def test_routing_messages(self):
        c = settings("glm4_moe_lite")
        for key, value in dict(num_experts_per_tok=13, n_shared_experts=0, n_routed_experts=7,
                               attention_bias=True, use_sliding_window=True).items():
            for read in READERS:
                with self.subTest(reader=read, key=key), self.assertRaisesRegex(Refused, key):
                    read(c | {key: value}, 128)

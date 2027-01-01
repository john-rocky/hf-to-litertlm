"""A routed width can coincide with the default cache length."""
import unittest

from fast.hf_config import TYPES, to_config
from fast.lengths import Unsure, short_cache
from tests.test_original import BASE, OWN


def settings(kind):
    c = BASE | OWN.get(kind, {}) | dict(model_type=kind, architectures=[TYPES[kind].name])
    return {k: v for k, v in c.items() if v is not None}


class DefaultContext(unittest.TestCase):
    def test_small(self):
        defaults = dict.fromkeys(TYPES, 4096)
        # Four query heads share one stored head here, and 4 x 1,024 prompt tokens equal 4,096 slots.
        defaults.update(dict.fromkeys(("minicpm5_moe", "glm4_moe_lite", "deepseek_v3", "mistral4", "bailing_hybrid"), 4032), dory2=512)
        self.assertEqual({kind: to_config(settings(kind)).cache for kind in TYPES}, defaults)

    def test_routed_width(self):
        c = to_config(settings("qwen3_5_moe_text") | dict(moe_intermediate_size=4096))
        self.assertEqual(c.cache, 4096)
        self.assertIsInstance(short_cache(c, 1)[4096], Unsure)

"""Every field of a Config counts. One that the graph writer passes over gives the graph of another model, and where the reference passes it over
too, the proof calls that graph right. So each field is changed by itself here. No model, no download; about ten seconds.

    python -m unittest tests.test_fields        or        python tests/test_fields.py"""
import sys
import unittest
from dataclasses import fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from small_front import front_of, width_of  # noqa: E402

from fast.decoder import write_graph  # noqa: E402
from fast.graph import frequencies  # noqa: E402
from fast.parts import FORMS  # noqa: E402
from fast.prove import SMALL, Weights  # noqa: E402
from fast.read_hf import shapes  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.reference import decoder  # noqa: E402
from fast.simulate import random  # noqa: E402

PLAIN = Config(layers=2, hidden=48, heads=4, kv_heads=2, head_dim=16, ffn=80, vocab=50, cache=40, theta=1e4, norm_eps=1e-5)
SLOWER = tuple(float(x) / 2 for x in frequencies(PLAIN.theta, PLAIN.head_dim))
STRETCHED = replace(PLAIN, frequencies=SLOWER, rope_gain=1.25)
VECTORS = replace(PLAIN, decode_input="embeddings")
WIDE = replace(VECTORS, input_width=width_of(PLAIN.hidden, 1))

# What the model computes: another value for each field, and the Config in which it can be seen.
MODEL = {
    "layers": (PLAIN, 3),
    "hidden": (PLAIN, 64),
    "heads": (PLAIN, 8),
    "heads_per_layer": (PLAIN, (4, 6)),
    "kv_heads": (PLAIN, 4),
    "kv_scales": (PLAIN, ((0.125, 0.25), (0.25, 0.5))),
    "head_dim": (PLAIN, 24),
    "ffn": (PLAIN, 64),
    "vocab": (PLAIN, 60),
    "theta": (PLAIN, 1e5),
    "norm_eps": (PLAIN, 1e-2),
    "q_scale": (PLAIN, 0.3),
    "frequencies": (PLAIN, SLOWER),
    "frequency_layers": (STRETCHED, (1,)),
    "rope_gain": (STRETCHED, 1.5),
    "turned": (PLAIN, 8),
    "unrotated": (PLAIN, (1,)),
    "unrotated_q_scale": (replace(PLAIN, unrotated=(1,)), 0.3),
    "qk_norm": (PLAIN, "before"),
    "qkv_bias": (PLAIN, True),
    "head_gates": (PLAIN, True),
    "head_activation": (replace(PLAIN, head_gates=True), "softplus"),
    "window": (replace(PLAIN, window=3, window_layers=(1,)), 2),
    "window_layers": (replace(PLAIN, window=3, window_layers=(1,)), (0,)),
    "activation": (PLAIN, "gelu"),
    "norms_behind": (PLAIN, True),
    "side_by_side": (PLAIN, True),
    "centered_norms": (PLAIN, True),
    "norms_between": (PLAIN, (0,)),
    "norm_groups": (PLAIN, 4),
    "back": (PLAIN, True),
    "embed_scale": (PLAIN, 12.0),
    "logit_scale": (PLAIN, 0.1),
    "down_scale": (PLAIN, 0.22),
    "tables": (PLAIN, True),
    "given_rotation": (PLAIN, True),
    "vectors_between": (WIDE, (0,)),
    "o_bias": (PLAIN, True),
    "mlp_bias": (PLAIN, True),
    "head_bias": (PLAIN, True),
    "layer_norm_bias": (replace(PLAIN, centered_norms=True), True),
    "ungated": (replace(PLAIN, mlp_bias=True), True),
    "parallel_mlp": (PLAIN, True),
    "learned_positions": (replace(PLAIN, unrotated=tuple(range(PLAIN.layers))), PLAIN.cache),
    "table_norm": (replace(PLAIN, layer_norm_bias=True, centered_norms=True), True),
    "alibi": (replace(PLAIN, unrotated=(0, 1)), "bloom"),
    "inverse_layer_scale": (PLAIN, True),
}
# How it is written, or what a GPU is told about it: some form shows it, and the numbers of the reference may stay as they are.
WRITING = {
    "cache": (PLAIN, 44),
    "kv_balance": (PLAIN, "fast.py KV balance {}"),
    "max_timescale": (PLAIN, 1e5),
    "prefill_input": (PLAIN, "tokens"),
    "decode_input": (PLAIN, "embeddings"),
    "prefill_causal": (PLAIN, False),
    "decode_causal": (PLAIN, False),
    "split": (PLAIN, "width"),
    "rope_order": (PLAIN, "late"),
    "exact_angles": (STRETCHED, True),
    "mean_by_sum": (PLAIN, True),
    "passing_norm": (PLAIN, True),
    "input_width": (VECTORS, WIDE.input_width),
    "token_lift": (PLAIN, (3, False)),
}
FOLLOW = {"theta": {"max_timescale": 0.0}, "head_dim": {"q_scale": 0.0}}  # 0 = these are to follow the changed field


@lru_cache
def graph(config, form):
    return write_graph(config, form, (4,), front_of(config))


def numbers(config):
    """What the reference gives for four tokens from position 5 on: keys and values of every layer, and the scores."""
    c = config
    stand_ins = Weights({name: size if len(size) == 2 else (1, *size) for name, size in shapes(c).items()})
    weight = lambda name: random(name, (c.cache, c.head_dim)) if name in ("cos", "sin") else stand_ins(name)
    before = lambda name: lambda layer, *_: random(f"{name} {layer}", (c.kv_heads, c.cache, c.head_dim))
    places, allowed = np.arange(5, 9), np.tril(np.ones((4, c.cache), bool), 5)
    front, rows = front_of(c), random("h", (4, c.input_width or c.hidden)) * SMALL
    h, handed = front.values(rows, places) if front else (rows, {})
    *layers, scores = decoder(c, weight, h, places, places, allowed, before("k"), before("v"), **handed)
    return [x for pair in layers for x in pair] + [scores]


def alike(a, b):
    return len(a) == len(b) and all(x.shape == y.shape and np.abs(x - y).max() < 1e-6 for x, y in zip(a, b))


class Fields(unittest.TestCase):
    def test_every_field_is_listed_here(self):
        # activation_note tells a GPU how to compute. Without experts no operator depends on it. Compressed attention has one KV head:
        # test_latent_logits covers its applicable forms. test_places proves the graphs that are told where a picture's tokens stand:
        # their prompts take more numbers than `numbers` makes.
        self.assertEqual({f.name for f in fields(Config)}, {*MODEL, *WRITING, "activation_note", "latent", "places", "consecutive_places"})

    def test_the_graph_changes(self):
        for name, (config, value) in (MODEL | WRITING).items():
            changed = replace(config, **{name: value}, **FOLLOW.get(name, {}))
            forms = list(FORMS)
            if name == "kv_scales":
                with self.assertRaisesRegex(ValueError, "cache.operator"):
                    graph(changed, "plain")
                forms.remove("plain")
            same = [form for form in forms if graph(config, form) == graph(changed, form)]
            with self.subTest(field=name, same_graph_in=same):
                self.assertTrue(not same if name in MODEL else len(same) < len(FORMS))

    def test_the_reference_changes(self):
        for name, (config, value) in MODEL.items():
            with self.subTest(field=name):
                self.assertFalse(alike(numbers(config), numbers(replace(config, **{name: value}, **FOLLOW.get(name, {})))))


if __name__ == "__main__":
    unittest.main()

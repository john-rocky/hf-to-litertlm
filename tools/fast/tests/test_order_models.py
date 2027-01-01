"""Check each graph before and after ordering, including all intermediate results."""
import unittest
import zlib
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import bailing, forms, hf_config, simulate
from fast.container import Source
from fast.decoder import write_graph
from fast.moe import Projection
from fast.old_graph import Model
from fast.order_check import compare
from fast.order_file import transform
from fast.record import MambaConfig
from fast.rewrite import without_precision
from tests.test_original import BASE, OWN


def examples():
    for name in hf_config.TYPES:
        settings = BASE | {"model_type": name} | OWN.get(name, {})
        settings["architectures"] = [hf_config.TYPES[name].name]
        if settings["model_type"] != name:
            settings = hf_config.settled(settings)
        c = hf_config.to_config({k: v for k, v in settings.items() if v is not None}, 84)
        c = replace(c, prefill_input="tokens")
        if c.mixture:
            c = replace(c, mixture=replace(c.mixture, bits=4))
        form, _ = forms.choose(c, name, 4)
        if name == bailing.KIND:  # as in the command model
            bailing.forms_for(form, [])
        yield name, c, without_precision(form)
        if name == "qwen3_5_moe_text":
            m = replace(c.mixture, inside=3, chosen=8, block=32)
            extra = dict(router="with_gate", experts="with_dense")
            yield "joined with dense and rank", replace(c, mixture=m, gate_groups=("zba",)), dict(prompt=extra, decode=extra | dict(choice="by_rank"))
    for parallel in (False, True):
        c = MambaConfig(layers=3, hidden=64, heads=4, kv_heads=2, head_dim=16, ffn=96, vocab=128,
                        cache=64, theta=10000., norm_eps=1e-5, mamba_heads=2, mamba_width=16, state_size=32,
                        parallel_attention=parallel, conv_layers=(0, 1, 2) if parallel else (0, 1))
        yield "parallel Mamba" if parallel else "Mamba", c, "published"
    from tests.test_plain_mixtures import config
    yield "ungated", config(), "published"
    from tests.test_awake import config as long_prompt, ON
    yield "awake", long_prompt(), {"prompt": ON}


def evaluate(raw, name, dtype, vocab):
    call = Model(Source(raw)).signature(name)
    graph = call.graph
    results = {}
    original = simulate.number_type

    def numbers(t):
        return dtype if t.type.startswith("FLOAT") else original(t)

    def random(name, shape):
        return np.random.default_rng(zlib.crc32(name.encode())).standard_normal(shape, dtype=dtype)

    def weights(t):
        if not t.name.startswith("weight:"):
            return None
        if t.name.endswith("_codes"):
            return Projection(t.name, t.shape)
        if t.name.endswith("_scales"):
            return np.ones((t.shape[1], t.shape[-1]), dtype)
        value = random(t.name, t.shape) * dtype(.01)
        if t.name.endswith("norm"):
            value += 1
        if t.name.endswith("rate"):
            value = -np.abs(value)
        return value

    def given(t):
        if t.type == "BOOL":
            return np.ones(t.shape, "?")
        if t.type == "INT32":
            ids = np.arange(np.prod(t.shape), dtype="i4").reshape(t.shape)
            return ids % vocab if t is call.inputs.get("tokens") else ids
        return random(t.name, t.shape) * dtype(.01)

    def watch(t, x):
        if x.dtype.kind == "f" and x.dtype != dtype:
            raise AssertionError((name, t.name, t.index, x.dtype))
        if not np.isfinite(x).all():
            raise AssertionError((name, t.name, t.index))
        results[t.index] = x.tobytes()

    with patch.object(simulate, "number_type", numbers), patch.object(simulate, "random", random):
        simulate.run(graph, list(map(given, graph.inputs)), weights, watch=watch)
    return results


class Models(unittest.TestCase):
    def test_graphs(self):
        for kind, config, form in examples():
            with self.subTest(kind=kind):
                raw = write_graph(config, form, (512,) if kind == "awake" else (8,))
                ordered, counts = transform(raw, verify=False)
                self.assertTrue(compare(raw, ordered))
                print(kind, counts, flush=True)
                for name, (before, after) in counts.items():
                    self.assertLessEqual(after, before)
                    for dtype in (np.float32, np.float64):
                        first = evaluate(raw, name, dtype, config.vocab)
                        second = evaluate(ordered, name, dtype, config.vocab)
                        self.assertTrue(first)
                        self.assertEqual([i for i in first if first[i] != second.get(i)], [], (name, dtype))

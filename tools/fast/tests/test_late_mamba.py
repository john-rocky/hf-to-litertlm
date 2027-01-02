"""Drafts beside Mamba layers. Run with python -m unittest tests.test_late_mamba."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafted import DFLASH, DSPARK, LANGUAGE, made

from fast import contract, late, late_mamba
from fast.container import Source
from fast.errors import Differs, Refused
from fast.old_graph import Model
from fast.prove import Weights
from fast.prove_drafts import prove_drafts, stand_ins
from fast.read_hf import shapes
from fast.record import MambaConfig, NemotronConfig

COMMON = dict(layers=4, hidden=64, kv_heads=2, head_dim=16, ffn=96, vocab=1300, cache=68, theta=1e4, norm_eps=1e-6,
              prefill_input="tokens", decode_input="tokens", mamba_heads=4, mamba_width=32, state_size=16, groups=2)
NEMOTRON = NemotronConfig(**COMMON, heads=4, blocks=tuple("M-*M"))
FALCON = MambaConfig(**COMMON, heads=4, conv_layers=(0, 1, 2, 3), parallel_attention=True, mamba_norm=False)


def weights(c):
    found = shapes(c)
    if not c.blocks:
        h, n, width = c.mamba_heads, c.channels, c.mamba_heads * c.mamba_width
        role = dict(mamba=(width + n + h, c.hidden), mo=(c.hidden, width), filter=(4, n), dt_bias=(h,), conv_bias=(n,), skip=(h,), rate=(h,))
        found = shapes(replace(LANGUAGE, cache=c.cache)) | {f"{i}.{name}": shape for i in c.conv_layers for name, shape in role.items()}
    return Weights({name: (1, int(np.prod(shape))) if len(shape) == 1 or name.endswith(".filter") else shape for name, shape in found.items()})


def prove(c=NEMOTRON, d=DSPARK, drafts=3, check="one_operator", lengths=(16,), form="max"):
    graph = made(c, d, drafts, form, check, lengths)
    worst = prove_drafts(graph, c, d, drafts, stand_ins(weights(c), d))
    if faults := contract.broken(Model(Source(graph))):
        raise AssertionError(faults)
    return worst


class LateMamba(unittest.TestCase):
    def test_blocks(self):
        for drafts in (1, 4):
            with self.subTest(drafts=drafts):
                prove(drafts=drafts)
        prove(replace(NEMOTRON, mamba_width=80))
        prove(d=replace(DFLASH, taps=(1, 3)), lengths=(16, 32))

    def test_beside_attention(self):
        prove(FALCON, lengths=(16,))

    def test_most_drafts(self):
        prove(replace(NEMOTRON, cache=128), replace(DSPARK, block=8), drafts=6)

    def test_last_layers(self):
        """A draft model can read behind the last layer with a cache, or from a model without attention."""
        for blocks in ("M*M-", "M-M-"):
            with self.subTest(blocks=blocks):
                prove(replace(NEMOTRON, blocks=tuple(blocks)), replace(DSPARK, taps=(0, 3)))
        prove(replace(NEMOTRON, blocks=tuple("-M*M")), replace(DSPARK, taps=(1, 3)))

    def test_experts(self):
        from fast import plain_experts
        from fast.hf_config import to_config
        from test_nemotron import settings
        from test_nemotron_experts import EXPERTS

        c = to_config(settings("MEM*EM-E", 2) | EXPERTS, 96)
        c = replace(c, prefill_input="tokens", decode_input="tokens")
        d = replace(DSPARK, config=replace(DSPARK.config, hidden=c.hidden, vocab=c.vocab, cache=c.cache), mask=7, taps=(1, 7))
        for inside in (0, 4):  # the dense part apart, or as four more experts
            with self.subTest(inside=inside):
                c = replace(c, mixture=replace(c.mixture, inside=inside))
                graph = made(c, d, 4, "max", "one_operator", (16,))
                found = weights(c)
                plain_experts.stand_ins(c, found)
                self.assertLess(prove_drafts(graph, c, d, 4, stand_ins(found, d)), 1e-6)

    def test_faults(self):
        """Each part that a pass has to put off or to take back is left out once."""
        skip, factors, count = late_mamba.EMPTY, late.prefix_factors, late.LateDrafted.count

        def together(g, decay, width):
            return factors(g, g.multiply(decay, g.number(.5)), width)

        def one_more(self, w):
            return self.g.add(count(self, w), self.g.integers([1]))

        for what in (mock.patch.object(late_mamba, "EMPTY", 0), mock.patch.object(late, "prefix_factors", together),
                     mock.patch.object(late.LateDrafted, "count", one_more)):
            with what, self.assertRaises(Differs):
                prove()
        self.assertEqual(skip, late_mamba.EMPTY)


if __name__ == "__main__":
    unittest.main()

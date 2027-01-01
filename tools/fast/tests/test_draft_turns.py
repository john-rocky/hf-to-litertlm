"""Branch inside a verifier block and compare each continuation with a fresh reading."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from fast import draft_settings, drafter, pass_proof, plain_experts, prove_states, read_hf
from fast.container import Source
from fast.dflash2_settings import with_kernels
from fast.hf_config import to_config
from fast.look_ahead import layer
from fast.prove import Weights
from fast.prove_drafts import Model, Passes, Reply, stand_ins
from fast.prove_new import ExpertWeights, as_the_graph_holds_it
from tests import test_late_convolution as short, test_draft_lfm_moe as experts, test_pass_drafts as visits
from tests.test_drafted import made
from tests.test_late import weights
from tests.test_picture_drafts import QWEN


def looped(folder):
    old = read_hf.read_model(visits.write_original(folder, "dory2"), 96)
    c = as_the_graph_holds_it(old.config)
    c = replace(c, norm_eps=float(np.float32(c.norm_eps)))
    draft = visits.write_drafter(folder / "draft", visits.SETTINGS, c)
    d = with_kernels(drafter.Checkpoint(draft, drafter.read_settings(draft, c)))
    numbers = Weights({k: w.shape for k, w in (old.weights | old.vectors).items()})
    read = pass_proof.stand_ins(numbers)
    numbers.made.update({k: read(k) for k in numbers.shapes})
    return c, d, stand_ins(numbers, d)


def routed():
    c = replace(to_config(experts.SETTINGS, 96), prefill_input="tokens", decode_input="tokens")
    settings = experts.DSPARK | dict(num_hidden_layers=2, layer_types=["full_attention"] * 2,
                                     dflash_config=dict(mask_token_id=7, target_layer_ids=[0, 2]))
    d = drafter.configured(draft_settings.read(settings, c), c)
    sizes = {k: (1, int(np.prod(s))) if len(s) == 1 or k.endswith(".filter") else s for k, s in read_hf.shapes(c).items()}
    numbers = ExpertWeights(sizes, {"head": "embed"}).quiet(c)
    plain_experts.stand_ins(c, numbers)
    return c, d, stand_ins(numbers, d)


def picture():
    c, d = QWEN, layer(QWEN, True)
    numbers = stand_ins(weights(c, True), d).quiet(c)
    for i in c.conv_layers:
        numbers.made[f"{i}.rate"] = -np.exp(numbers(f"{i}.a_log"))
    return c, d, numbers


def branch(p, at, words):
    # Drop even correct drafts after the stop. Rebuild only the reference state.
    p.tokens[at:] = words
    p.reply = Reply(p.c, p.weights, p.d.taps, p.c.cache)
    p.states.clear()
    p.advance(at)
    p.second = at


def session(c, d, numbers, count=3):
    graph = Model(Source(made(c, d, count, "max", "pairs", (4, 16))))
    return Passes(graph, "prefill_16", c, d, count, numbers)


class Turns(unittest.TestCase):
    def cases(self):
        yield "short", session(short.BASE, short.DRAFT, short.weights(short.BASE).quiet(short.BASE), 6)
        yield "experts", session(*routed(), 8)
        yield "picture", session(*picture())
        with tempfile.TemporaryDirectory() as folder:
            yield "looped", session(*looped(Path(folder)))

    def test_two_conversations(self):
        for kind, a in self.cases():
            with self.subTest(kind=kind):
                b = Passes(a.model, a.prompt, a.c, a.d, a.drafts, a.weights)
                b.tokens[0] += 1
                for p in (a, b):
                    p.one("prefill_4", 0)
                    p.one(p.prompt, 4)
                    p.one("decode", 11)
                    p.one("verify", 12, p.drafts)
                for p, cut in ((b, 13), (a, 15)):
                    if p.pictures:
                        before = {k: p.caches[k].copy() for k in p.c.place_ports}
                        p.pictures = prove_states.Pictures(p, (1, 6, cut))
                        p.caches.update(before)
                        p.pictures.prefilled[:11] = True
                    branch(p, cut, [4, 7, 9, 3, 5])
                    p.one("prefill_4", cut, piece=2)
                    p.one(p.prompt, cut + 2)
                    p.one("verify", cut + 5, 1)
                    p.one("decode", cut + 7)

    def test_cache_end(self):
        for kind, p in self.cases():
            with self.subTest(kind=kind):
                p.one(p.prompt, 0)
                at = 11
                p.second = p.c.cache - 6
                while at < p.c.cache - 6 - p.w:
                    at = p.one("verify", at, p.drafts)
                while at < p.c.cache - 6:
                    at = p.one("decode", at)
                branch(p, at, [9, 8, 7, 6, 5])
                p.one(p.prompt, at)
                p.one("decode", at + 5)

    def test_restore_earlier_turn(self):
        p = session(short.BASE, short.DRAFT, short.weights(short.BASE).quiet(short.BASE))
        p.one(p.prompt, 0)
        p.one("decode", 11)
        p.one("verify", 12, 3)
        saved = {k: v.copy() for k, v in p.caches.items()}
        states = {k: v.copy() for k, v in p.memory.values.items()}
        pending = p.pending
        p.one("decode", 16)
        p.one("verify", 17, 1)
        p.caches.update(saved)
        p.memory.values, p.pending = states, pending
        branch(p, 13, [3, 7, 9, 10, 5])
        p.one("prefill_4", 13)
        p.one(p.prompt, 17)
        p.one("decode", 18)

    def test_looped_zero_in_decode(self):
        with tempfile.TemporaryDirectory() as folder:
            p = session(*looped(Path(folder)))
            p.tokens = [124, 0, 97, 92, 100, 66, 17, 107, 58, 64, 48, 70]
            p.one("prefill_4", 0, piece=1)
            p.one("decode", 1)
            p.one(p.prompt, 2)
            p.one("decode", 11)

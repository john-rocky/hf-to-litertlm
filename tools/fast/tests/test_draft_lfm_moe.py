"""LFM2.5 with four of 32 experts and its five-layer DSpark."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_draft_source, check_drafts, draft_settings, drafted, drafter, late, moe_layer, padded, plain_experts, prove_drafts, read_hf, read_lm
from fast.check_file import File
from fast.errors import Differs, Refused
from fast.graph import BOOL, INT32, OP
from fast.hf_config import to_config
from fast.prove_new import ExpertWeights
from tests.draft_fixture import DraftCase
from tests.router_files import checkpoint
from tests.test_draft_experts import exchange
from tests.test_drafter import write_drafter
from tests.test_lfm2_moe import SETTINGS
from tests.test_original import LFM, LFM2_ATTENTION, short

ATTENTION = (2, 6, 10, 14, 18, 21)
LAYERS = ["full_attention" if i in ATTENTION else "conv" for i in range(24)]
LANGUAGE = SETTINGS | dict(num_hidden_layers=24, layer_types=LAYERS, num_experts=32, routed_scaling_factor=1.,
                           tie_word_embeddings=True, num_key_value_heads=1)
DSPARK = dict(
    architectures=["Lfm2DSparkDraftModel"], model_type="qwen3", hidden_size=64, intermediate_size=192,
    num_attention_heads=4, num_key_value_heads=1, head_dim=16, vocab_size=259, num_hidden_layers=5,
    layer_types=["full_attention"]*5, rms_norm_eps=1e-5, rope_theta=5_000_000., rope_is_neox_style=False,
    block_size=9, markov_rank=256, markov_head_type="vanilla", enable_confidence_head=True,
    dflash_config=dict(mask_token_id=7, target_layer_ids=list(ATTENTION[:5]), num_target_layers=24),
)


def language(folder):
    folder.mkdir()
    random = np.random.default_rng(42)
    shapes = {"model.embed_tokens.weight": (259, 64), "model.embedding_norm.weight": (64,)}
    attention = LFM2_ATTENTION | {f"self_attn.{k}_proj.weight": (16, 64) for k in "kv"}
    experts = {
        "operator_norm.weight": (64,), "ffn_norm.weight": (64,),
        "feed_forward.gate.weight": (32, 64), "feed_forward.expert_bias": (32,),
        **{f"feed_forward.experts.{e}.w{j}.weight": (64, 32) if j == 2 else (32, 64)
           for e in range(32) for j in (1, 2, 3)},
    }
    for i, kind in enumerate(LAYERS):
        layer = (short(3) if kind == "conv" else attention) | (LFM if i < 2 else experts)
        shapes.update({f"model.layers.{i}.{k}": v for k, v in layer.items()})
    weights = {k: random.normal("norm" in k, .1, v).astype("<f4") for k, v in shapes.items()}
    bias = np.random.default_rng(46)  # exposes accumulated rounding at the first convolution after layer 10
    for key, x in weights.items():
        if key.endswith("expert_bias"):
            x[:] = bias.normal(0, .1, x.shape)
        elif x.ndim == 2:
            x *= .4
    checkpoint(folder, LANGUAGE, weights)
    return folder


def dspark(folder, c):
    return write_drafter(folder, DSPARK, c, **{"confidence_head.proj.weight": np.ones((1, 320), "f4"),
                                               "confidence_head.proj.bias": np.zeros(1, "f4")})


class Published(DraftCase):
    def test_file(self):
        source = language(self.work / "language")
        old = self.build(source, "base.litertlm", "--bits", 4, "--output-bits", 8, "--prompt-lengths", "16", context=256)
        base = read_lm.read(old)
        c = base.config
        self.assertEqual(c.expert_layers, tuple(range(2, 24)))
        self.assertEqual(c.conv_layers, tuple(i for i in range(24) if i not in ATTENTION))
        self.assertEqual(base.matrices["embed"].identity, base.matrices["head"].identity)
        self.refused(draft_settings.LFM_DRAFT, old=old, drafter=source)
        # Run with all 256 slots. The shortened cache uses other starting values
        # and used to miss the failure of layer 11 after the tenth token.
        prompt, decode = (base.model.signature(name) for name in ("prefill_16", "decode"))
        full, half = padded.prove_padded(prompt, decode, c, *base.stand_ins())
        self.assertLess(full, 1e-11)
        self.assertLess(half, .1)

        d = dspark(self.work / "draft", c)
        new, report, _ = self.write(old, d, "--drafts", 8, "--no-gpu")
        self.assertEqual(report["drafts"]["reads_layers"], list(ATTENTION[:5]))
        self.assertEqual(report["drafts"]["for_each_pass"], 8)
        self.assertEqual([x["passed"] for x in report["test"]["checks"]], [True, True, True, None, None])
        file = File(new)
        self.assertEqual(check_draft_source.compare_weights(File(old), file, base), len(base.matrices))
        graph = file.decoder
        places = {}
        for name in graph.signatures:
            for t in graph.subgraph(name).tensors:
                if t.name in (b"embed", b"head") or b".expert_" in t.name:
                    key = t.name.replace(b"head", b"embed")
                    self.assertEqual(places.setdefault(key, graph.place(t)), graph.place(t), t.name)
        self.assertIn(b"embed", places)
        self.assertIn(b"11.expert_down_codes", places)
        self.assertIn(b"11.expert_down_scales", places)

        original, problem, _ = check_drafts.ask(old, "cpu", 1, "off")
        self.assertIsNone(problem)
        self.assertTrue(any(row["tokens"] for row in original))
        for mode in ("off", "on"):
            rows, problem, _ = check_drafts.ask(new, "cpu", 1, mode)
            if problem is not None:
                self.assertTrue(file.only_on_a_gpu)
                self.assertIn("requires one of [gpu] but Main backend is CPU", str(problem))
            else:
                self.assertEqual([(r["tokens"], r["stop"]) for r in rows], [(r["tokens"], r["stop"]) for r in original])


class Graphs(unittest.TestCase):
    def setUp(self):
        c = to_config(LANGUAGE, 96)
        self.c = replace(c, prefill_input="tokens", decode_input="tokens")
        self.d = drafter.configured(draft_settings.read(DSPARK, c), c)

    def proof(self, count, draft=None):
        d, c = draft or self.d, self.c
        sizes = {k: (1, int(np.prod(s))) if len(s) == 1 or k.endswith(".filter") else s for k, s in read_hf.shapes(c).items()}
        weights = ExpertWeights(sizes, {"head": "embed"}).quiet(c)
        plain_experts.stand_ins(c, weights)
        graph = drafted.write_drafted(c, "max", (16,), d, count, "pairs")
        return prove_drafts.prove_drafts(graph, c, d, count, prove_drafts.stand_ins(weights, d))

    def test_widths(self):
        for count in (1, 3, 4, 6):  # the file test runs the full proof at eight
            with self.subTest(count=count):
                self.assertLess(self.proof(count), 1e-9)

    def test_other_drafters(self):
        from tests.test_dflash2 import D, DFLASH
        self.c = replace(to_config(SETTINGS, 96), prefill_input="tokens", decode_input="tokens")
        for d in (DFLASH, D):
            with self.subTest(kind=d.kind):
                self.assertLess(self.proof(3, replace(d, config=replace(d.config, cache=96, vocab=self.c.vocab))), 1e-9)

    def test_parent(self):
        with self.assertRaisesRegex(Refused, "look-ahead"):
            draft_settings.check_lfm_source({"made_from": "maker/parent@revision"}, "maker/parent")

    def test_wrong_rows(self):
        count = late.LateDrafted.count

        def keep_all(call, w):
            n = count(call, w)
            if call.kind != "verify":
                return n
            # A pending pass always commits all rows, even after rejection.
            g = call.g
            return g.multiply(g.cast(g.op(OP.GREATER, [n, g.integers([0])], [1], BOOL), INT32), g.integers([w]))

        with patch.object(late.LateDrafted, "count", keep_all), self.assertRaisesRegex(Differs, "row count"):
            self.proof(8)
        with patch.object(moe_layer, "choose", exchange(moe_layer.choose)), self.assertRaisesRegex(Differs, "expert choices"):
            self.proof(4)

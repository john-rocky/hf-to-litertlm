"""Draft models beside short convolutions, with a tied table and neighbouring rotary pairs."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range, check_draft_source, drafter, metadata, pack, quantize, read_hf, read_lm, spread
from fast.check_file import File
from fast.container import Container
from fast.decoder import write_graph
from fast.errors import Refused
from tests.draft_fixture import DraftCase, original_at
from tests.test_drafter import write_drafter

N, WIDTH, HEADS, KEYS, VOCAB = 256, 8, 32, 8, 128
LAYERS = ["conv", "full_attention", "conv", "full_attention", "conv"]
THETA = 10_000_000.
SETTINGS = dict(
    architectures=["Lfm2DSparkDraftModel"], model_type="qwen3", hidden_size=N, intermediate_size=3*N,
    num_attention_heads=HEADS, num_key_value_heads=KEYS, head_dim=WIDTH, vocab_size=VOCAB,
    num_hidden_layers=2, layer_types=["full_attention"]*2, rms_norm_eps=1e-5,
    rope_theta=THETA, rope_is_neox_style=False, block_size=9, markov_rank=32,
    markov_head_type="vanilla", enable_confidence_head=True,
    dflash_config=dict(mask_token_id=7, target_layer_ids=[1, 3], num_target_layers=len(LAYERS)),
)


def original(folder):
    random = np.random.default_rng(42)
    shapes = {"model.embed_tokens.weight": (VOCAB, N), "model.embedding_norm.weight": (N,)}
    for i, kind in enumerate(LAYERS):
        layer = {"operator_norm.weight": (N,), "ffn_norm.weight": (N,), "feed_forward.w1.weight": (2*N, N),
                 "feed_forward.w2.weight": (N, 2*N), "feed_forward.w3.weight": (2*N, N)}
        if kind == "conv":
            layer.update({"conv.in_proj.weight": (3*N, N), "conv.conv.weight": (N, 1, 3), "conv.out_proj.weight": (N, N)})
        else:
            layer.update({f"self_attn.{k}_proj.weight": (h*WIDTH, N) for k, h in zip(("q", "k", "v", "out"), (HEADS, KEYS, KEYS, HEADS))})
            layer.update({f"self_attn.{k}_layernorm.weight": (WIDTH,) for k in "qk"})
        shapes.update({f"model.layers.{i}.{k}": v for k, v in layer.items()})
    weights = {k: random.normal(len(v) == 1, 0.04, v).astype("<f4") for k, v in shapes.items()}
    return original_at(folder, "language", "lfm2", weights, tie_word_embeddings=True, hidden_size=N, intermediate_size=2*N,
                       num_attention_heads=HEADS, num_key_value_heads=KEYS, num_hidden_layers=len(LAYERS), layer_types=LAYERS,
                       rope_theta=None, rope_parameters=dict(rope_theta=THETA, rope_type="default"))


def pair(folder):
    source = original(folder)
    model = spread.turned(read_hf.read_model(source, 96))[0]
    c = replace(model.config, prefill_input="tokens", decode_input="tokens")
    old = folder / "base.litertlm"
    with ThreadPoolExecutor(1) as pool:
        weights = dict(quantize.rounded(model.weights, 4, pool, table=4)) | model.vectors
        pack.write_file(old, write_graph(c, "max", (16, 4)), weights, metadata.describe(source, c)[0], items={"model_spread": spread.KIND})
    confidence = {"confidence_head.proj.weight": np.ones((1, N+32), "f4"), "confidence_head.proj.bias": np.zeros(1, "f4")}
    return old, write_drafter(folder / "drafter", SETTINGS, c, **confidence)


class Pair(DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.old, cls.drafter = pair(cls.folder)

    def test_file(self):
        new, report, done = self.write(self.old, self.drafter, "--no-gpu")
        self.assertIn("GPU only", done.stdout)
        self.assertLess(report["proof"]["largest_difference"], 1e-9)
        self.assertEqual(report["drafts"]["reads_layers"], [1, 3])
        self.assertTrue(report["drafts"]["spread"])
        self.assertEqual([x["passed"] for x in report["test"]["checks"]], [True, True, True, None, None])
        file = File(new)
        self.assertTrue(file.only_on_a_gpu)
        box = Container(str(new))
        section = next(s for s in box.sections if s.kind == "ExecutorMetadataProto")
        executor = metadata.ExecutorMetadata.FromString(bytes(box.data(section))).llm_executor_metadata
        self.assertEqual(executor.max_history_size, 0)
        ports = {f"kv_cache_{part}_{i}" for i in (1, 3, 5, 6) for part in "kv"}
        ports.update(f"kv_cache_c_{i}" for i in (0, 2, 4, 7, 8, 9, 10))
        self.assertCountEqual([b.decode_input_name for b in executor.state_buffers], ports)
        g = file.decoder
        for name in g.signatures:
            for side in g.ports(name):
                self.assertEqual({k for k in side if k.startswith("kv_cache_")}, ports)
                for i, shape in ((0, (1, 2, N)), (7, (1, 1, 4)), (10, (1, 5, N))):
                    self.assertEqual(tuple(g.subgraph(name).tensors[side[f"kv_cache_c_{i}"]].shape), shape)
        tensors = {x.name: x for x in g.subgraph("verify").tensors}
        self.assertEqual(g.place(tensors[b"head"]), g.place(tensors[b"embed"]))
        for key in (b"back", b"draft.back"):
            self.assertEqual(tuple(tensors[key].shape), (N, N))
        trial = report["range"].copy()
        line = check_draft_range.compare(file, np.arange(64), trial)
        self.assertTrue(trial["finite"], line)
        self.assertLess(trial["largest_half"], check_draft_range.LIMIT)
        self.assertEqual(trial["drafts"], 12)
        self.assertTrue(line.passed, line)
        stored = g.stored

        def damaged(t):
            codes = stored(t)
            if t.name == b"0.filter":
                codes = codes.copy()
                codes[0] ^= 1
            return codes

        with patch.object(g, "stored", damaged), self.assertRaisesRegex(Refused, "0.filter codes differ"):
            check_draft_source.compare_weights(File(self.old), file, read_lm.read(self.old))

    def test_neighbours(self):
        c = read_lm.read(self.old).config
        self.assertTrue(c.back_at_head)
        self.assertEqual(c.qk_norm, "before")
        d = drafter.read_settings(self.drafter, c)
        self.assertEqual(d.config.theta, THETA)
        reordered = drafter.Checkpoint(self.drafter, d)
        original = drafter.Checkpoint(self.drafter, replace(d, pairs=False))
        order = np.arange(WIDTH).reshape(-1, 2).T.ravel()
        for role, heads in (("q", HEADS), ("k", KEYS)):
            name = f"1.{role}"
            raw = original(name).rows(0, heads*WIDTH).reshape(heads, WIDTH, N)
            np.testing.assert_array_equal(reordered(name).rows(1, heads*WIDTH-2), raw[:, order].reshape(-1, N)[1:-1])
            np.testing.assert_array_equal(reordered.row(name+"n"), original.row(name+"n")[order])

    def test_refusals(self):
        for width, vocab in ((2*N, VOCAB), (N, 2*VOCAB)):
            config = self.work / f"d{width}"
            config.mkdir()
            (config / "model.safetensors").hardlink_to(self.drafter / "model.safetensors")
            (config / "config.json").write_text(json.dumps(SETTINGS | dict(hidden_size=width, vocab_size=vocab)))
            self.refused(f"This tool has no form for the draft model: hidden_size and vocab_size say it is made for a model with {width} numbers a token and {vocab} tokens, "
                         f"and this one has {N} and {VOCAB}.", drafter=config)
        config = self.work / "absent"
        config.mkdir()
        (config / "model.safetensors").hardlink_to(self.drafter / "model.safetensors")
        taps = SETTINGS["dflash_config"] | dict(target_layer_ids=[1, 5])
        (config / "config.json").write_text(json.dumps(SETTINGS | dict(dflash_config=taps)))
        self.refused("This tool has no form for the draft model: target_layer_ids or aux_hidden_state_layer_ids says it reads the layers [1, 5] of a model that has 5.",
                     drafter=config)

    def test_cannot_restore_an_earlier_turn(self):
        box = Container(self.old)
        parts = []
        for section in box.sections:
            data = bytes(box.data(section))
            if section.kind == "ExecutorMetadataProto":
                meta = metadata.ExecutorMetadata.FromString(data)
                meta.llm_executor_metadata.max_history_size = 1
                data = meta.SerializeToString()
            parts.append((section.number, section.items, lambda d=data: (d,)))
        old = self.work / "history.litertlm"
        pack.write_sections(old, parts, box.system)
        self.refused("This tool has no form for the file with a draft model: a short convolution cannot restore earlier turns. "
                     "Use a decoder with max_history_size set to zero.", old=old)


class Flash(DraftCase):
    def test_dflash(self):
        from tests.draft_fixture import drafter_at

        old = self.build(original_at(self.work, "language", "lfm2"), "base.litertlm", "--bits", 4, context=80)
        folder = drafter_at(self.work, "dflash", "dflash")
        new, report, _ = self.write(old, folder, "--no-test", "--drafts", 6, "--path", "metal")
        self.assertTrue(File(new).only_on_a_gpu)
        self.assertEqual(report["drafts"]["kind"], "dflash")
        self.assertEqual(report["drafts"]["check"], "rows")
        paired = self.work / "paired"
        paired.mkdir()
        with patch.object(self, "work", paired):
            _, pairs, _ = self.write(old, folder, "--no-test", "--drafts", 6, "--path", "metal", "--form", "verify:attention.pairs")
        self.assertEqual(pairs["drafts"]["check"], "pairs")

    def test_dflash2(self):
        from tests.draft_fixture import LANGUAGE
        from tests.test_dflash2 import SMALL

        old = self.build(original_at(self.work, "language", "lfm3"), "base.litertlm", "--bits", 8, context=96)
        folder = write_drafter(self.work / "dflash2", SMALL | dict(vocab_size=VOCAB, rope_is_neox_style=False), LANGUAGE)
        new, report, _ = self.write(old, folder, "--no-test")
        self.assertTrue(File(new).only_on_a_gpu)
        self.assertEqual(report["drafts"]["kind"], "dflash2")
        self.assertEqual(report["drafts"]["for_each_pass"], 5)

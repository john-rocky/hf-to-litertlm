"""Flint with a two-layer block drafter, including the first eviction and a rewind."""
import tempfile
import unittest
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_drafts, draft_lengths, drafted, drafting, plain_experts, prove_drafts, prove_verify, prove_windows
from fast.check_file import File
from fast.container import Source
from fast.errors import Differs, Refused, Unusable
from fast.find_model import find_model
from fast.hf_config import to_config
from fast.lengths import short_cache
from fast.prove import Weights
from fast.read_hf import shapes
from tests import test_dflash2 as second, test_draft_kinds as kinds, test_original as source
from tests.test_flint import SETTINGS


def language(layers, slots, window):
    full = [i for i in range(layers) if i < 2 or i % 4 == 1 or i == layers - 1]
    changes = dict(num_hidden_layers=layers, num_attention_heads=16, sliding_window=window, no_rope_layer_indices=full)
    c = to_config(SETTINGS | changes, slots)
    return replace(c, prefill_input="tokens", decode_input="tokens"), changes


def tensors(c):
    rng = np.random.default_rng(42)
    data = {k: v for k, v in source.tensors("flint").items() if not k.startswith("model.layers.")}
    attention = source.FLINT | {"self_attn.sinks": (16,), "self_attn.q_proj.weight": (256, 64), "self_attn.o_proj.weight": (64, 256)}
    for i in range(c.layers):
        block = attention | (source.FEED if i < 2 else source.FLINT_EXPERTS)
        for key, shape in block.items():
            name = key.replace("self_attn.sinks", "self_attn.softmax_offset")
            data[f"model.layers.{i}.{name}"] = rng.normal(float("norm" in key), .06, shape).astype("<f4")
    return data


def pair(c, window=2048, taps=(0, 1)):
    d = replace(second.D, taps=taps, config=replace(second.D.config, heads=8, kv_heads=2, vocab=c.vocab, cache=c.cache),
                causal=(False, False), windows=(window, window), state=256)
    weights = Weights({name: (1, size[0]) if len(size) == 1 else size for name, size in shapes(c).items()})
    plain_experts.stand_ins(c, weights)
    return d, prove_drafts.stand_ins(weights, d)


class Flint(unittest.TestCase):
    def test_schedule(self):
        c, _ = language(49, 4032, 513)
        self.assertEqual(c.unrotated, (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48))
        self.assertEqual(c.window_layers, tuple(i for i in range(49) if i not in c.unrotated))
        self.assertEqual(c.expert_layers, tuple(range(2, 49)))
        self.assertEqual(c.shared_layers, c.expert_layers)
        d, weights = pair(c, taps=(5, 15, 26, 36, 46))
        self.assertEqual((c.heads // c.kv_heads, d.config.heads // d.config.kv_heads), (8, 4))
        model = draft_lengths.Model(Source(drafted.write_drafted(c, "max", (16,), d, 5)))
        draft_lengths.check(model, c, d, 5)
        prove_verify.trial(model.signature("verify"), c, d, weights, 511, 6, prove_drafts.tolerance(c), kept=3)
        write = next(o for o in model.signature("verify").graph.operators
                     if o.kind == "odml.cache_update" and o.inputs[3].name == "kv_cache_k_2")
        with patch.dict(write.attributes, cache_size=597), self.assertRaisesRegex(Refused, "kv_cache_k_2.*4032"):
            draft_lengths.check(model, c, d, 5)

    def test_sink(self):
        c, _ = language(4, 4032, 513)
        d, weights = pair(c)
        self.assertEqual(short_cache(c, 16), {4032: 596})
        graph = drafted.write_drafted(c, "max", (64, 16), d, 5)
        prove_drafts.prove_drafts(graph, c, d, 5, weights)
        model = draft_lengths.Model(Source(graph))
        op = next(o for o in model.signature("verify").graph.operators if o.kind == "SOFTMAX")
        self.assertEqual(op.outputs[0].shape[-1], 4033)
        op.outputs[0].shape = (*op.outputs[0].shape[:-1], 597)
        with self.assertRaisesRegex(Refused, "sink"):
            draft_lengths.check(model, c, d, 5)

    def test_file(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old, new = folder / "base.litertlm", folder / "new.litertlm"
        c, changes = language(9, 384, 19)
        source.write_original(folder, "flint", tensors(c), **changes)
        code, log = source.run_model(folder, old, "--bits", 4, "--threads", 1, "--context", c.cache, "--prompt-lengths", "64,16")
        self.assertEqual(code, 0, log)
        settings = second.SMALL | dict(vocab_size=c.vocab, num_attention_heads=8, target_layer_ids=[1, 2, 4, 5, 7],
                                       layer_types=["sliding_attention"] * 2, sliding_window=40, is_causal=False)
        path = second.write_drafter(folder / "draft", settings, c)
        args = kinds.arguments(old, path, new, "--no-gpu", "--original", str(folder))
        saved = find_model(str(path))
        with patch.object(drafting.Both, "_factor", side_effect=AssertionError), self.assertRaisesRegex(Unusable, "drafts"):
            drafting.Both(Namespace(**(vars(args) | {"drafts": 8})), saved)
        with self.assertRaisesRegex(Refused, "look-ahead"):
            drafting.Both(args, find_model(str(folder)))
        both = drafting.Both(args, saved)
        self.assertEqual(both.drafter.windows, (40, 40))
        both.read_weights(self.enterContext(ThreadPoolExecutor(1)))
        both.prove()
        both.write(new)
        checks = dict(islice(check_drafts.lines(both, new, args), 3))
        self.assertEqual(set(checks), {"graphs", "numbers", "range"})
        for line in checks.values():
            self.assertTrue(line.passed, line.sentence)
        layout = File(new).decoder.cache_layout
        self.assertEqual(layout.lengths, {f"kv_cache_{part}_{i}": c.cache + (8 if i >= c.layers else 0)
                                          for i in range(c.layers + 2) for part in "kv"})

    def test_wrong_rows(self):
        c, _ = language(4, 80, 17)
        d, weights = pair(c, 13)
        model = draft_lengths.Model(Source(drafted.write_drafted(c, "max", (16,), d, 3)))
        p = prove_drafts.Passes(model, "prefill_16", c, d, 3, weights)
        original, one = prove_drafts.run, p.one
        visits = []

        def trial(name, at, *args, **kwargs):
            if at < 16:
                return one(name, at, *args, **kwargs)
            visits.append((name, at))
            signature = model.signature(name)
            width = signature.inputs["input_pos"].shape[0]
            before, committed = p.caches.copy(), p.states[at]
            port = "kv_cache_v_2" if len(visits) % 2 else "kv_cache_k_4"
            if name == "verify" and "_k_" in port:
                width += d.rows(p.drafts)

            def run(graph, inputs, *a, watch, **kw):
                def change(t, value):
                    if t is signature.outputs[port]:
                        rows = np.moveaxis(value, 3 if "_v_" in port else 2, 0)
                        if fault == "extra":
                            rows[at + width] += 1
                        elif fault == "missing":
                            rows[at] = 0
                        else:
                            rows[[at, at + 1]] = rows[[at + 1, at]]
                    watch(t, value)
                return original(graph, inputs, *a, watch=change, **kw)

            for fault in ("extra", "missing", "shifted"):
                with self.subTest(call=len(visits), fault=fault), patch.object(prove_drafts, "run", run):
                    with self.assertRaisesRegex(Differs, rf"position {at}\b|outside rows {at} "):
                        one(name, at, *args, **kwargs)
                p.caches.update(before)
                p.states[at] = committed  # a pass accepting every row drops its starting state
            return one(name, at, *args, **kwargs)

        with patch.object(p, "one", trial):
            prove_windows.crossing(p)
        self.assertEqual(visits, [("verify", 16), ("verify", 17), ("verify", 19), ("decode", 23), ("decode", 24),
                                  ("verify", 25), (p.prompt, 26), (p.prompt, 27), ("decode", 29), ("verify", 17), ("decode", 19)])

    def test_mask(self):
        c, _ = language(4, 80, 17)
        d, weights = pair(c, 31)
        model = draft_lengths.Model(Source(drafted.write_drafted(c, "max", (16,), d, 3, "pairs")))
        signature = model.signature("verify")
        for window in (30, 31, 32):
            changed = replace(d, windows=(window, window))
            def check():
                prove_verify.trial(signature, c, changed, weights, 73, 4, prove_drafts.tolerance(c), kept=2)

            if window == 31:
                check()
            else:
                with self.assertRaisesRegex(Differs, "draft attention mask"):
                    check()

    def test_padding_at_end(self):
        c, _ = language(4, 80, 79)
        d, weights = pair(c, 31)
        model = draft_lengths.Model(Source(drafted.write_drafted(c, "max", (16,), d, 3)))
        p = prove_drafts.Passes(model, "prefill_16", c, d, 3, weights)
        with patch.object(p, "one", wraps=p.one) as calls:
            prove_windows.crossing(p)
        self.assertEqual([x.args[1] for x in calls.call_args_list if x.args[0] == p.prompt], [63, 64])

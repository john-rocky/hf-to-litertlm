"""Settings that were lost or refused, and faults that a check of a finished file passed."""
import io
import pickle
import struct
import unittest
import zipfile
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_drafts, draft_file, draft_lengths, draft_search, draft_settings, drafter, eagle_settings, prove_verify, torch_zip
from fast.container import Source
from fast.draft_lengths import Model
from fast.eagle import Recurrent
from fast.errors import Differs, Refused
from fast.graph import tfl
from tests.test_draft_eagle import C, FLAT, SPEC, model
from tests.test_drafted import proved


def layer(**more):
    return SPEC | dict(transformer_layer_config=SPEC["transformer_layer_config"] | more)


class Settings(unittest.TestCase):
    def test_the_direction_of_the_library(self):
        """speculators writes `is_causal` into the layer, and true is what EAGLE 3 is."""
        self.assertEqual(model(layer(is_causal=True)), model(SPEC))
        self.assertEqual(model(FLAT | dict(sliding_window_non_causal=False)), model(FLAT))
        with self.assertRaisesRegex(Refused, "is_causal"):
            model(layer(is_causal=False))
        with self.assertRaisesRegex(Refused, "sliding_window_non_causal"):
            model(FLAT | dict(sliding_window_non_causal=True))

    def test_settings_inside_eagle_config(self):
        bare = {k: v for k, v in FLAT.items() if k not in ("rope_theta", "rope_parameters")}
        self.assertEqual(model(bare | dict(eagle_config=dict(rope_theta=500000.0))).config.theta, 500000.0)
        self.assertEqual(model(bare | dict(rope_theta=500000.0)), model(bare | dict(eagle_config=dict(rope_theta=500000.0))))
        with self.assertRaisesRegex(Refused, "two values for rope_theta"):
            model(bare | dict(rope_theta=10000.0, eagle_config=dict(rope_theta=500000.0)))

    def test_the_head_that_the_settings_deny(self):
        """An EAGLE 3 model has a token list of its own, so nothing can stand in for a head that its settings deny."""
        self.assertIs(model(FLAT | dict(has_lm_head=True)).has_head, True)
        self.assertIsNone(model(FLAT).has_head)
        for value, why in ((False, "has_lm_head must be true"), ("no", "has_lm_head must be a boolean")):
            with self.subTest(value=value), self.assertRaisesRegex(Refused, why):
                model(FLAT | dict(has_lm_head=value))

    def test_an_export_without_a_name_of_its_own(self):
        plain = {k: v for k, v in FLAT.items() if k != "target_layer_ids"} | dict(architectures=["LlamaForCausalLM"])
        self.assertTrue(eagle_settings.recognized(plain))
        self.assertTrue(eagle_settings.recognized(plain | dict(target_layer_ids=[2, 0, 1])))
        self.assertFalse(eagle_settings.recognized({k: v for k, v in plain.items() if k != "draft_vocab_size"} | dict(target_layer_ids=[2, 0, 1])))
        self.assertFalse(eagle_settings.recognized(plain | dict(target_layer_ids=[1], block_size=5)))

    def test_a_gguf_beside_the_weights(self):
        item = lambda *files: SimpleNamespace(name="maker/Model-3B-Eagle3", tags=["gguf"], files=set(files))
        for weights in ("model.safetensors", "pytorch_model.bin"):
            draft_search.check_files(item("config.json", weights, "model.gguf"))
        with self.assertRaisesRegex(Refused, "GGUF"):
            draft_search.check_files(item("config.json", "model.gguf"))

    def test_heads_that_are_no_power_of_two(self):
        wide = lambda kind: SimpleNamespace(kind=kind, config=SimpleNamespace(head_dim=96, norm_eps=1e-5))
        with patch.object(draft_settings, "count", return_value=3), patch("fast.drafted.maximum", return_value=7):
            self.assertEqual(draft_lengths.count(C, wide("eagle3"), None, 3), 3)
            with self.assertRaisesRegex(Refused, "power of two"):
                draft_lengths.count(C, wide("dspark"), None, 3)
            with self.assertRaises(Refused):
                draft_lengths.count(C, SimpleNamespace(kind="eagle3", config=SimpleNamespace(head_dim=100, norm_eps=1e-5)), None, 3)


class Graphs(unittest.TestCase):
    def test_a_vocabulary_that_is_no_multiple_of_four(self):
        for vocab in (C.vocab - 1, C.vocab - 3):
            c = replace(C, vocab=vocab)
            graph, gap = proved(c, model(FLAT | dict(vocab_size=vocab), c), 3, "max", "one_operator", (4, 16))
            self.assertLess(gap, 1e-10)
            packed = tfl.ModelT.InitFromPackedBuf(graph, 0)
            for name in ("decode", "verify"):
                s = next(s for s in packed.signatureDefs if s.signatureKey == name.encode())
                i = next(t.tensorIndex for t in s.outputs if t.name == b"logits")
                self.assertEqual(packed.subgraphs[s.subgraphIndex].tensors[i].shape[-1], C.vocab)

    def test_decode_gives_no_guesses(self):
        """The first pass of the runtime takes the guesses that decode returns. Only zeros say that there are none."""
        kept = {}

        def result(self, name, tensor):
            if name == "activations" and self.kind == "decode":
                tensor = kept["changed"] = self.g.add(tensor, self.g.constant(np.ones(self.g.shapes[tensor][-1]), [self.g.shapes[tensor][-1]]))
            return before(self, name, tensor)

        before = Recurrent.result
        with patch.object(Recurrent, "result", result), self.assertRaisesRegex(Differs, "zero activations"):
            proved(C, model(), 3)
        self.assertTrue(kept)

    def test_the_scores_take_the_same_steps(self):
        """A factor on the scores of verify alone keeps every greedy answer, and changes each probability."""
        from fast.check_draft_source import score_path

        for c in (C, replace(C, logit_scale=.25), replace(C, vocab=C.vocab - 1)):
            graph, _ = proved(c, model(FLAT | dict(vocab_size=c.vocab), c), 3, "max", "one_operator", (4, 16))
            found = Model(Source(graph))
            decode, verify = (score_path(found.signature(name)) for name in ("decode", "verify"))
            self.assertEqual(decode, verify)
            self.assertEqual([step[0] for step in verify], ["FULLY_CONNECTED"] if c.logit_scale == 1 else ["MUL", "FULLY_CONNECTED"])
            if c.logit_scale != 1:
                scale = next(op for op in found.signature("verify").graph.operators if found.signature("verify").outputs["logits"] in op.outputs).inputs[1]
                with patch.object(type(scale), "values", lambda self, old=type(scale).values: old(self) * (.5 if self is scale else 1)):
                    self.assertNotEqual(score_path(found.signature("verify")), decode)

    def test_room_for_states(self):
        """Each pass at the same time holds all states, and not only the largest cache."""
        small = {f"kv_cache_{k}_0": SimpleNamespace(shape=(1, 2, 64, 16)) for k in "kv"}
        states = {f"kv_cache_mr_{i}": SimpleNamespace(shape=(1, 128, 128, 128)) for i in range(32)}
        with patch.object(prove_verify.parallel, "available", return_value=3 << 30):
            self.assertEqual(prove_verify.at_once(SimpleNamespace(inputs=small), 4), 4)
            self.assertEqual(prove_verify.at_once(SimpleNamespace(inputs=small | states), 4), 1)
        with patch.object(prove_verify.parallel, "available", return_value=64 << 30):
            self.assertEqual(prove_verify.at_once(SimpleNamespace(inputs=small | states), 4), 4)


def archive(data, version=None):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("archive/data.pkl", data)
        if version is not None:
            z.writestr("archive/version", version)
    raw = out.getvalue()
    return lambda at, n: raw[at:at + n], len(raw)


class Archives(unittest.TestCase):
    def test_version(self):
        for version in (None, "3\n", "10"):
            with self.subTest(version=version), self.assertRaisesRegex(Refused, "metadata|opcode"):  # the empty list inside is refused, and the version is not
                torch_zip.header(*archive(pickle.dumps([], 2), version))
        for version in ("11", "0", "three", "3" * 20, ""):
            with self.subTest(version=version), self.assertRaisesRegex(Refused, "unknown version"):
                torch_zip.header(*archive(pickle.dumps([], 2), version))

    def test_frames(self):
        whole = b"\x80\x04\x95" + struct.pack("<Q", 2) + b"}."
        number = b"K\x07"  # two bytes, so a frame of one byte ends inside it
        for data, why in ((whole, "invalid tensor metadata"), (b"\x80\x04\x95" + struct.pack("<Q", 1) + number + b"}.", "ends inside"),
                          (b"\x80\x04\x95" + struct.pack("<Q", 5) + b"\x95" + struct.pack("<Q", 1) + b"}.", "invalid tensor metadata|frame")):
            with self.subTest(data=data), self.assertRaisesRegex(Refused, why):
                torch_zip.metadata(data)


class Finished(unittest.TestCase):
    def test_small_scales(self):
        """`test` has no checkpoint of the drafts, and needs none to see scales that a GPU takes for zero."""
        t = lambda name, scales: SimpleNamespace(name=name, quantization=None if scales is None else SimpleNamespace(quantizedDimension=0, scales=scales), codes=np.array([[1, 2], [0, 0], [3, 4]], "i1"))
        graph = lambda *tensors: SimpleNamespace(decoder=SimpleNamespace(model=SimpleNamespace(subgraphs=[SimpleNamespace(tensors=tensors)]), stored=lambda t: t.codes))
        layout = lambda g, sub, t: (0, None if t.quantization is None else np.array(t.quantization.scales), None)
        fine, tiny = [.1, 2e-9, .1], [2e-9, .1, 2e-9]
        with patch.object(check_drafts.check_draft_source, "layout", layout):
            for tensors in ([t(b"weight:draft.fc", fine)], [t(b"draft.fc", fine), t(b"d0.in_norm", None)], [t(b"weight:0.q", tiny)]):
                self.assertIsNone(check_drafts.small_scales(graph(*tensors)))
            for name in (b"weight:draft.fc", b"d1.up", b"look.small_out"):
                self.assertIn("2 nonzero rows with scales below 2^-14", check_drafts.small_scales(graph(t(b"0.q", fine), t(name, tiny))))

    def test_a_stale_checksum(self):
        new = SimpleNamespace(path="new.litertlm", draft_note="dflash 4 rows")
        old = SimpleNamespace(path="old.litertlm")
        broken = SimpleNamespace(check_hashes=lambda: (_ for _ in ()).throw(Refused("The checksum of a section is wrong.")))
        with patch.object(draft_file, "plain") as plain, patch.object(draft_file, "Container", return_value=broken):
            plain.return_value.__enter__.return_value = old.path
            (name, line), = draft_file.again(old, new, False, 1)
        self.assertEqual((name, line.passed, line.sentence), ("numbers", False, "The checksum of a section is wrong."))


if __name__ == "__main__":
    unittest.main()

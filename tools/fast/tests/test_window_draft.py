"""DSpark with a window in every layer and a learned sink. Run with python -m unittest tests.test_window_draft."""
import json
import sys
import tempfile
import unittest
import unittest.mock
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_drafted import DSPARK, LANGUAGE, proved

from fast import draft_settings, drafter, sinks
from fast.errors import Differs, Refused
from fast.record import SinkConfig

CAUSAL = replace(DSPARK, config=SinkConfig(**vars(DSPARK.config)), causal=(True, True), windows=(12, 12), block=6, reserve_anchor=True)
SETTINGS = dict(
    architectures=["Qwen3DSparkModel"], model_type="qwen3", attention_bias=False, attention_sink_bias=True, block_size=8, draft_vocab_size=None,
    dflash_config=dict(attention_sink_bias=True, causal=True, mask_token_id=9, swa_window_size=24, target_layer_ids=[1, 3], use_swa=True, sample_from_anchor=False),
    dflash_query_causal=True, dspark_bonus_anchor=True, dspark_fixup_head_type="markov", dspark_markov_rank=32, dtype="bfloat16",
    eagle_aux_hidden_state_layer_ids=[2, 4], has_embed_tokens=True, has_lm_head=False, head_dim=16, hidden_act="silu", hidden_size=64,
    intermediate_size=96, layer_types=["sliding_attention"] * 2, markov_head_type="vanilla", markov_rank=32, mask_token_id=9, max_position_embeddings=4096,
    num_attention_heads=4, num_aux_layers=2, num_hidden_layers=2, num_key_value_heads=2, pard_token=9, rms_norm_eps=1e-6, rope_parameters=None,
    rope_theta=10000, sliding_window=24, target_layer_ids=[1, 3], train_embed_tokens=False, transformers_version="5.5.3", use_cache=False,
    vocab_size=LANGUAGE.vocab, sample_from_anchor=False,
    quantization_config=dict(quant_method="modelopt", producer=dict(name="modelopt", version="0.45.0"), ignore=["*embed_tokens*"], quant_algo="W4A16_NVFP4",
                             kv_cache_quant_algo=None, group_size=16, exclude_modules=["*embed_tokens*"]))


class Window(unittest.TestCase):
    def test_head_denied_by_settings(self):
        """Settings and weights that contradict each other: a kind without a token list of its own learns it from the weights."""
        d = replace(CAUSAL, has_head=False)
        with self.assertRaisesRegex(Refused, r"^has_lm_head is false but lm_head\.weight is present\."):
            drafter.Checkpoint(".", d, {"lm_head.weight": (None, "F32", (d.config.vocab, d.config.hidden), 0)})

    def test_search_takes_the_weights_of_this_format_only(self):
        from unittest.mock import patch

        from fast import draft_hub, draft_search
        card = draft_hub.card(dict(id="Maker/Model-NVFP4-DSpark", tags=[], downloads=1, createdAt="2026-10-25T01:02:03.000Z",
                                   siblings=[{"rfilename": "config.json"}, {"rfilename": "model.safetensors"}]))
        with patch.object(draft_hub.Card, "settings", lambda self: SETTINGS):
            draft_search.check_files(card)
        with patch.object(draft_hub.Card, "settings", lambda self: SETTINGS | dict(attention_sink_bias=False)), self.assertRaisesRegex(Refused, "NVFP4"):
            draft_search.check_files(card)

    def test_proof_in_a_long_context(self):
        """Behind 65,504 a position is infinity in half precision, and infinity times zero is no number."""
        from fast import drafted
        with unittest.mock.patch.object(drafted, "LARGEST", 8):
            self.test_proof()

    def test_proof(self):
        for check in ("one_operator", "rows"):
            for drafts in (1, 4, 5):
                with self.subTest(check=check, drafts=drafts):
                    proved(LANGUAGE, CAUSAL, drafts, "max", check)

    def test_own_mask(self):
        from dataclasses import replace as changed

        from test_drafted import DFLASH

        for d in (CAUSAL, DFLASH, DSPARK):
            with self.subTest(d=d.kind):
                proved(LANGUAGE, changed(d, own_mask=True), 4)

    def test_faults(self):
        shares = sinks.shares
        for fault in (lambda g, scores, zeros, vector: g.softmax(scores),
                      lambda g, scores, zeros, vector: shares(g, scores, zeros, g.multiply(vector, g.number(2)))):
            with mock.patch.object(sinks, "shares", fault), self.assertRaises(Differs):
                proved(LANGUAGE, CAUSAL, 4)

    def test_settings(self):
        d = drafter.configured(draft_settings.read(SETTINGS, LANGUAGE), LANGUAGE)
        self.assertEqual((d.kind, d.taps, d.block, d.mask, d.rank, d.causal, d.windows, d.most), ("dspark", (1, 3), 8, 9, 32, (True, True), (24, 24), 7))
        self.assertTrue(d.config.sinks and d.reserve_anchor)
        self.assertEqual(d.rows(4), 5)
        self.assertEqual(draft_settings.unknown(draft_settings.read(SETTINGS, LANGUAGE)), [])
        for key, value in (("sliding_window", 16), ("pard_token", 8), ("dspark_markov_rank", 16), ("dflash_query_causal", False), ("num_aux_layers", 3),
                           ("sample_from_anchor", True), ("dspark_fixup_head_type", "gated"), ("eagle_aux_hidden_state_layer_ids", [1, 3]),
                           ("layer_types", ["sliding_attention", "full_attention"]), ("quantization_config", dict(quant_method="modelopt", quant_algo="FP8"))):
            changed = json.loads(json.dumps(SETTINGS)) | {key: value}
            if key == "sample_from_anchor":
                changed["dflash_config"][key] = value
            with self.subTest(key=key), self.assertRaises(Refused):
                draft_settings.read(changed, LANGUAGE)

    def test_codes(self):
        """The layout of ModelOpt: the earlier column in the low four bits."""
        from test_drafter import write_drafter

        from fast import nvfp4
        from fast.fp8 import VALUES

        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "x")
            codes, scales = rng.integers(0, 16, (6, 32)), rng.integers(40, 70, (6, 2)).astype("u1")
            packed = (codes[:, ::2] | codes[:, 1::2] << 4).astype("u1")
            path.write_bytes(packed.tobytes() + scales.tobytes() + np.float32(.25).tobytes())
            tensors = {"w": (path, "U8", [6, 16], 0), "w_scale": (path, "F8_E4M3", [6, 2], 96), "w_scale_2": (path, "F32", [], 108)}
            found = nvfp4.joined(tensors)
            self.assertEqual(list(found), ["w"])
            wanted = nvfp4.VALUES[codes] * np.repeat(VALUES[scales], 16, axis=1) * np.float32(.25)
            np.testing.assert_allclose(found["w"].rows(2, 3), wanted[2:5], rtol=1e-6)
            self.assertEqual(found["w"].checked((6, 32)).shape, (6, 32))
            with self.assertRaisesRegex(Refused, "config.json asks"):
                found["w"].checked((6, 16))
            with self.assertRaisesRegex(Refused, "group of 16"):
                nvfp4.joined(tensors | {"w_scale": (path, "F8_E4M3", [6, 4], 96)})


if __name__ == "__main__":
    unittest.main()

"""What a published draft model says about itself, in the three ways in which their makers write it, and what this tool does not take. No download.

    python -m unittest tests.test_drafter"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from fast import drafter  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.record import Config  # noqa: E402

N, VOCAB = 64, 258
LANGUAGE = Config(layers=2, hidden=N, heads=4, kv_heads=2, head_dim=16, ffn=96, vocab=VOCAB, cache=512, theta=1e4, norm_eps=1e-6, prefill_input="tokens", decode_input="tokens")
LAYERS = dict(num_hidden_layers=2, hidden_size=N, vocab_size=VOCAB, num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=96, rms_norm_eps=1e-6, rope_theta=1e5)
DSPARK = LAYERS | dict(block_size=5, mask_token_id=7, target_layer_ids=[0, 1], markov_rank=16, markov_head_type="vanilla", layer_types=["full_attention"] * 2, tie_word_embeddings=True)
DFLASH = {**LAYERS, "block_size": 6, "dflash_config": dict(mask_token_id=9, target_layer_ids=[1]), "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 32}
LIBRARY = dict(
    speculators_model_type="dflash", sample_from_anchor=False, aux_hidden_state_layer_ids=[1, 2], block_size=6, mask_token_id=9, draft_vocab_size=100,
    transformer_layer_config=LAYERS | dict(layer_types=["sliding_attention"] * 2, use_sliding_window=True, sliding_window=40, rope_theta=None, rope_parameters=dict(rope_type="default", rope_theta=2e4)),
)  # fmt: skip


def write_drafter(folder, settings, language=LANGUAGE, seed=0, table=False, **others):
    """A draft model with random weights as Hugging Face keeps one. `others` are more tensors."""
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(settings))
    d, random = drafter.read_settings(folder, language), np.random.default_rng(seed)
    found = {drafter.tensor(name): (random.normal(0, 0.1, shape) + ("norm" in name or name.endswith(("qn", "kn")))).astype("<f4") for name, shape in d.shapes().items()}
    if d.short:
        ids = np.sort(random.choice(language.vocab, d.short, replace=False))
        found["d2t"], found["t2d"] = ids - np.arange(d.short), np.isin(np.arange(language.vocab), ids)
    if table:
        found["embed_tokens.weight"] = random.normal(0, 1, (language.vocab, language.hidden)).astype("<f4")
    write_tensors(folder / "model.safetensors", found | others)
    return folder


def write_tensors(path, tensors):
    kinds, head, body = {"float32": "F32", "int64": "I64", "bool": "BOOL"}, {}, b""
    for name, x in tensors.items():
        head[name] = {"dtype": kinds[x.dtype.name], "shape": list(x.shape), "data_offsets": [len(body), len(body) + x.nbytes]}
        body += x.tobytes()
    text = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + body)


def stored(folder):
    """The tensors that write_tensors kept."""
    data = (folder / "model.safetensors").read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    kinds = {"F32": "<f4", "I64": "<i8", "BOOL": "?"}
    return {name: np.frombuffer(data[8 + n + t["data_offsets"][0]:8 + n + t["data_offsets"][1]], kinds[t["dtype"]]).reshape(t["shape"])
            for name, t in json.loads(data[8:8 + n]).items()}


class Folder(unittest.TestCase):
    def setUp(self):
        keep = tempfile.TemporaryDirectory()
        self.addCleanup(keep.cleanup)
        self.folder = Path(keep.name)

    def read(self, settings, language=LANGUAGE, scale=1.0):
        (self.folder / "config.json").write_text(json.dumps(settings))
        return drafter.read_settings(self.folder, language, scale)


class Settings(Folder):
    def test_supply_a_missing_mask_only(self):
        from tests.test_dflash2 import SMALL

        native = SMALL | dict(model_type="lfm3_dflash2_draft", pad_token_id=6)
        del native["mask_token_id"]
        with self.assertRaisesRegex(Refused, "--mask-token.*GGUF"):
            self.read(native)
        for empty in (native, native | dict(mask_token_id=None), native | dict(dflash_config=dict(mask_token_id=None))):
            with self.assertRaisesRegex(Refused, "--mask-token.*GGUF"):
                self.read(empty)
            for token in (0, 7):
                self.assertEqual(drafter.read_settings(self.folder, LANGUAGE, mask_token=token).mask, token)
        for token in (-1, VOCAB, True):
            with self.assertRaisesRegex(Refused, "mask_token_id"):
                drafter.read_settings(self.folder, LANGUAGE, mask_token=token)
        for settings in (DFLASH, DSPARK, LIBRARY, native | dict(native_model_kwargs=dict(mask_token_id=7))):
            d = self.read(settings)
            self.assertEqual(drafter.read_settings(self.folder, LANGUAGE, mask_token=d.mask), d)
            with self.assertRaisesRegex(Refused, "disagrees.*mask_token_id"):
                drafter.read_settings(self.folder, LANGUAGE, mask_token=d.mask + 1)

    def test_explicit_full_rotation(self):
        from tests.test_dflash2 import SMALL

        for width in (8, 32, True, 16.0):
            with self.assertRaisesRegex(Refused, "rope_dim"):
                self.read(DSPARK | dict(rope_parameters=dict(rope_dim=width)))
        for settings in (DSPARK, SMALL):
            self.assertEqual(self.read(settings | dict(rope_parameters=dict(rope_dim=16))), self.read(settings))

    def test_library_settings_at_either_level(self):
        from tests.test_dflash2 import BLOCK

        dspark = LIBRARY | dict(speculators_model_type="dspark", sample_from_anchor=True, markov_rank=8)
        second = LIBRARY | BLOCK | dict(speculators_model_type="dflash2")
        for base, field, value in (
            *((s, "hidden_act", "gelu") for s in (LIBRARY, dspark, second)),
            (dspark, "markov_head_type", "gated"), (second, "prediction_tokens", 111), (second, "verified_anchor_tokens", 3),
        ):
            for nested in (True, False):
                change = {field: value}
                if nested:
                    change = {"transformer_layer_config": base["transformer_layer_config"] | change}
                with self.subTest(kind=base["speculators_model_type"], field=field, nested=nested), self.assertRaisesRegex(Refused, field):
                    self.read(base | change)
        outer = dspark.copy()
        inner = outer["transformer_layer_config"].copy()
        for key in ("draft_vocab_size", "markov_rank", "block_size", "sample_from_anchor"):
            inner[key] = outer.pop(key)
        outer["rms_norm_eps"] = inner.pop("rms_norm_eps")
        outer["transformer_layer_config"] = inner | dict(hidden_act="silu", markov_head_type="vanilla")
        self.assertEqual(self.read(outer), self.read(dspark))

    def test_library_layer_settings_on_the_wrapper(self):
        from tests.test_dflash2 import BLOCK, SMALL

        for base in (LIBRARY, LIBRARY | dict(speculators_model_type="dspark", sample_from_anchor=True, markov_rank=8),
                     LIBRARY | BLOCK | dict(speculators_model_type="dflash2")):
            inner = base["transformer_layer_config"]
            expected = self.read(base)
            for key in (*LAYERS, "all"):
                outer = base.copy()
                layers = outer["transformer_layer_config"] = inner.copy()
                for field in (list(layers) if key == "all" else [key]):
                    outer["norm_eps" if field == "rms_norm_eps" else field] = layers.pop(field)
                with self.subTest(kind=expected.kind, moved=key):
                    self.assertEqual(self.read(outer), expected)
            self.assertEqual(self.read(base | dict(markov_head_type="vanilla")), expected)
            with self.assertRaisesRegex(Refused, "norm_eps"):
                self.read(base | dict(norm_eps=1e-4))
        for base in (DSPARK, DFLASH, SMALL):
            flat = base.copy()
            flat["norm_eps"] = flat.pop("rms_norm_eps")
            self.assertEqual(self.read(flat), self.read(base))
        with self.assertRaisesRegex(Refused, "markov_head_type"):
            self.read(SMALL | dict(markov_head_type="gated"))

    def test_exact_token_numbers(self):
        from dataclasses import replace

        limit = 2049 * 512
        for short in (None, 4):
            def read(vocab):
                settings = LIBRARY | dict(draft_vocab_size=short, transformer_layer_config=LAYERS | dict(vocab_size=vocab))
                return self.read(settings, replace(LANGUAGE, vocab=vocab))

            self.assertEqual(read(limit).config.vocab, limit)
            for size in (limit + 1, 2097153):
                with self.subTest(short=short, size=size), self.assertRaisesRegex(Refused, f"{size:,}"):
                    read(size)

    def test_sliding_window_covers_the_training_block(self):
        for window in (1, 2, 3, 5):
            with self.subTest(window=window), self.assertRaisesRegex(Refused, "window"):
                self.read(DFLASH | dict(sliding_window=window))
        self.assertEqual(self.read(DFLASH | dict(sliding_window=6)).windows, (6, 0))
        with self.assertRaisesRegex(Refused, "window"):
            self.read(LIBRARY | dict(block_size=41, sliding_window_non_causal=True))
        with self.assertRaisesRegex(Refused, "window"):
            self.read(DFLASH | dict(block_size=513, sliding_window=512))

    def test_repeated_field_in_json(self):
        (self.folder / "config.json").write_text('{"is_causal": false, "is_causal": 0}')
        with self.assertRaisesRegex(Refused, "is_causal"):
            drafter.read_settings(self.folder, LANGUAGE)

    def test_inconsistent_settings(self):
        from tests.test_dflash2 import SMALL

        for base, name, value in (
            (DFLASH, "target_layer_ids", [0]), (DSPARK, "is_causal", True), (DFLASH, "is_causal", "false"),
            (DFLASH, "rope_scaling", {"rope_type": "yarn", "factor": 4}), (DFLASH, "attention_mode", "mla"),
            (DFLASH, "num_key_value_heads", 3), (DFLASH, "num_key_value_heads", 0),
            (DSPARK, "target_layer_ids", []), (LIBRARY, "aux_hidden_state_layer_ids", [True]),
            (DSPARK, "mask_token_id", -1), (LIBRARY, "mask_token_id", VOCAB),
            (LIBRARY, "sample_from_anchor", 0), (SMALL, "target_hidden_size", 999),
            (LIBRARY, "target_hidden_size", 999), (SMALL, "target_vocab_size", VOCAB + 1),
            (LIBRARY, "target_vocab_size", VOCAB + 1), (DFLASH, "layer_types", []),
        ):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(Refused, name):
                self.read(base | {name: value})
        for name, value in (("target_hidden_size", 12), ("target_vocab_size", 12), ("attention_bias", "true"), ("rope_theta", 10)):
            settings = LIBRARY | {"transformer_layer_config": LIBRARY["transformer_layer_config"] | {name: value}}
            with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                self.read(settings)

    def test_all_words_side_by_side(self):
        d = self.read(DSPARK)
        self.assertEqual((d.kind, d.taps, d.block, d.mask, d.rank, d.causal, d.windows, d.short), ("dspark", (0, 1), 5, 7, 16, (False, False), (0, 0), 0))
        self.assertEqual((d.front, d.most, d.rows(3)), (0, 5, 5))  # every row sees every other one, so none can be left out
        self.assertEqual((d.config.theta, d.config.cache, d.config.qk_norm), (1e5, 512, "before"))
        self.assertFalse(d.pairs)
        self.assertTrue(self.read(DSPARK | {"rope_is_neox_style": False}).pairs)

    def test_the_words_of_the_block_apart(self):
        d = self.read(DFLASH)
        self.assertEqual((d.kind, d.taps, d.block, d.mask, d.rank, d.causal, d.windows), ("dflash", (1,), 6, 9, 0, (True, False), (32, 0)))
        self.assertEqual((d.front, d.most, d.rows(3)), (1, 5, 4))

    def test_the_library_counts_the_token_vectors_as_a_result(self):
        d = self.read(LIBRARY)
        self.assertEqual((d.kind, d.taps, d.causal, d.windows, d.short, d.config.theta), ("dflash", (0, 1), (True, True), (40, 40), 100, 2e4))
        d = self.read(LIBRARY | dict(speculators_model_type="dspark", sample_from_anchor=True, markov_rank=8, sliding_window_non_causal=True))
        self.assertEqual((d.kind, d.rank, d.causal, d.front), ("dspark", 8, (False, False), 0))

    def test_a_window_as_long_as_the_cache_hides_nothing(self):
        self.assertEqual(self.read(DFLASH | {"sliding_window": 512}).windows, (0, 0))

    def test_the_factor_of_the_token_table(self):
        self.assertEqual(self.read(DFLASH, scale=12.0).table_scale, 1 / 12)
        with self.assertRaisesRegex(Refused, "carries a factor"):
            self.read(DSPARK, scale=12.0)

    def test_what_is_refused(self):
        without = {k: v for k, v in DSPARK.items() if k != "block_size"}
        for settings, words in (
            (DSPARK | {"hidden_size": 80}, "made for a model with 80 numbers a token"),
            (DSPARK | {"target_layer_ids": [0, 2]}, "reads the layers \\[0, 2\\] of a model that has 2"),
            (DSPARK | {"hidden_act": "gelu"}, "its activation is gelu"),
            (DSPARK | {"attention_bias": True}, "biases"),
            (DSPARK | {"rope_parameters": {"rope_type": "yarn"}}, "its positions turn"),
            (DSPARK | {"layer_types": ["full_attention"]}, "its 2 layers are of the kinds"),
            (DSPARK | {"markov_head_type": "gated"}, "shifted in the way gated"),
            (DSPARK | {"rope_parameters": {"rope_theta": 1e5, "rope_dim": 8}}, "rope_dim"),
            (without, "no block_size"),
            (DFLASH | {"candidate_selector": "x"}, "DFlash 2"),
            (LIBRARY | {"speculators_model_type": "eagle3"}, "'eagle3'"),
            (LIBRARY | {"sample_from_anchor": True}, "sample_from_anchor True"),
        ):
            with self.subTest(words), self.assertRaisesRegex(Refused, words):
                self.read(settings)


class Weights(Folder):
    def test_token_list_descriptors_and_ranges(self):
        from unittest.mock import patch
        from fast.errors import Unusable

        made = self.checkpoint(LIBRARY)
        for name, kind, shape in (("d2t", "I64", [1]), ("d2t", "I64", [99]), ("d2t", "I64", []),
                                  ("d2t", "F32", [100]), ("t2d", "BOOL", [259]), ("t2d", "BOOL", []), ("t2d", "I8", [258])):
            with self.subTest(name=name, kind=kind, shape=shape), patch.dict(made.tensors, {name: (None, kind, shape, 0)}), patch("numpy.fromfile") as read:
                with self.assertRaisesRegex(Refused, name):
                    made.tokens()
                read.assert_not_called()
        ahead = np.zeros(100, "i8")
        flags = np.arange(VOCAB) < 100
        for kind in ("I32", "I64"):
            path = self.folder / kind
            ahead.astype("<i4" if kind == "I32" else "<i8").tofile(path)
            made.tensors["d2t"] = path, kind, [100], 0
            flags.tofile(self.folder / "flags")
            made.tensors["t2d"] = self.folder / "flags", "BOOL", [VOCAB], 0
            np.testing.assert_array_equal(made.tokens(), np.arange(100))
        for offsets, known in ((ahead[:1], flags), (ahead[:-1], flags), (ahead, flags[:-1])):
            with patch("numpy.fromfile", side_effect=[offsets, known]), self.assertRaises(Unusable):
                made.tokens()
        for bad in (-1, 159, np.iinfo("i8").max):
            ahead[-1] = bad
            with patch("numpy.fromfile", side_effect=[ahead, flags]), self.assertRaisesRegex(Refused, "range"):
                made.tokens()
        ahead[-1] = 0
        invalid = flags.astype("u1")
        invalid[1] = 2
        with patch("numpy.fromfile", side_effect=[ahead, invalid]), self.assertRaisesRegex(Refused, "range"):
            made.tokens()

    def test_stored_boolean_bytes(self):
        made = self.checkpoint(LIBRARY)
        first = made.tokens()[0]
        path, _, _, at = made.tensors["t2d"]
        with path.open("r+b") as file:
            file.seek(at + first)
            file.write(bytes([2]))
        with self.assertRaisesRegex(Refused, "range"):
            made.tokens()

    def test_unreadable_token_shard(self):
        from unittest.mock import patch
        from fast.errors import Unusable

        made = self.checkpoint(LIBRARY)
        for name in ("d2t", "t2d"):
            missing = self.folder / (name + ".safetensors")
            with self.subTest(name=name), patch.dict(made.tensors, {name: (missing, *made.tensors[name][1:])}):
                with self.assertRaisesRegex(Unusable, missing.name):
                    made.tokens()

    def checkpoint(self, settings, **others):
        write_drafter(self.folder, settings, **others)
        return drafter.Checkpoint(self.folder, drafter.read_settings(self.folder, LANGUAGE))

    def test_every_tensor_has_a_place(self):
        made = self.checkpoint(DSPARK, **{"confidence_head.weight": np.zeros((3, 3), "<f4")})
        self.assertEqual(made("1.q").rows(0, 64).shape, (64, N))
        with self.assertRaisesRegex(Refused, "1 tensors that this tool does not know, such as other.weight"):
            self.checkpoint(DSPARK, **{"other.weight": np.zeros((3, 3), "<f4")})
        write_tensors(self.folder / "model.safetensors", {"norm.weight": np.ones(N, "<f4")})
        with self.assertRaisesRegex(Refused, "has no "):
            drafter.Checkpoint(self.folder, drafter.read_settings(self.folder, LANGUAGE))

    def test_neighbours_that_turn_together(self):
        """q and k in the new order, turned as number i with number i + D / 2, have the products that the old order has with 2 i and 2 i + 1."""
        plain, paired = self.checkpoint(DSPARK), self.checkpoint(DSPARK | {"rope_is_neox_style": False})
        for name, rows in (("0.q", 64), ("0.k", 32)):
            a, b = plain(name).rows(0, rows), paired(name).rows(0, rows)
            for head in range(rows // 16):
                np.testing.assert_array_equal(b[16 * head : 16 * head + 8], a[16 * head : 16 * head + 16 : 2])
                np.testing.assert_array_equal(b[16 * head + 8 : 16 * head + 16], a[16 * head + 1 : 16 * head + 16 : 2])
            np.testing.assert_array_equal(paired(name).rows(5, 9), b[5:14])
        np.testing.assert_array_equal(paired.row("0.qn"), np.concatenate([plain.row("0.qn")[::2], plain.row("0.qn")[1::2]]))
        np.testing.assert_array_equal(paired("0.v").rows(0, 32), plain("0.v").rows(0, 32))

    def test_the_short_list(self):
        made = self.checkpoint(LIBRARY)
        ids = made.tokens()
        self.assertEqual((len(ids), len(set(ids)), ids.max() < VOCAB), (100, 100, True))
        write_drafter(self.folder, LIBRARY, t2d=np.arange(VOCAB) < 100)
        with self.assertRaisesRegex(Refused, "do not agree"):
            drafter.Checkpoint(self.folder, drafter.read_settings(self.folder, LANGUAGE)).tokens()

    def test_a_short_list_in_any_order(self):
        """MiniCPM-OCR 1.0's draft model keeps the special tokens first and gives no t2d."""
        settings = DSPARK | dict(draft_vocab_size=100, rope_parameters=dict(rope_theta=1e5, rope_type="default", rope_dim=16))
        write_drafter(self.folder, settings)
        tensors = {name: value for name, value in stored(self.folder).items() if name != "t2d"}
        ids = np.r_[np.arange(VOCAB - 3, VOCAB), np.arange(97)]
        for wrong, words in ((ids, None), (np.r_[ids[:-1], ids[0]], "different tokens"), (np.r_[ids[:-1], VOCAB], "range")):
            write_tensors(self.folder / "model.safetensors", tensors | {"d2t": wrong - np.arange(100)})
            made = drafter.Checkpoint(self.folder, drafter.read_settings(self.folder, LANGUAGE))
            if words:
                with self.assertRaisesRegex(Refused, words):
                    made.tokens()
            else:
                np.testing.assert_array_equal(made.tokens(), ids)

    def test_a_table_of_its_own(self):
        write_drafter(self.folder, DFLASH)
        self.assertIsNone(drafter.own_table(self.folder, LANGUAGE))
        write_drafter(self.folder, DFLASH, table=True)
        self.assertEqual(drafter.own_table(self.folder, LANGUAGE).rows(3, 2).shape, (2, N))
        drafter.Checkpoint(self.folder, drafter.read_settings(self.folder, LANGUAGE))  # and nobody minds that it is there


if __name__ == "__main__":
    unittest.main()

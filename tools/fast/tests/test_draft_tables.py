"""Keep calibration rows, prompt examples and short vocabulary rows separate."""
import json
import unittest
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import draft_samples, drafter, drafter_weights, metadata, small_table
from fast.errors import Refused
from fast.reading import numbers_of
from tests.test_drafted import DSPARK


class Tables(unittest.TestCase):
    def test_scale_with_hidden_rows(self):
        from fast.look_ahead_download import table_rows

        table = np.eye(2)[np.arange(1024) % 2]
        table[table_rows(len(table))] = 0
        old = SimpleNamespace(config=SimpleNamespace(vocab=len(table), embed_scale=.5),
                              matrices={"embed": 2 * table, "head": 2 * table})
        with patch.object(drafter, "numbers_of", lambda x, i, n: x[i:i+n]):
            self.assertEqual(drafter.head_factor(old, 2), 2)
            old.matrices["head"] = table
            self.assertEqual(drafter.head_factor(old, 2), 1)
            old.matrices["head"] = table[:, ::-1]
            self.assertIsNone(drafter.head_factor(old, 2))
            old.matrices["head"] = np.zeros_like(table)
            self.assertIsNone(drafter.head_factor(old, 2))

    def sample(self, lists, texts=None):
        data = {"LlmMetadataProto": metadata.LlmMetadata(jinja_prompt_template="hi").SerializeToString(),
                "HF_Tokenizer_Zlib": b""}
        container = SimpleNamespace(sections=[SimpleNamespace(kind=k) for k in data], data=lambda s: data[s.kind])
        old = SimpleNamespace(container=container, config=SimpleNamespace(vocab=128))
        with (patch.object(small_table.check_template, "small_model", return_value=nullcontext(None)),
              patch.object(small_table.text_inputs, "sample_talks", return_value=["a", "b"]),
              patch.object(small_table, "in_own_process", return_value=(lists, None)) as asked):
            try:
                return small_table.tokenize(old, texts) if texts else small_table.sample(old, 1, 4)
            finally:
                self.assertEqual(json.loads(asked.call_args.kwargs["data"]), texts or ["a", "b"])

    def test_examples_are_separate(self):
        texts = list(draft_samples.TEXTS.values())
        held = [[i] for i in range(len(texts))]
        self.assertEqual(self.sample([[0, 2], [3, 0]]).tolist(), [[0, 2, 3, 0]])
        self.assertEqual(self.sample(held, texts), held)
        for lists, asked in ((held[:-1], texts), ([[0, 2, 3, 0]], None)):
            with self.assertRaisesRegex(Refused, "one token list"):
                self.sample(lists, asked)

    def test_missing_special_row(self):
        for token in (-1, 128, 2**32 + 1):
            with self.subTest(token=token), self.assertRaisesRegex(Refused, "vocabulary"):
                self.sample([[token, 2], [3, 0]])
            with self.assertRaisesRegex(Refused, "vocabulary"):
                self.sample([[token]] * len(draft_samples.TEXTS), list(draft_samples.TEXTS.values()))

    def test_signed_offsets_without_flags(self):
        cp = drafter.Checkpoint.__new__(drafter.Checkpoint)
        cp.drafter = replace(DSPARK, short=4)
        cp.tensors = {"d2t": (None, "I64", (4,), 0)}
        ids = np.array([515, 0, 9, 7])
        with patch.object(np, "fromfile", return_value=ids - np.arange(4)):
            listed = cp.tokens()
        digits = numbers_of(drafter_weights.token_names(listed), 0, 4)
        np.testing.assert_array_equal(digits @ [512 * 32, 32, 512, 1], ids)
        ids[-1] = ids[-2]
        with patch.object(np, "fromfile", return_value=ids - np.arange(4)), self.assertRaisesRegex(Refused, "different tokens"):
            cp.tokens()

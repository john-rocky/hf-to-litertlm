"""The paragraph score of a float32 source model."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import source_text

TOK = SimpleNamespace(encode=lambda text, **kw: list(text.encode()), decode=lambda ids, **kw: bytes(ids).decode())


def model(score):
    """A byte model that gives the right next byte `score` more than every other one."""
    def run(input_ids, use_cache):
        logits = torch.zeros(1, input_ids.shape[1], 256)
        logits[0, torch.arange(input_ids.shape[1] - 1), input_ids[0, 1:]] = score
        return SimpleNamespace(logits=logits)
    return run


class SourceText(unittest.TestCase):
    def test_the_package_ships_the_module(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pypi"))
        try:
            from build import PAYLOAD
        finally:
            sys.path.pop(0)
        self.assertIn("scripts/source_text.py", PAYLOAD)

    def test_a_model_that_knows_nothing_is_over_the_line(self):
        for start in ([], [0]):
            got = source_text.measure(model(0.0), TOK, start)
            self.assertEqual((got["perplexity"], got["bits_per_byte"], got["unreadable"]), (256.0, 8.0, True))
            self.assertEqual(got["tokens"], len(source_text.PARAGRAPH.encode()) - (not start))

    def test_a_model_that_predicts_the_text_is_under_it(self):
        p = math.e ** 8 / (math.e ** 8 + 255)
        got = source_text.measure(model(8.0), TOK, [])
        self.assertAlmostEqual(got["bits_per_byte"], -math.log2(p), places=3)
        self.assertFalse(got["unreadable"])

    def test_numbers_that_are_not_finite_are_unreadable_and_stay_valid_json(self):
        got = source_text.measure(model(float("nan")), TOK, [])
        self.assertEqual((got["perplexity"], got["bits_per_byte"], got["unreadable"]), (None, None, True))

    def test_a_model_that_cannot_take_the_paragraph_does_not_stop_the_check(self):
        import verify_continuation as vc

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            (snap / "config.json").write_text("{}")
            tok = SimpleNamespace(eos_token_id=2, pad_token_id=None, encode=TOK.encode, decode=TOK.decode)
            with patch.object(vc, "load_model", return_value=None), patch.object(vc, "reply", return_value=([], "", "")):
                rows, _, paragraph = vc.references(snap, tok, [])
        self.assertEqual(len(rows), len(vc.OPENINGS))
        self.assertIn("TypeError", paragraph["error"])
        self.assertNotIn("unreadable", paragraph)


if __name__ == "__main__":
    unittest.main()

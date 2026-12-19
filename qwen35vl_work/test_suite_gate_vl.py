"""Photo controls for prefix scoring. Run with Python's unittest."""
import unittest

from fixtures import IMAGES, PROMPTS
from suite_gate_vl import image_result, score


class PrefixTests(unittest.TestCase):
  def test_exact_and_truncated(self):
    self.assertEqual(score([1], [1], 48)["first_div"], 48)
    self.assertEqual(score([1], [1, 2], 48)["first_div"], 1)
    self.assertEqual(score([1, 2], [1, 3], 1)["first_div"], 1)

  def test_photo_controls(self):
    # A generic reply shares three tokens with every photo, and responds to black.
    rows = []
    for photo in IMAGES:
      for prompt in PROMPTS:
        refs = {other: [1, 2, 3, j + 10] for j, other in enumerate(IMAGES)}
        generic = [1, 2, 3, 4]
        rows.append({"image": photo, "prompt": prompt, "rc": 0, "text": "answer",
                     "pos1d": score(generic, refs[photo], 48),
                     "other_photos": {other: score(generic, ref, 48) for other, ref in refs.items()
                                      if other != photo},
                     "blank": {"rc": 0, "text": "black", **score([5], refs[photo], 48)}})
    generic = image_result(rows)
    self.assertEqual((generic["median_first_div"], generic["other_photo_median"]), (3, 3))
    self.assertFalse(generic["passed"])
    for row in rows:
      row["pos1d"] = score([1], [1], 48)
    rows[0]["pos1d"] = score([0], [1], 48)
    self.assertTrue(image_result(rows)["passed"])
    rows[1]["pos1d"] = score([0], [1], 48)
    self.assertFalse(image_result(rows)["passed"])

  def test_full_reference_controls(self):
    rows = [{"rc": 0, "text": "answer", "full": score([1], [1], 48),
             "pos1d": score([1], [2], 48),
             "other_photos": {"other": score([1], [2], 48)},
             "blank": {"rc": 0, "text": "", **score([], [1], 48)}}
            for _ in IMAGES for _ in PROMPTS]
    self.assertTrue(image_result(rows, "full")["passed"])
    self.assertFalse(image_result(rows, "pos1d")["passed"])
    for row in rows:
      row["blank"].update(score([1], [1], 48))
    self.assertFalse(image_result(rows, "full")["passed"])

  def test_empty_blank_reply_is_a_valid_control(self):
    rows = []
    for photo in IMAGES:
      for prompt in PROMPTS:
        rows.append({"image": photo, "prompt": prompt, "rc": 0, "text": "answer",
                     "pos1d": score([1], [1], 48),
                     "other_photos": {other: score([1], [2], 48) for other in IMAGES if other != photo},
                     "blank": {"rc": 0, "text": "", **score([], [1], 48)}})
    result = image_result(rows)
    self.assertEqual(result["blank_control"]["valid"], len(rows))
    self.assertTrue(result["passed"])
    rows[0]["text"] = ""
    self.assertFalse(image_result(rows)["passed"])


if __name__ == "__main__":
  unittest.main()

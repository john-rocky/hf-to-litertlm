"""Small counterexamples at the edges of a row or token batch."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_agreement, check_scores, check_texts, output_bits, quantize, read_hf, text_inputs, tiles
from fast.check_stopped import NotFinished
from fast.errors import Unusable
from fast.expert_tiles import Columns
from test_original import write_original


class Streaming(unittest.TestCase):
    def size(self, n):
        self.addCleanup(tiles.current.reset, tiles.current.set(tiles.Tiles(n, 1)))

    def test_scale_and_code_queues(self):
        self.size(128)
        rng = np.random.default_rng(42)
        rows = rng.normal(size=(513, 32)).astype("f4")
        weight = SimpleNamespace(shape=rows.shape, rows=lambda first, n: rows[first:first+n])

        def bounded(fn, runs):
            batch = list(runs)
            self.assertLessEqual(len(batch), 128)
            return map(fn, batch)

        matrix = quantize.Rounded(weight, 8, SimpleNamespace(map=bounded))
        scales = quantize.row_scales(rows)
        self.assertEqual(matrix.codes(0, len(rows)), quantize.signed_codes(rows, scales, 8, 0).tobytes())
        np.testing.assert_array_equal(matrix.found, scales)

    def test_expert_omitted_or_repeated(self):
        for size in (1, 4096):
            self.size(size)
            with tempfile.TemporaryFile() as file:
                table = Columns(file, 3, 2, 4, "i1")
                values = np.ones((3, 4), "i1")
                table.put(1, values)
                with self.assertRaisesRegex(Unusable, "expert 1"):
                    table.put(1, values)
                with self.assertRaisesRegex(Unusable, "expert 0"):
                    table.finish()

    def test_partial_expert(self):
        for size in (1, 4096):
            self.size(size)
            with tempfile.TemporaryFile() as file:
                table = Columns(file, 3, 1, 4, "i1")
                with self.assertRaisesRegex(Unusable, "expert 0"):
                    table.put(0, np.zeros((1, 4), "i1"))

    def test_overlap_names_the_revision(self):
        tensor = dict(dtype="F32", shape=[1], data_offsets=[0, 4])
        header = json.dumps(dict(a=tensor, b=tensor)).encode()
        raw = len(header).to_bytes(8, "little") + header + bytes(4)
        source = SimpleNamespace(name="org/repo", revision="a branch")
        with self.assertRaisesRegex(Unusable, "overlap.*--revision 'a branch' --force-download"):
            read_hf.tensor_header("part", len(raw), lambda i, n: raw[i:i+n], source=source)

    def test_large_scores_keep_the_cost_of_a_tie(self):
        # The two original scores are far apart. Only four bits makes the rows equal.
        rows = np.zeros((2, 32), "f4")
        rows[:, 0] = 1., .9999
        weight = SimpleNamespace(shape=rows.shape, rows=lambda first, n: rows[first:first+n])
        for size in (128, 4096):
            self.size(size)
            matrices = [dict(quantize.rounded({"head": weight}, 4, None, output=b))["head"] for b in (4, 8)]
            found, _ = output_bits.compare(weight, rows[:1] * 1e18, 1., np.array([0]), *matrices, None)
            self.assertAlmostEqual(found["4"]["kl"], np.log(2))
            self.assertAlmostEqual(found["4"]["loss_rise"], np.log(2))
            self.assertEqual(found["8"]["kl"], 0.)

    def test_empty_output_sample(self):
        with self.assertRaisesRegex(Unusable, "target"):
            output_bits.compare(SimpleNamespace(shape=(2, 32)), np.ones((1, 32)), 1., np.array([]), None, None, None)

    def test_calibration_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            original = read_hf.read_model(write_original(Path(folder), "granite"), 1024)
            for n in (64, 512):
                tokens = np.random.default_rng(42).integers(3, 118, n).tolist()
                tokens[0] = 1
                first, replay = output_bits.Trial([tokens]), output_bits.Trial([tokens])
                reading = text_inputs.Reading(original, [tokens], SimpleNamespace(map=map), lambda _: None, head_only=True)
                reading.capture = first.capture
                list(reading)
                replay.read(SimpleNamespace(threads=1), SimpleNamespace(reader=None, original=original))
                np.testing.assert_allclose(first.hidden, replay.hidden, rtol=0, atol=1e-6)  # products of other sizes round differently

    def test_short_output_slice(self):
        x = np.ones((1, 32), "f4")
        reader = check_scores.Scores()
        reader.times(x)
        read = lambda first, n: x
        with self.assertRaisesRegex(NotFinished, "output weights"):
            check_scores.score([reader], read, 2, 1.)
        w = SimpleNamespace(shape=(2, 32), rows=read)
        with self.assertRaisesRegex(Unusable, "requested rows"):
            output_bits.compare(w, x, 1., np.array([0]), None, None, None)

    def test_finite_score_difference(self):
        reader = check_scores.Scores([1])
        reader.times([[1.]])
        rows = np.array([[2e38], [-2e38]], "f4")
        logs, = check_scores.score([reader], lambda i, n: rows, 2, 1.)
        np.testing.assert_allclose(logs, [-4e38])

    def test_one_invalid_prediction(self):
        good = [[0.] * 20]
        bad = [[np.nan] + [0.] * 19]
        for original, file, finished in ((good, bad, True), (bad, good, False)):
            line = check_texts.judge(["prose"], ["words"], original, file)
            self.assertFalse(line.passed)
            self.assertIs(line.details.get("finished", True), finished)
            json.dumps(line.details, allow_nan=False)

    def test_hybrid_nonfinite_picks(self):
        original = SimpleNamespace(config=SimpleNamespace(hybrid=True))
        scores = np.array([[1., 0.], [1., np.nan]])
        with patch("fast.hybrid_reference.original_scores", return_value=scores):
            np.testing.assert_array_equal(check_agreement.next_scores(original, [0, 1], 1, picks=True), [0, -1])

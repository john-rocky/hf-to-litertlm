"""Small packed graphs with independent prompt histories and actual proposals."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range as check, draft_samples, simulate
from tests import test_draft_range as fixtures


class Samples(unittest.TestCase):
    def test_long_passage_fits_the_context(self):
        from fast.container import Source
        from fast.draft_lengths import Model
        from tests.test_drafted import made

        model = Model(Source(made(prompts=(16, 32))))
        for slots, chunks in ((256, (32,) * 4), (80, (32,) * 2)):
            sample, = draft_samples.prompts(model, {"long": [1, 2]}, [16, 32], slots, 5)
            self.assertEqual(sample.chunks, chunks)
            self.assertLessEqual(sample.length + 3 * 5, slots)

    def measure(self, kind, picture=False):
        make = fixtures.Models()
        make.setUp()
        self.addCleanup(make.doCleanups)
        old, tokens, _ = make.language(kind is None)
        d, added = make.draft(old, kind)
        if picture:
            old.config = replace(old.config, prefill_input="embeddings", places=(2, 1, 1), turned=8)
            d = replace(d, table="embed")
        file, _ = make.file(old, d, added, "samples")
        sequences = {name: tokens[i*90:i*90+85].tolist() for i, name in enumerate(draft_samples.TEXTS)}
        report = dict(before={"start": 1}, state=1, norms=1)
        images = []
        run = simulate.run

        def watch(graph, inputs, *args, **kwargs):
            for t, x in zip(graph.inputs, inputs):
                if t.name == "embeddings" and x[0, :, -1].any():
                    images.append(x[0, :4, -4:])
            return run(graph, inputs, *args, **kwargs)

        with patch.object(simulate, "run", watch):
            line = check.compare(file, sequences, report)
        self.assertTrue(line.passed, (line, report))
        self.assertNotIn("\n", line.sentence)
        paths = report["prompts"]
        self.assertEqual(len(paths), 4 + picture)
        self.assertEqual(report["distinct_texts"], 4)
        self.assertEqual(report["drafts"], len(paths) * (16 if kind is None else 12))
        self.assertGreater(paths[3]["length"], paths[0]["length"])
        self.assertEqual(report["acceptance"]["passes"], len(paths) * (3 if kind is None else 2))
        self.assertTrue(any(p["kept"][1] < 4 for p in paths))
        for p in paths:
            start, second, third = p["starts"]
            if kind is None:
                self.assertEqual(p["decode"], p["length"])
            self.assertEqual(start, p["length"] + (kind is None))
            self.assertEqual(second, start + 1 + p["kept"][0])
            self.assertEqual(third, second + 1 + p["kept"][1])
        self.assertLess(report["max_tv"], check.MAX_ROW)
        self.assertEqual(len(images), 2 * picture)
        for grid in images:
            np.testing.assert_array_equal(grid, [[0, 0, 0, 0], [1, 0, 1, 0], [2, 1, 0, 0], [3, 1, 1, 2]])

        self.assertGreater(report["acceptance"]["after_rejection"], 0)
        self.assertTrue(report["acceptance"]["random_level"])
        self.assertIn("random draft level", line.sentence)
        self.assertAlmostEqual(report["prompt_sd"], np.std([p["mean_tv"] for p in paths], ddof=1))
        self.assertGreater(report["cost"]["products"], report["cost"]["weights"])

    def test_chance(self):
        from types import SimpleNamespace

        sample = SimpleNamespace(name="code")
        for accepted in (0, 1, 4):
            seed = SimpleNamespace(accepted=4, words=[0] * 4)
            ref = SimpleNamespace(passes=[seed, SimpleNamespace(accepted=0), SimpleNamespace(accepted=accepted)])
            actual = draft_samples.acceptance([ref], [sample], 100)
            self.assertEqual(actual["accepted"], accepted)
            self.assertAlmostEqual(actual["random_per_pass"], .01010101)
            self.assertEqual(actual["random_level"], accepted == 0)
            self.assertEqual(actual["after_rejection"], 1)

    def test_spark(self):
        self.measure(fixtures.SPARK)

    def test_flash(self):
        self.measure(fixtures.FLASH)

    def test_selector(self):
        self.measure(fixtures.SMALL)

    def test_picture_pairs(self):
        self.measure(None, True)

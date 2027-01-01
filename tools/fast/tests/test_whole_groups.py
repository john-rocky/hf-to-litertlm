"""Scores of a file with drafts in rows that end on a multiple of four."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import contract, whole_groups
from fast.check_conditions import _open
from fast.check_file import File
from fast.container import Source
from fast.errors import Refused
from fast.graph import Model as Writer
from fast.old_graph import Model
from tests import draft_fixture, test_original
from tests.draft_fixture import DraftCase, drafter_at, original_at


class Filling(unittest.TestCase):
    def written(self, count, rest=None):
        model = Writer()
        g = model.graph("verify")
        x = g.tensor([1, 3, count])
        y = whole_groups.fill(g, x) if rest is None else g.concat([x, g.constant(rest, rest.shape)], 2)
        model.signature(g, {"x": x}, {"logits": y})
        return Model(Source(bytes(model.serialize())))

    def test_sizes(self):
        for count, row in ((256, 256), (257, 260), (258, 260), (259, 260)):
            with self.subTest(count=count):
                s = self.written(count).signature("verify")
                self.assertEqual((s.row, s.outputs["logits"].shape), (row, (1, 3, count)))
                self.assertIs(s.graph.outputs[0], s.outputs["logits"])

    def test_older_files(self):
        self.assertEqual(list(contract.rows_of_scores(self.written(258))), [])
        for count in (256, 258):
            with self.subTest(count=count), patch.object(whole_groups, "fill", lambda g, scores: scores):
                effects = [effect for _, effect, _, _ in contract.rows_of_scores(self.written(count))]
                self.assertEqual(effects, [contract.WRONG] if count == 258 else [])

    def test_other_fillings_stay(self):
        def low(count, number=whole_groups.LOW):
            return np.full([1, 3, count], number, "f4")

        for count, rest in ((258, low(1)), (258, low(6)), (258, low(2, 0)), (256, low(4)), (258, np.concatenate([low(1), low(1, 0)], 2))):
            with self.subTest(count=count, more=rest.shape[2]):
                self.assertEqual(self.written(count, rest).signature("verify").outputs["logits"].shape[2], count + rest.shape[2])


    def test_pieces_that_do_not_fit(self):
        for shape in ([4, 1, 2], [1, 4, 2], [1, 3, 1]):
            data = bytearray(self.whole(258, 258))
            with self.subTest(shape=shape), self.assertRaisesRegex(Refused, "do not fit together"):
                Model(Source(bytes(self.reshaped(data, shape)))).signature("verify")

    def test_two_sizes_of_a_row(self):
        for decode, verify in ((258, 260), (260, 258), (256, 260), (258, 258), (260, 260)):
            with self.subTest(decode=decode, verify=verify):
                model = Model(Source(bytes(self.whole(decode, verify, filled=False))))
                found = [text for _, _, text, _ in contract.rows_of_scores(model)]
                self.assertEqual(any("reads both with one number" in text for text in found), decode != verify)
                self.assertEqual(any("misreads every row" in text for text in found), verify % 4 != 0)

    def test_no_row(self):
        model = Writer()
        g = model.graph("verify")
        x = g.tensor([])
        model.signature(g, {"x": x}, {"logits": x})
        with self.assertRaisesRegex(Refused, "a single number"):
            Model(Source(bytes(model.serialize()))).signature("verify")

    def whole(self, decode, verify, filled=True):
        model = Writer()
        for name, rows, count in (("decode", 1, decode), ("verify", 3, verify)):
            g = model.graph(name)
            x = g.tensor([1, rows, count])
            y = whole_groups.fill(g, x) if filled else g.concat([x], 2)
            model.signature(g, {"x": x}, {"logits": y})
        return model.serialize()

    def reshaped(self, data, shape):
        """The filling of verify, [1, 3, 2], with another shape over the same bytes."""
        import struct
        old = struct.pack("<4i", 3, 1, 3, 2)
        self.assertEqual(data.count(old), 1)
        at = data.index(old)
        data[at : at + 16] = struct.pack("<4i", 3, *shape)
        return data


class Files(DraftCase):
    def test_draft_command(self):
        with (patch.object(test_original, "VOCAB", 130), patch.object(draft_fixture, "VOCAB", 130),
              patch.object(draft_fixture, "LANGUAGE", replace(draft_fixture.LANGUAGE, vocab=130))):
            original, drafter = original_at(self.work, "original", vocab_size=130), drafter_at(self.work, "drafter")
        old = self.build(original, "old.litertlm", "--bits", 8)
        for source in ("copy", drafter):
            with self.subTest(source=source):
                new, _, _ = self.write(old, source, "--no-test")
                model = _open(File(new))
                self.assertEqual([model.signature(name).row for name in ("decode", "verify")], [132, 132])
                self.assertEqual(model.signature("verify").outputs["logits"].shape[-1], 130)
                self.assertFalse([b for b in contract.broken(model) if b.check == "rows_of_scores"])
                ends = {int(g.subgraph(name).tensors[g.ports(name)[1]["logits"]].shape[-1])
                        for g in File(new).helpers for name in g.signatures if "logits" in g.ports(name)[1]}
                self.assertEqual(ends, {132})
                new.unlink()
                (self.work / "report.json").unlink()


if __name__ == "__main__":
    unittest.main()

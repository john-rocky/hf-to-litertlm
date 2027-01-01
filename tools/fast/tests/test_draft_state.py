"""Draft once with short convolutions. Refuse language matrices with 16-bit numbers."""

import unittest
from unittest.mock import patch

from tests import tiny_file
from tests.draft_fixture import DraftCase, drafter_at, original_at
from tests.test_half_matrices import matrix as half_matrix


class DraftState(DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.drafter = drafter_at(cls.folder, "drafter")

    def test_short_convolutions(self):
        original = original_at(self.work, "lfm2", "lfm2")
        old = self.build(original, "lfm2.litertlm", "--bits", 8, context=68)
        new, report, _ = self.write(old, self.drafter, "--no-test")
        self.assertEqual(report["meant_for"]["path"], "gpu")
        self.assertEqual([x["passed"] for x in report["test"]["checks"]], [True, True, None, None, None])
        once = new.rename(self.work / "once.litertlm")
        self.refused("The file holds a draft model already. Take the file that it was made from.", old=once)

    def test_sixteen_bit_matrices_are_refused(self):
        old = self.work / "half.litertlm"
        with patch.object(tiny_file._Graph, "matrix", half_matrix):
            tiny_file.write_tiny_file(old)
        self.refused("This tool has no form for the file with a draft model: some of its matrices are kept in 16 or 32 bits.", old=old, drafter=self.drafter)


if __name__ == "__main__":
    unittest.main()

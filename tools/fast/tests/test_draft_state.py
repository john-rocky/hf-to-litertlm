"""Refuse layers with state and language matrices with 16-bit numbers."""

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

    def test_layers_with_state_are_refused(self):
        for kind, why in (
            ("lfm2", "the language model has convolution-only layers that cannot go back behind a wrong draft"),
        ):
            with self.subTest(kind=kind):
                original = original_at(self.work, kind, kind)
                old = self.build(original, f"{kind}.litertlm", "--bits", 8, context=68)
                self.refused(f"This tool has no form for the file with a draft model: {why}.", old=old, drafter=self.drafter)

    def test_sixteen_bit_matrices_are_refused(self):
        old = self.work / "half.litertlm"
        with patch.object(tiny_file._Graph, "matrix", half_matrix):
            tiny_file.write_tiny_file(old)
        self.refused("This tool has no form for the file with a draft model: some of its matrices are kept in 16 or 32 bits.", old=old, drafter=self.drafter)


if __name__ == "__main__":
    unittest.main()

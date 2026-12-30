"""Draft models and files whose sizes meet other numbers in the graphs."""

import json
import unittest

from tests.draft_fixture import LANGUAGE, LocalDraftCase, drafter_at
from tests.test_drafter import write_drafter


class DraftRegressions(LocalDraftCase):
    context = 80

    def test_dspark_with_a_sixteen_column_shift_matrix_can_be_written(self):
        settings = json.loads((self.drafter / "config.json").read_text()) | {"markov_rank": 16}
        narrow = write_drafter(self.work / "narrow-dspark", settings, LANGUAGE)
        _, report, done = self.write(self.old, narrow, "--no-test")
        self.check_results(report, done, None)

    def test_dflash_with_one_draft_and_a_512_slot_cache_passes_the_proof(self):
        old = self.build(self.original, "longer.litertlm", "--bits", 8, context=512)
        drafter = drafter_at(self.work, "one-dflash", "dflash")
        _, report, done = self.write(old, drafter, "--drafts", 1, "--no-test")
        self.check_results(report, done, None)


if __name__ == "__main__":
    unittest.main()

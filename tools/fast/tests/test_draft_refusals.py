"""Refusals from the public draft command and the files they leave behind."""

import json
import unittest

from tests import tiny_file
from tests.draft_fixture import LocalDraftCase, drafter_at
from tests.test_original import HIDDEN, VOCAB


class DraftRefusals(LocalDraftCase):
    context = 68

    def test_a_file_in_another_form_is_refused(self):
        old = self.work / "foreign.litertlm"
        tiny_file.write_tiny_file(old)
        self.refused(
            "The file is not in the form in which this tool writes one. Run `uv run fast.py file OLD FAST.litertlm` first and take FAST.litertlm here, "
            "or name the --form words with which it was written.",
            old=old,
        )

    def test_a_drafter_for_a_different_size_or_vocabulary_is_refused(self):
        for key, width, vocab in (("hidden_size", 128, VOCAB), ("vocab_size", HIDDEN, 256)):
            with self.subTest(setting=key):
                drafter = drafter_at(self.work, key)
                config = drafter / "config.json"
                settings = json.loads(config.read_text())
                settings[key] = width if key == "hidden_size" else vocab
                config.write_text(json.dumps(settings))
                self.refused(
                    f"This tool has no form for the draft model: hidden_size and vocab_size say it is made for a model with {width} numbers a token and {vocab} tokens, "
                    f"and this one has {HIDDEN} and {VOCAB}.",
                    drafter=drafter,
                )

    def test_a_drafter_with_another_models_table_is_refused(self):
        drafter = drafter_at(self.work, "wrong-table", table=True)
        self.refused("The draft model holds the token table of another model than this one. Take one that was trained for the very model in the file.",
                     drafter=drafter)

    def test_the_runtime_is_too_old(self):
        self.refused("A file with a draft model needs LiteRT-LM 0.21.0 or later, not 0.20.0.", "--runtime", "0.20.0", code=2)

    def test_nine_drafts_are_too_many(self):
        self.refused("--drafts 9: this draft model writes 1 to 6 drafts for a pass.", "--drafts", 9, code=2)

    def test_new_is_already_there(self):
        self.refused(f"{self.work / 'new.litertlm'} is there already; this tool never writes over a file", code=2, existing=True)

    def test_old_is_missing(self):
        old = self.work / "missing.litertlm"
        self.refused(f"there is no .litertlm file {old} on this machine", old=old, code=2)


if __name__ == "__main__":
    unittest.main()

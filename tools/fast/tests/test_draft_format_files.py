"""Write small files and check both the graph and the packed bytes."""
from tests.draft_fixture import LocalDraftCase, LANGUAGE
from tests.test_draft_formats import BIASED, SECOND, SPARK
from tests.test_drafter import write_drafter
from tests.test_original import tensors


class DraftFiles(LocalDraftCase):
    context = 96

    def check_file(self, settings, **extra):
        checkpoint = write_drafter(self.work / "draft", settings | dict(vocab_size=LANGUAGE.vocab), LANGUAGE, **extra)
        _, report, done = self.write(self.old, checkpoint, "--drafts", 3, "--no-test")
        self.check_results(report, done, None)

    def test_bias_and_rotation(self):
        self.check_file(BIASED)

    def test_both_tables(self):
        original = tensors("llama")
        self.check_file(SPARK, **{"embed_tokens.weight": original["model.embed_tokens.weight"],
                                  "lm_head.weight": -original["lm_head.weight"]})

    def test_default_rotation(self):
        self.check_file(SECOND)

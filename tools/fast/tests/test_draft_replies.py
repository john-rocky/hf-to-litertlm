"""A language model and drafter that agree in the released runtime."""

import unittest

from tests.draft_fixture import DraftCase, drafter_at, original_at, size_and_hash
from tests.test_original import tensors


class DraftReplies(DraftCase):
    def test_a_pair_with_right_drafts_exits_zero(self):
        self.pair()

    def test_one_prompt_graph(self):
        report = self.pair("--prompt-lengths", 256, context=512, draft_options=("--no-gpu",))
        self.assertEqual(report["prompt_lengths"], [256])

    def pair(self, *options, context=256, draft_options=()):
        weights = tensors("llama")
        # Give every token a positive first column. Only token 16 scores from it.
        weights["model.embed_tokens.weight"][:, 0] = 2
        weights["lm_head.weight"][:] = 0
        weights["lm_head.weight"][16, 0] = 2
        for name, value in weights.items():
            if name.startswith("model.layers.") and value.ndim == 2:
                value[:] = 0
        original = original_at(self.work, "repeat-language", weights=weights)
        old = self.build(original, "repeat.litertlm", "--bits", 8, *options, context=context)
        drafter = drafter_at(self.work, "repeat-drafter", "dflash")
        output, report, done = self.write(old, drafter, *draft_options)
        self.assertEqual(report["drafts"]["kind"], "dflash")
        self.assertEqual(report["output"], {"path": str(output), **size_and_hash(output)})
        replies = self.check_results(report, done, True)
        self.check_runtime_report(replies, True)
        for reply in replies["replies"]["on"]:
            self.assertEqual(set(reply["text"].split()), {"word13"})
        return report


if __name__ == "__main__":
    unittest.main()

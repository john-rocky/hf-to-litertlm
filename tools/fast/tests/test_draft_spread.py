"""A spread model with and without the original that the drafter needs."""

import json
import unittest

import numpy as np

from fast.container import Container
from tests.draft_fixture import DraftCase, drafter_at, original_at
from tests.test_original import FFN, HEADS, HIDDEN, KEYS, VOCAB, tensors


class SpreadModel(DraftCase):
    def test_spread_model_needs_the_original(self):
        training = original_at(self.work, "spread-language")
        tokenizer = training / "tokenizer.json"
        settings = json.loads(tokenizer.read_text())
        settings["pre_tokenizer"] = {"type": "WhitespaceSplit"}
        tokenizer.write_text(json.dumps(settings))
        words = " ".join(f"word{i}" for i in range(VOCAB - 3))
        text = self.work / "talks.json"
        text.write_text(json.dumps([[words, words] for _ in range(50)]))
        old = self.build(training, "spread.litertlm", "--bits", 4, "--rounding", "text", "--spread", "--text", text, context=192)
        drafter = drafter_at(self.work, "spread-dflash", "dflash")
        self.refused(
            "The output matrix of this file holds the gain of the last norm, and the draft model has to know it. Name the original of the language model with --original.",
            old=old, drafter=drafter, code=2,
        )
        wide = {}
        for name, value in tensors("llama").items():
            repeats = (1, 2) if name in ("model.embed_tokens.weight", "lm_head.weight") else (2,) * value.ndim
            wide[name] = np.tile(value, repeats)
        wrong = original_at(self.work, "wide-language", weights=wide, hidden_size=2 * HIDDEN,
                            intermediate_size=2 * FFN, num_attention_heads=2 * HEADS, num_key_value_heads=2 * KEYS)
        self.refused(f"{wrong} is not the original of OLD: its hidden_size is {2 * HIDDEN}, and OLD has {HIDDEN}. Name the right model with --original.",
                     "--original", wrong, old=old, drafter=drafter, code=2)
        broken = original_at(self.work, "wide-norm-language", weights=tensors("llama") | {"model.norm.weight": wide["model.norm.weight"]})
        self.refused(f"model.norm.weight has the shape [{2 * HIDDEN}]; config.json asks for [{HIDDEN}].",
                     "--original", broken, old=old, drafter=drafter)
        zeros = tensors("llama")
        zeros["model.norm.weight"][0] = 0
        zero = original_at(self.work, "zero-gain-language", weights=zeros)
        self.refused(f"model.norm.weight of {zero} holds zeros or values that are not finite numbers.",
                     "--original", zero, old=old, drafter=drafter)
        output, report, done = self.write(old, drafter, "--original", training, "--no-test")
        self.check_results(report, done, None)
        self.assertIs(report["drafts"]["spread"], True)
        notes = Container(str(output)).system
        self.assertIn("--original", notes["made_with"])
        self.assertNotIn(str(self.folder), str(notes))


if __name__ == "__main__":
    unittest.main()

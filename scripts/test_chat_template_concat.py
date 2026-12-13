"""Offline tokenizer-bound checks for the upstream tokenizer_config.json templates.

skt/A.X-4.0-Light @ ba21c20ea1b31ded1ec3e2fb432335077dc4be98
ministral/Ministral-3b-instruct @ 2c95908929198d6e69af8638f0dbbd9bc6b93f9e
"""
import sys
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chat_template_dual import cases, messages, render_native
from convert import prepare_template

FIXTURES = HERE.parent / "tests/fixtures/chat_templates"


class Concat(unittest.TestCase):
    def prepare(self, model, bos, eos):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        source = (FIXTURES / (model + ".jinja")).read_bytes().decode()
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({bos: 0, eos: 1})),
                                      bos_token=bos, eos_token=eos, chat_template=source)
        tok.save_pretrained(path)
        record, override = prepare_template({"decisions": {}}, path, path / "out")
        final = override.read_text()
        for name, turns, kwargs in cases(source):
            for prompt in (True, False):
                ref = tok.apply_chat_template(messages(turns, "string"), tokenize=False,
                                              add_generation_prompt=prompt, **kwargs)
                for form in ("parts", "string"):
                    with self.subTest(model=model, case=name, form=form, generation=prompt):
                        self.assertEqual(render_native(final, messages(turns, form), prompt, kwargs), ref)
        return tok, record, final

    def test_ministral_repeats_bos_and_eos(self):
        tok, record, final = self.prepare("Ministral-3b-instruct", "<s>", "</s>")
        self.assertEqual(record["edits"], {"format_content": 1, "bos_literal": 2, "eos_literal": 1})
        self.assertIn("start_token=''", record["oracle"])
        chat = [{"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}]}]
        self.assertEqual(render_native(final, chat, True), "<s>user\na b</s>\n<s>assistant\n")

    def test_ax_with_tools_and_assistant_history(self):
        tok, record, final = self.prepare("A.X-4.0-Light", "<|endoftext|>", "<|im_end|>")
        self.assertEqual(record["edits"]["tools_length_default"], 1)
        turns = [("user", "질문"), ("assistant", "<think>thought</think>\n답변"), ("tool", "42")]
        for tools in ([], [{"type": "function", "function": {"name": "lookup"}}]):
            with self.subTest(tools=tools):
                ref = tok.apply_chat_template(messages(turns, "string"), tools=tools, tokenize=False,
                                              add_generation_prompt=True)
                self.assertEqual(render_native(final, messages(turns, "parts"), True, {"tools": tools}), ref)
                self.assertIn("<|assistant|>답변<|im_end|>", ref)
        chat = [{"role": "assistant"}]
        self.assertEqual(render_native(final, chat, False),
                         tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=False))


if __name__ == "__main__":
    unittest.main()

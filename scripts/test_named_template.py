#!/usr/bin/env python3
"""scripts/convert.py single_template / prepare_template on a set of named chat templates (tokenizer_config.json
"chat_template": [{"name": "default", ...}, {"name": "tool_use", ...}], the NousResearch/Hermes-2-Pro-Mistral-7B
form). The "default" template is proven and always written as the export's override, so litert-torch's builder never
sees the set (it stopped at packaging on it: "not enough values to unpack (expected 3, got 2)"); a set without a
default stops before the export. Needs the conversion environment (transformers, tokenizers, minijinja).

    python3 scripts/test_named_template.py
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("convert", HERE / "convert.py")
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)

DEFAULT = ("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
           "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
TOOL_USE = ("{{ 'TOOLS_PREAMBLE\n' }}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + "
            "message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}"
            "{{ '<|im_start|>assistant\n' }}{% endif %}")


def tokenizer_dir(d, templates):
    """A small fast tokenizer saved to d whose tokenizer_config.json holds `templates` as chat_template (list form)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {t: i for i, t in enumerate(["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "a", "b"])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    tok.save_pretrained(d)
    for extra in ("chat_template.jinja",):
        (Path(d) / extra).unlink(missing_ok=True)
    cfg_path = Path(d) / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["chat_template"] = templates
    cfg_path.write_text(json.dumps(cfg))
    return d


class Single(unittest.TestCase):
    def test_forms(self):
        lst = [{"name": "default", "template": "D"}, {"name": "tool_use", "template": "T"}]
        self.assertEqual(cv.single_template(lst), ("D", ["default", "tool_use"]))
        self.assertEqual(cv.single_template({"tool_use": "T", "default": "D"}), ("D", ["default", "tool_use"]))
        self.assertEqual(cv.single_template({"tool_use": "T"}), (None, ["tool_use"]))
        self.assertEqual(cv.single_template("S"), ("S", None))
        self.assertEqual(cv.single_template(None), (None, None))
        self.assertEqual(cv.single_template("  "), (None, None))


class Prepare(unittest.TestCase):
    def test_default_is_written_as_the_override(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            tokenizer_dir(src, [{"name": "default", "template": DEFAULT}, {"name": "tool_use", "template": TOOL_USE}])
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(src)
            self.assertIsInstance(tok.chat_template, dict)  # what the builder was handed before the fix
            report = {"decisions": {}}
            record, path = cv.prepare_template(report, Path(src), Path(out))
            self.assertIsNotNone(path)
            text = Path(path).read_text()
            self.assertNotIn("TOOLS_PREAMBLE", text)
            self.assertIn("<|im_start|>", text)
            self.assertEqual(record["named"], {"names": ["default", "tool_use"], "embedded": "default"})
            self.assertEqual(report["decisions"]["template"]["named"]["embedded"], "default")
            # transformers' own render (check_runtime_template's reference) takes the same default template
            msgs = [{"role": "user", "content": "a"}]
            ref = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            self.assertEqual(ref, "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n")

    def test_no_default_stops_before_the_export(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            tokenizer_dir(src, [{"name": "tool_use", "template": TOOL_USE}, {"name": "rag", "template": DEFAULT}])
            with self.assertRaises(SystemExit) as stop:
                cv.prepare_template({"decisions": {}}, Path(src), Path(out))
            self.assertEqual(stop.exception.code, 3)

    def test_get_chat_template_reads_the_default(self):
        with tempfile.TemporaryDirectory() as src:
            tokenizer_dir(src, [{"name": "default", "template": DEFAULT}, {"name": "tool_use", "template": TOOL_USE}])
            self.assertEqual(cv.get_chat_template(src), DEFAULT)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""scripts/convert.py sp_missing_added / install_tokenizer_json_for_added: a tokenizer whose tokenizer.model lacks
tokens added in tokenizer.json (the ChatML tokens of a Mistral fine-tune, NousResearch/Hermes-2-Pro-Mistral-7B) is
packed as the HF tokenizer.json, so the runtime reads "<|im_start|>" as one id; a tokenizer.model that holds every
token is still packed as is. Needs the conversion environment (transformers, sentencepiece, litert_torch).

    python3 scripts/test_sp_added_bundle.py
"""
import dataclasses
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("convert", HERE / "convert.py")
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)

TEXT = ("the cat sat on the mat and the dog ran to the park where a bird sang a song about the sun and the moon\n" * 40)


def train_sp(d):
    """A small Llama-style SentencePiece model (bpe, byte fallback) in d/tokenizer.model; returns its path."""
    import sentencepiece as spm
    corpus = Path(d) / "corpus.txt"
    corpus.write_text(TEXT)
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(Path(d) / "tokenizer"), vocab_size=300,
                                   model_type="bpe", byte_fallback=True, character_coverage=1.0,
                                   unk_id=0, bos_id=1, eos_id=2, pad_id=-1, minloglevel=2)
    return Path(d) / "tokenizer.model"


CHATML = ("{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + "
          "'<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def llama_tokenizer(d, added=(), template=None):
    """transformers' Llama tokenizer over d/tokenizer.model, with `added` special tokens on top."""
    from transformers import AutoTokenizer
    train_sp(d)
    (Path(d) / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "LlamaTokenizer", "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
         "add_bos_token": False, "add_eos_token": False, "legacy": False}))
    tok = AutoTokenizer.from_pretrained(d)
    if added:
        tok.add_tokens(list(added), special_tokens=True)
    if template:
        tok.chat_template = template
    return tok


@dataclasses.dataclass
class Out:
    tokenizer_model_path: str = None


class Missing(unittest.TestCase):
    def test_fake_tokenizer(self):
        with tempfile.TemporaryDirectory() as d:
            model = train_sp(d)
            tok = types.SimpleNamespace(vocab_file=str(model), added_tokens_decoder={
                0: types.SimpleNamespace(content="<unk>"), 300: types.SimpleNamespace(content="<|im_end|>"),
                301: types.SimpleNamespace(content="<|im_start|>")})
            self.assertEqual(cv.sp_missing_added(tok), [(300, "<|im_end|>"), (301, "<|im_start|>")])
            tok.added_tokens_decoder = {0: types.SimpleNamespace(content="<unk>")}
            self.assertEqual(cv.sp_missing_added(tok), [])

    def test_not_a_sentencepiece_tokenizer(self):
        self.assertEqual(cv.sp_missing_added(types.SimpleNamespace(vocab_file=None)), [])
        self.assertEqual(cv.sp_missing_added(types.SimpleNamespace(vocab_file="/x/vocab.json")), [])


class Export(unittest.TestCase):
    def setUp(self):
        from litert_torch.generative.export_hf.core import export_lib
        self.export_lib = export_lib
        self.orig = export_lib.export_tokenizer
        self.report = {"decisions": {}}
        cv.install_tokenizer_json_for_added(self.report)

    def tearDown(self):
        self.export_lib.export_tokenizer = self.orig

    def export(self, tok, work):
        src = types.SimpleNamespace(tokenizer=tok)
        cfg = types.SimpleNamespace(work_dir=work)
        return self.export_lib.export_tokenizer(src, cfg, Out())

    def test_added_tokens_pack_tokenizer_json(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as w:
            tok = llama_tokenizer(d, added=("<|im_start|>", "<|im_end|>", "<pad9>"), template=CHATML)
            self.assertTrue(str(tok.vocab_file).endswith("tokenizer.model"), tok.vocab_file)
            self.assertEqual(len(cv.sp_missing_added(tok)), 3)
            self.assertEqual([t for _, t in cv.sp_missing_used(tok)], ["<|im_start|>", "<|im_end|>"])
            out = self.export(tok, w)
            self.assertTrue(out.tokenizer_model_path.endswith("tokenizer.json"), out.tokenizer_model_path)
            self.assertEqual(self.report["decisions"]["tokenizer_bundle"]["sp_lacks_used"], 2)
            self.assertEqual(self.report["decisions"]["tokenizer_bundle"]["file"], "tokenizer.json")
            self.assertTrue(str(tok.vocab_file).endswith("tokenizer.model"))   # restored after the call
            saved = json.loads(Path(out.tokenizer_model_path).read_text())
            self.assertIn("<|im_start|>", [a["content"] for a in saved.get("added_tokens", [])])

    def test_padding_only_packs_tokenizer_model(self):
        """added tokens no prompt uses (padding) leave the tokenizer.model bundle as it was"""
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as w:
            tok = llama_tokenizer(d, added=("<pad1>", "<pad2>"), template=CHATML.replace("<|im_start|>", "[")
                                  .replace("<|im_end|>", "]"))
            self.assertEqual(len(cv.sp_missing_added(tok)), 2)
            self.assertEqual(cv.sp_missing_used(tok), [])
            out = self.export(tok, w)
            self.assertTrue(out.tokenizer_model_path.endswith("tokenizer.model"), out.tokenizer_model_path)
            self.assertNotIn("tokenizer_bundle", self.report["decisions"])

    def test_complete_tokenizer_model_packs_as_is(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as w:
            tok = llama_tokenizer(d)
            self.assertEqual(cv.sp_missing_added(tok), [])
            out = self.export(tok, w)
            self.assertTrue(out.tokenizer_model_path.endswith("tokenizer.model"), out.tokenizer_model_path)
            self.assertNotIn("tokenizer_bundle", self.report["decisions"])

    def test_eos_in_the_prompt_uses_the_hf_tokenizer_and_proves_the_final_bytes(self):
        from chat_template_dual import cases, messages, render_native, sha
        from tokenizers import Tokenizer
        template = ("{{ bos_token }}{% for m in messages %}"
                    "{{ m.role + ':' + m.content + eos_token }}{% endfor %}")
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as w:
            tok = llama_tokenizer(d, template=template)
            tok.save_pretrained(d)
            record, override = cv.prepare_template(self.report, Path(d), Path(w))
            out = self.export(tok, w)
            self.assertEqual(Path(out.tokenizer_model_path).name, "tokenizer.json")
            packed = Tokenizer.from_file(out.tokenizer_model_path)
            for name, turns, extra in cases(template):
                want = tok.apply_chat_template(messages(turns, "string"), tokenize=False,
                                               add_generation_prompt=True)
                got = render_native(override.read_text(), messages(turns, "parts"), True, extra)
                self.assertEqual(tok.bos_token + got, want, name)
                self.assertEqual(record["cases"][name]["reference"]["sha256"], sha(want))
                self.assertEqual(packed.encode(got, add_special_tokens=False).ids,
                                 tok.encode(got, add_special_tokens=False))

    def test_unrepaired_token_variable_mismatch_stops_before_export(self):
        template = ("{% for m in messages %}{{ m.role + ':' + m.content }}{{ unk_token }}"
                    "{% endfor %}")
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as w:
            tok = llama_tokenizer(d, template=template)
            tok.save_pretrained(d)
            with self.assertRaises(SystemExit) as stop:
                cv.prepare_template(self.report, Path(d), Path(w))
            self.assertEqual(stop.exception.code, 3)
            self.assertFalse((Path(w) / "chat_template.bundle.jinja").exists())


if __name__ == "__main__":
    unittest.main()

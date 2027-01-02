"""A base model without a chat template: the file goes on with the text that it gets."""
import json
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO

import litert_lm as lm
import numpy as np

from fast import metadata, model
from fast.container import Container
from fast.errors import Refused
from fast.template_render import plain_template, read_template, render
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import Folder, tensors, write_original


class PlainTemplate(Folder):
    def say(self, **settings):
        folder = write_original(self.folder, "llama")
        (folder / "chat_template.jinja").unlink()
        (folder / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|start|>", "eos_token": "<|end|>"} | settings))
        return folder

    def test_the_start_token(self):
        folder = self.say()
        tokenizer = json.loads((folder / "tokenizer.json").read_text())
        start = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<|start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]}
        bare = {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}]}
        for said, step, starts in ((None, None, False), (True, None, True), (False, start, False), (None, start, True), (None, bare, False),
                                   (None, {"type": "Sequence", "processors": [{"type": "ByteLevel"}, start]}, True)):
            with self.subTest(said=said, step=step):
                self.say(**({} if said is None else {"add_bos_token": said}))
                (folder / "tokenizer.json").write_text(json.dumps(tokenizer | {"post_processor": step}))
                talk = [{"role": "user", "content": "word1 word2"}, {"role": "assistant", "content": " word3"}, {"role": "user", "content": [{"type": "text", "text": " word4"}]}]
                self.assertEqual(render(plain_template(folder), talk, bos_token="<|start|>", add_generation_prompt=True),
                                 "<|start|>" * starts + "word1 word2 word3 word4")

    def test_a_start_token_of_another_name(self):
        folder = self.say()
        tokenizer = json.loads((folder / "tokenizer.json").read_text())
        other = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "begin", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                 "special_tokens": {"begin": {"id": "begin", "ids": [1], "tokens": ["<|end|>"]}}}
        for step, start in ((other, "<|end|>"), ({"type": "RobertaProcessing", "sep": ["<|end|>", 1], "cls": ["<|start|>", 0]}, "<|start|>")):
            with self.subTest(step=step["type"]):
                (folder / "tokenizer.json").write_text(json.dumps(tokenizer | {"post_processor": step}))
                self.assertEqual(render(plain_template(folder), [{"role": "user", "content": "word1"}], bos_token="<|start|>"), start + "word1")

    def test_sentence_piece_default(self):
        from tests.test_draft_sentencepiece import field, pieces
        from tests.test_sentence_piece import WORDS

        data = pieces(WORDS) + field(2, 2, field(3, 0, b"\x02")) + field(3, 2, field(4, 0, b"\0"))
        (self.folder / "tokenizer.model").write_bytes(data)
        (self.folder / "tokenizer_config.json").write_text('{"tokenizer_class":"LlamaTokenizer"}')
        tokenizer = metadata.Tokenizer(self.folder, len(WORDS))
        self.assertEqual(render(plain_template(self.folder), [], **tokenizer.special), "<s>")

    def test_two_start_tokens(self):
        folder = self.say()
        path = folder / "tokenizer.json"
        doc = json.loads(path.read_text())
        tokens = ["<|start|>", "<|end|>"]
        for groups in ([tokens], [[t] for t in tokens]):
            names = {str(i): dict(tokens=group, ids=[tokens.index(t) + 1 for t in group]) for i, group in enumerate(groups)}
            single = [dict(SpecialToken=dict(id=k)) for k in names] + [dict(Sequence=dict(id="A"))]
            doc["post_processor"] = dict(type="TemplateProcessing", single=single, special_tokens=names)
            path.write_text(json.dumps(doc))
            self.assertEqual(render(plain_template(folder), [{"content": "word1"}], bos_token=tokens[0]), "".join(tokens) + "word1")

    def test_a_file_named_plain_comes_first(self):
        path = self.folder / "plain"
        path.write_text("{{ messages[0].content }}")
        self.assertEqual(read_template(path, self.folder), "{{ messages[0].content }}")

    def test_the_command(self):
        weights = tensors("llama")
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            weights[name] = np.random.default_rng(0).normal(0, .1, (259, weights[name].shape[1])).astype("f4")
        folder = write_original(self.folder, "llama", weights, vocab_size=259)
        byte_tokenizer(folder / "tokenizer.json")
        (folder / "chat_template.jinja").unlink()
        (folder / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|start|>", "eos_token": "<|end|>", "add_bos_token": True}))
        parser, path = ArgumentParser(), folder / "new.litertlm"
        model.add_model_command(parser.add_subparsers())
        words = ["model", str(folder), str(path), "--bits", "8", "--threads", "1", "--context", "256", "--path", "cpu", "--no-gpu"]
        for more, status in (([], 3), (["--template", "plain"], 0)):
            args = parser.parse_args(words + more)
            with redirect_stdout(StringIO()) as log:
                try:
                    found = args.run(args)
                except Refused as reason:
                    self.assertIn("--template plain", str(reason))
                    found = 3
            self.assertEqual(found, status, log.getvalue())
        with lm.Engine(str(path), backend=lm.Backend.CPU(), cache_dir=":nocache") as engine, engine.create_conversation() as chat:
            self.assertEqual(chat.render_message_to_string("Once upon"), "Once upon")
        file = Container(path)  # its first section holds the metadata
        meta = metadata.LlmMetadata.FromString(bytes(file.data(file.sections[0])))
        self.assertEqual(meta.start_token.token_str, "<|start|>")  # the runtime writes it in front of the first prompt

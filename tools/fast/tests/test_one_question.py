"""A first prompt still has to agree with the author when the template refuses a second."""
import json
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from fast import check, check_original, line_ends, metadata, model
from fast.chat_template import AGAIN, ONE_QUESTION, USER, Chat
from fast.check_template import small_config
from fast.container import Container
from fast.errors import Refused, TemplateError, Unusable
from fast.template_render import PLAIN, parts, read_example, render
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import Folder, VOCAB, tensors, write_original


GUARD = """Assess the last {{ messages[-1].role }}.
{{ messages[-1].content }}
{% if enable_thinking %}Think first.{% endif %}Verdict:"""
TRANSLATE = """{%- if messages[0]['role'] != 'user' -%}
    {{ raise_exception("Conversations must start with a user prompt.") }}
{%- endif -%}
{%- for message in messages -%}
    {%- set content_str = message["content"] -%}
    {%- if '<<<text>>>' not in content_str -%}
        {{ raise_exception("Use <<<text>>> before the text to translate.") }}
    {%- endif -%}
    {%- set text_start = content_str.find('<<<text>>>') + 10 -%}
    {{- content_str[text_start:] | trim -}}
{%- endfor -%}"""


class First(Folder):
    def setUp(self):
        super().setUp()
        write_original(self.folder, "llama", eos_token_id=2)
        self.config = small_config(VOCAB, 512)

    def test_only_the_first_turn(self):
        with self.assertRaisesRegex(Refused, "--one-question"):
            metadata.describe(self.folder, self.config, GUARD)
        _, notes, chat = metadata.describe(self.folder, self.config, GUARD, one_question=True)
        self.assertEqual(notes.count(ONE_QUESTION), 1)
        self.assertEqual(len(chat.cases()), 6)
        self.assertEqual(chat.read_again() + chat.tool_cases() + chat.thought_cases(), [])
        self.assertIsNone(chat.difference())
        with self.assertRaisesRegex(TemplateError, "Start a new one"):
            render(chat.template, parts([USER, AGAIN]), add_generation_prompt=True)

    def test_json_in_a_text_part(self):
        body = "{% for m in messages %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endfor %}"
        chat = Chat(body, {}, one_question=True, example='Use {"x":"y"}')
        self.assertEqual(render(chat.template, parts([USER])), USER["content"])

    def test_private_example_is_no_thought_mark(self):
        for text in ("<prethink-account-724>", "Explain [THINK]"):
            sections, _, chat = metadata.describe(self.folder, self.config, PLAIN, example=text)
            self.assertIsNone(chat.thought)
            self.assertNotIn(text.encode(), sections[0][2])

    def test_kimi_end_of_answer(self):
        from tests.moon_model import source

        body = (source("kimi_vl") / "chat_template.jinja").read_text()
        path = self.folder / "tokenizer.json"
        path.write_text(path.read_text().replace("<|start|>", "<|im_end|>"))
        (self.folder / "config.json").write_text('{"model_type":"kimi_vl","eos_token_id":2}')
        sections, _, _ = metadata.describe(self.folder, self.config, body, one_question=True)
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertEqual([s.token_ids.ids[0] for s in meta.stop_tokens], [2, 1])

    def test_no_answer_in_the_template(self):
        (self.folder / "config.json").write_text('{"model_type":"kimi_vl","eos_token_id":2}')
        _, _, chat = metadata.describe(self.folder, self.config, "{{ messages[0].content }}", one_question=True, example="Say <|start|>")
        self.assertEqual(chat.answer_end, "")

    def test_one_question_keeps_the_guard_stops(self):
        body = "{% for m in messages %}{{ m.content }}<|start|>{% endfor %}"
        sections, _, _ = metadata.describe(self.folder, self.config, body, one_question=True)
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertEqual([s.token_ids.ids[0] for s in meta.stop_tokens], [2])

    def test_an_example_alone_does_not_allow_lost_answers(self):
        with self.assertRaisesRegex(Refused, "--one-question"):
            metadata.describe(self.folder, self.config, GUARD, example="Is this safe?")
        body = "{% for m in messages %}{{ m.role + m.content }}{% endfor %}"
        chat = Chat(body, {}, example="Is this safe?")
        self.assertFalse(chat.second_question_fails())
        self.assertEqual(len(chat.cases()), 4)
        for _, talk, *_ in chat.cases():
            users = [m["content"] for m in talk if m["role"] == "user"]
            self.assertEqual(users[0], "Is this safe?")
            self.assertEqual(len(users), len(set(users)))
        conditional = ("{% if messages[0].content != messages[-1].content and messages[-1].role == 'user' %}"
                       "{{ messages[-1].content }}{% else %}" + body + "{% endif %}")
        for example in ("Hello", AGAIN["content"]):
            with self.assertRaisesRegex(Refused, "--one-question"):
                metadata.describe(self.folder, self.config, conditional, example=example)
        self.assertNotIn("Is this safe?", chat.template)

    def test_follow_up_keeps_the_format(self):
        body = """{% for m in messages %}
                  {% if m.role == 'user' and m.content not in ['<q>Hello</q>', '<q>Again</q>'] %}
                  {{ raise_exception('Use a question') }}{% endif %}
                  {{ m.content }}{% endfor %}"""
        _, notes, chat = metadata.describe(self.folder, self.config, body, example="<q>Hello</q>")
        self.assertEqual(chat.again["content"], "<q>Again</q>")
        self.assertFalse(any("not verified" in note for note in notes))
        self.assertFalse(chat.second_question_fails())
        loses_answer = body.replace("{{ m.content }}", "{% if loop.last %}{{ m.content }}{% endif %}")
        with self.assertRaisesRegex(Refused, "--one-question"):
            metadata.describe(self.folder, self.config, loses_answer, example="<q>Hello</q>")

    def test_follow_up_is_unverified(self):
        body = """{% for m in messages %}
                  {% if m.role == 'user' and m.content != 'Hello' %}{{ raise_exception('Say Hello') }}{% endif %}
                  {{ m.content }}{% endfor %}"""
        _, notes, chat = metadata.describe(self.folder, self.config, body, example="Hello")
        self.assertTrue(any("second turn" in note and "not verified" in note for note in notes))
        self.assertFalse(chat.one_question)
        self.assertFalse(any(len(talk) > 2 for _, talk, *_ in chat.cases()))

    def test_message_errors(self):
        for example in (None, "no markers"):
            with self.assertRaisesRegex(Refused, "Use <<<text>>>.*--example"):
                metadata.describe(self.folder, self.config, TRANSLATE, example=example, one_question=True)
        path = self.folder / "example"
        for data in (None, b"\xff", b"  \n"):
            if data is not None:
                path.write_bytes(data)
            with self.assertRaisesRegex(Unusable, "--example"):
                read_example(path)

    def test_file_and_finished_prompt_check(self):
        weights = tensors("llama")
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            weights[name] = np.random.default_rng(0).normal(0, .1, (259, weights[name].shape[1])).astype("f4")
        write_original(self.folder, "llama", weights, vocab_size=259, eos_token_id=2)
        full = self.folder / "tokenizer.json"
        byte_tokenizer(full)
        vocab = json.loads(full.read_text())["model"]["vocab"]
        full.unlink()
        (self.folder / "vocab.json").write_text(json.dumps(vocab))
        (self.folder / "merges.txt").write_text("#version: 0.2\n")
        settings = dict(tokenizer_class="GPT2Tokenizer", bos_token=None, eos_token="<|end|>", unk_token="<unk>")
        (self.folder / "tokenizer_config.json").write_text(json.dumps(settings))
        path = self.folder / "example"
        path.write_text("<<<text>>>Bonjour!\n", encoding="utf-8")
        (self.folder / "chat_template.jinja").write_text(TRANSLATE)
        output = self.folder / "new.litertlm"
        parser = ArgumentParser()
        commands = parser.add_subparsers()
        model.add_model_command(commands)
        check.add_test_command(commands)
        help_text = commands.choices["model"].format_help()
        self.assertIn("--example FILE", help_text)
        self.assertIn("--one-question", help_text)
        args = parser.parse_args(["model", str(self.folder), str(output), "--bits", "8", "--threads", "1", "--no-gpu", "--context", "256",
                                  "--example", str(path), "--one-question"])
        with redirect_stdout(StringIO()) as log:
            code = args.run(args)
        self.assertEqual(code, 0, log.getvalue())
        self.assertEqual(log.getvalue().count("look at   " + ONE_QUESTION), 1)
        file = Container(output)
        self.assertFalse(full.exists())
        section = next(s for s in file.sections if s.kind == "HF_Tokenizer_Zlib")
        self.assertEqual(line_ends.unpack(file.data(section))[1], vocab)
        made = file.system["made_with"]
        self.assertIn("--one-question", made)
        self.assertIn("--example FILE (sha256 ", made)
        self.assertNotIn(str(path), made)
        chat = Chat(TRANSLATE, {}, example=read_example(path), one_question=True)
        cases = chat.cases()
        self.assertEqual([x[-1] for x in cases], ["Bonjour!"])
        self.assertNotIn("Bonjour!", chat.template)
        self.assertNotIn("second question", log.getvalue())
        checks = {item["name"]: item for item in args.report["test"]["checks"]}
        self.assertEqual(checks["prompts"]["prompts"][0]["runtime"], "Bonjour!")
        self.assertIn("reply to --example", checks["answers"]["sentence"])
        self.assertTrue(checks["answers"]["example"]["received"])
        self.assertFalse(any("--example" in item["task"] for item in checks["answers"]["tasks"]))
        self.assertTrue(checks["prompts"]["one_question"])
        again = parser.parse_args(["check", str(self.folder), str(output), "--threads", "1", "--no-gpu", "--example", str(path)])
        with redirect_stdout(StringIO()) as log:
            self.assertEqual(again.run(again), 0, log.getvalue())
        self.assertIn("reply to --example", log.getvalue())
        for wrong in (None, path):
            path.write_text("Another message")
            report = check.test_report(self.folder, output, threads=1, no_gpu=True, example=wrong, tell=lambda x: None)
            self.assertFalse(report["passed"])
            self.assertIn("--example", report["verdict"])

    def test_missing_guard(self):
        from fast.check_template import small_model

        body = "{% for m in messages %}{{ m.content }}{% endfor %}"
        chat = Chat(body, {}, one_question=True)
        with small_model(self.folder, self.config, body) as path:
            line = check_original.compare_prompts(path, chat.cases(), one_question=True)
        self.assertFalse(line.passed)
        self.assertIn("second user message", line.sentence)

    def test_example_did_not_fit(self):
        from unittest.mock import patch
        from fast import answer_tasks, check_answers

        for text in ("", "   ", "Paris"):
            found = {task: (False, text) for task in "012456"}
            found[answer_tasks.TOO_LONG] = ["3"]
            with (self.subTest(text=text), patch.object(check_answers, "File") as file,
                  patch.object(check_answers, "_ask", return_value=(found, None, None))):
                file.return_value.decoder.slots.return_value = 256
                line = check_original.judge_answers("file", 1, example="Hello " * 208)
                self.assertEqual(line.passed, bool(text.strip()))
                self.assertIn("--example was not asked", line.sentence)
                self.assertIn(answer_tasks.EXAMPLE, line.details["left_out"])
                self.assertEqual(line.details["example"]["status"], "inconclusive")
                if not text.strip():
                    self.assertIn("nothing at all", line.sentence)

    def test_example_reply(self):
        from unittest.mock import patch

        for reply in ("nonsense", ""):
            with patch("fast.check_answers.answers", return_value=([("a nonempty reply to --example", reply, bool(reply))], [], [], ([], []), None)):
                line = check_original.judge_answers("file", 1, example="Hello")
            self.assertEqual(line.passed, bool(reply))
            self.assertIn("reply to --example", line.sentence)
            self.assertNotIn("right", line.sentence)

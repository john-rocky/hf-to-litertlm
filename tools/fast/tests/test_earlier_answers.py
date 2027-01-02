"""A tool result and the question after it must agree on how the call began."""
import unittest

from fast.chat_template import AGAIN, ASSISTANT, CALLED, RESULT, SAID, SWITCHES, TOOL, USER, Chat, parts, render
from fast.tool_calls import FIRST, call


BODY = r"""{%- set ns = namespace(last_query_index=-1) %}
{%- for message in messages %}
    {%- if message.role == "user" %}{%- set ns.last_query_index = loop.index0 %}{%- endif %}
{%- endfor %}
{%- if tools %}{{ tools | tojson }}{% endif %}
{%- for message in messages %}
    {{- '<|im_start|>' + message.role + '\n' }}
    {%- if message.role == "assistant" %}
        {%- set reasoning_content = message.reasoning_content or '' %}
        {%- if loop.index0 > ns.last_query_index %}
            {{- '<think>\n' + reasoning_content + '\n</think>\n\n' }}
        {%- endif %}
    {%- endif %}
    {{- message.content }}
    {%- for tool_call in message.tool_calls %}
        {{- '<tool_call>' }}{{ tool_call.function | tojson }}{{ '</tool_call>' }}
    {%- endfor %}
    {{- '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"""
BARE = BODY.replace("ns.last_query_index %}", "ns.last_query_index and reasoning_content %}").replace(
    r"assistant\n' }}", r"assistant\n' }}{% if enable_thinking %}{{ '<think>\n' }}{% endif %}")
EMPTY = BODY.replace("last_query_index", "last_user_index").replace(
    """{%- if loop.index0 > ns.last_user_index %}
            {{- '<think>\\n' + reasoning_content + '\\n</think>\\n\\n' }}""",
    """{%- set keep_thinking = preserve_thinking or loop.index0 > ns.last_user_index -%}
        {%- if message.reasoning_content is defined and keep_thinking -%}
            {{- "<think>" + reasoning_content + "</think>" -}}
        {%- elif not keep_thinking -%}
            {{- "<think></think>" -}}""").replace(
    r"assistant\n' }}", r"assistant\n' }}{% if enable_thinking is false %}<think></think>{% else %}<think>{% endif %}")


class Earlier(unittest.TestCase):
    def test_calls_and_replies(self):
        for author in (BODY, BARE, EMPTY):
            with self.subTest(author=author):
                chat = Chat(author, {})
                self.assertIsNotNone(chat.calls)
                self.assertTrue(chat.offers_tools)
                self.assertIsNone(chat.difference(chat.cases(every=True) + chat.tool_cases(every=True)))
                self.assertTrue(chat.keeps_answers(chat.calls))
                self.assertEqual(len(chat.read_again()), 21)
                for mode in SWITCHES:
                    flags = mode | {"tools": [TOOL]}
                    messages = [USER]
                    for answer, follow in ((CALLED, RESULT), (call(FIRST), RESULT), (SAID, AGAIN), (ASSISTANT, AGAIN)):
                        messages.append(answer)
                        done = render(chat.template, parts(messages), add_generation_prompt=False, **flags)
                        messages.append(follow)
                        later = render(chat.template, parts(messages), add_generation_prompt=True, **flags)
                        self.assertTrue(later.startswith(done))
                        self.assertIn(answer["content"] or "get_weather", done)
                        self.assertNotIn(SAID["reasoning_content"], done)

    def test_tool_prompt_note(self):
        from fast import metadata
        from fast.check_template import small_config
        from fast.container import Container
        from tests.test_original import VOCAB, run_model, write_original
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as work:
            folder = write_original(Path(work), "llama", eos_token_id=2)
            for template, action in ((BODY, "omits"), (EMPTY, "adds"), (BARE, None)):
                sections, notes, chat = metadata.describe(folder, small_config(VOCAB, 512), template)
                changes = [n for n in notes if "empty thought" in n and "tool result" in n]
                if not action:
                    self.assertFalse(changes)
                    continue
                self.assertEqual(len(changes), 1)
                self.assertIn(action, changes[0])
                self.assertEqual(sections[0][1]["prompt_repair"], changes[0])
                for _, talk, context, original in chat.tool_cases():
                    self.assertEqual(original, chat.prompt(talk, **context))
                if template == BODY:
                    (folder / "chat_template.jinja").write_text(template)
                    path = folder / "tool.litertlm"
                    code, log = run_model(folder, path, "--threads", 1, "--bits", 8, "--context", 512)
                    self.assertEqual(code, 0, log)
                    self.assertEqual(log.count("look at   " + changes[0]), 1)
                    self.assertEqual(Container(path).sections[0].items["prompt_repair"], changes[0])

    def test_a_changing_header_still_fails(self):
        chat = Chat("{{ messages[-1].role }}" + BODY, {})
        self.assertTrue(chat.second_question_fails())
        self.assertFalse(chat.earlier)

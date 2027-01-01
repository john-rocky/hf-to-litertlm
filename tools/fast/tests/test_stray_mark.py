"""A model can close a thought that it never opened. The next question has to go through all the same."""
import unittest

from fast.chat_template import AGAIN, ANSWER, ASSISTANT, Chat, RESULT, USER
from fast.template_render import render
from fast.tool_calls import FIRST, call

LOOP = """\
{%- set ns = namespace(last=0) -%}
{%- for m in messages if m.role == 'user' -%}{%- set ns.last = loop.index0 * 2 -%}{%- endfor -%}
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\\n' -}}
{%- set content = m.content -%}
{%- if m.role == 'assistant' and '</think>' in content and RULE -%}{%- set content = content.split('</think>')[-1] | trim -%}{%- endif -%}
{%- if m.role == 'assistant' and '</think>' not in content -%}{{- '<think></think>' -}}{%- endif -%}
{{- content + '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' + ('<think></think>' if enable_thinking is defined and enable_thinking is false else '<think>') -}}{%- endif -%}
"""

# The last call of a tool ends differently from an earlier one.
TOOLS = """\
{%- set ns = namespace(last=0, turn=0) -%}
{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set ns.last = loop.index0 -%}{%- endif -%}{%- endfor -%}
{%- if tools -%}{{- '<|im_start|>system\\n# Tools\\n<tools>' -}}{%- for t in tools -%}{{- '\\n' + t | tojson -}}{%- endfor -%}{{- '\\n</tools><|im_end|>\\n' -}}{%- endif -%}
{%- for m in messages -%}
{%- if m.role == 'user' -%}{%- set ns.turn = ns.turn + 1 -%}{{- '<|im_start|>user' + TURN + '\\n' + m.content + '<|im_end|>\\n' -}}
{%- elif m.role == 'tool' -%}{{- '<|im_start|>user\\n<tool_response>\\n' + m.content + '\\n</tool_response><|im_end|>\\n' -}}
{%- elif m.role == 'system' -%}{{- '<|im_start|>system\\n' + m.content + '<|im_end|>\\n' -}}
{%- else -%}
{%- set content = m.content or '' -%}
{%- if '</think>' in content and loop.index0 < ns.last -%}{%- set content = content.split('</think>')[-1] | trim -%}{%- endif -%}
{{- '<|im_start|>assistant\\n' + ('' if '</think>' in content else '<think></think>') + content -}}
{%- for c in m.tool_calls or [] -%}{{- '<tool_call>\\n{"name": "' + c.function.name + '", "arguments": ' + c.function.arguments | tojson + '}\\n</tool_call>' -}}{%- endfor -%}
{%- if m.tool_calls and not loop.last -%}{{- '\\n' -}}{%- endif -%}
{{- '<|im_end|>\\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' + ('<think></think>' if enable_thinking is defined and enable_thinking is false else '<think>') -}}{%- endif -%}
"""


def talk(chat, content):
    """What the runtime compares: the talk up to the answer, and the same talk with the next question behind it."""
    done = [USER, ASSISTANT | {"content": content}]
    return (render(chat.template, done, add_generation_prompt=False, enable_thinking=False),
            render(chat.template, [*done, AGAIN], add_generation_prompt=True, enable_thinking=False))


class StrayMark(unittest.TestCase):
    def test_calls_of_tools_stay_readable(self):
        """Another header for a question when tools are offered: the repair for a stray mark gives way, and the calls stay."""
        chat = Chat(TOOLS.replace("TURN", "(' tools' if tools else '')"), {})
        self.assertIsNotNone(chat.calls)
        self.assertFalse(chat.stops_behind([USER, call(FIRST), RESULT], ASSISTANT, AGAIN))

    def test_last_answer_is_cut_like_an_earlier_one(self):
        chat = Chat(LOOP.replace("RULE", "loop.index0 < ns.last"), {})
        self.assertFalse(chat.stray_mark_fails())
        for content in (ANSWER, "OK.</think>OK.", "</think>OK.", "OK.</think> OK.", "a</think>b</think>c"):
            before, after = talk(chat, content)
            self.assertTrue(after.startswith(before), (content, before, after))
        self.assertIsNone(chat.difference())

    def test_a_template_with_one_rule_for_every_answer_stays_as_it_was(self):
        chat = Chat(LOOP.replace("RULE", "true"), {})
        self.assertFalse(chat.stray_mark_fails())
        self.assertNotIn("(the next message)", chat.template)

    def test_a_template_that_also_repairs_calls_keeps_them(self):
        """A header with the turn's number cannot be stored: then the calls are repaired and the stray mark is not."""
        for turn, still in (("''", False), ("' ' ~ ns.turn", True)):
            with self.subTest(turn=turn):
                chat = Chat(TOOLS.replace("TURN", turn), {})
                self.assertTrue(chat.calls and chat.offers_tools)
                self.assertFalse(chat.stops_behind([USER], call(FIRST), RESULT))
                self.assertEqual(chat.stray_mark_fails(), still)

    def test_a_model_without_thoughts_is_not_asked(self):
        chat = Chat("{%- for m in messages -%}{{- '<|' + m.role + '|>' + m.content + '<|end|>' -}}{%- endfor -%}{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}", {})
        self.assertFalse(chat.stray_mark_fails())


if __name__ == "__main__":
    unittest.main()

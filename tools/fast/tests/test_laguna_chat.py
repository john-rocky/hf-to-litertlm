"""Check Laguna chat templates with special tokens and a byte vocabulary."""
import importlib.util
import json
from pathlib import Path
import unittest

from fast import metadata, tool_calls
from fast.hf_config import to_config
from tests.test_original import Folder


EOS = '〈|EOS|〉'
START = EOS + '<system>Test</system>\n<user>A</user>\n<assistant>'
HISTORY = [dict(role='system', content='Test'), dict(role='user', content='A')]


TEMPLATE = r"""〈|EOS|〉
{%- set think = enable_thinking | default(DEFAULT) -%}
{% for t in tools or [] %}<tool>{{ t.function.name }}</tool>{% endfor %}
{% for m in messages %}
{% set tag = 'tool_response' if m.role == 'tool' else m.role %}
<{{ tag }}>
{%- if tag == 'assistant' %}
{% if think or preserve_thinking %}<think>{{ m.reasoning_content | default('') }}{% endif %}</think>
{%- endif %}
{{ m.content }}
{%- for call in m.tool_calls or [] %}
<tool_call>{{ call.function.name }}
{%- for key, value in call.function.arguments.items() %}
<arg_key>{{ key }}</arg_key><arg_value>{{ value }}</arg_value>
{%- endfor %}
</tool_call>
{%- endfor %}
</{{ tag }}>
{% endfor %}
{% if add_generation_prompt %}<assistant>{{ '<think>' if think else '</think>' }}{% endif %}"""


def local(folder, size):
    settings = json.loads(Path(__file__).with_name('laguna_configs.json').read_text())[size + '-2.1']
    (folder / 'config.json').write_text(json.dumps(settings))
    (folder / 'chat_template.jinja').write_text(TEMPLATE.replace('DEFAULT', 'true' if size == 'S' else 'false'))
    marks = {2: EOS, 9: '〈|PAD|〉', 18: '<think>', 19: '</think>', 23: '<assistant>',
             24: '</assistant>', 25: '<tool_call>', 26: '</tool_call>'}
    words = {i: dict(content=word, special=True, normalized=False, single_word=False, lstrip=False, rstrip=False)
             for i, word in marks.items()}
    (folder / 'tokenizer_config.json').write_text(json.dumps(dict(added_tokens_decoder=words, eos_token=EOS)))


def setup(folder, size):
    local(folder, size)
    words = json.loads((folder / 'tokenizer_config.json').read_text())['added_tokens_decoder']
    added = [dict(id=int(i), **item) for i, item in words.items()]
    vocab = {item['content']: item['id'] for item in added}
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    symbols = [chr(i) for i in visible] + [chr(256 + i) for i in range(256 - len(visible))]
    vocab.update({word: i for i, word in enumerate(symbols, 70)})
    byte = dict(type='ByteLevel', add_prefix_space=False, trim_offsets=True, use_regex=True)
    data = dict(version='1.0', added_tokens=added, model=dict(type='BPE', vocab=vocab, merges=[]),
                pre_tokenizer=byte, decoder=byte)
    (folder / 'tokenizer.json').write_text(json.dumps(data))
    c = to_config(json.loads((folder / 'config.json').read_text()))
    sections, notes, chat = metadata.describe(folder, c)
    return c, metadata.LlmMetadata.FromString(sections[0][2]), chat


class Conversation(Folder):
    def test_history(self):
        for size in ('XS', 'S'):
            c, meta, chat = setup(self.folder, size)
            self.assertFalse(meta.HasField('start_token'))
            self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens], [[2], [24]])
            self.assertEqual(chat.thinks_unasked, size == 'S')
            self.assertIsNone(chat.difference())
            self.assertEqual(len(chat.cases()), 12)
            history = HISTORY + [dict(role='assistant', reasoning_content='R', content='B'), dict(role='user', content='C')]
            for on in (True, False):
                thought = '<think>R</think>' if on else '</think>'
                next_turn = '<think>' if on else '</think>'
                self.assertEqual(chat.prompt(history, enable_thinking=on),
                                 START + thought + 'B</assistant>\n<user>C</user>\n<assistant>' + next_turn)
            if size == 'S':
                self.assertIn('<think>R</think>B', chat.prompt(history, enable_thinking=False, preserve_thinking=True))

    def test_two_calls(self):
        for size in ('XS', 'S'):
            _, meta, chat = setup(self.folder, size)
            self.assertTrue(meta.supports_function_calling)
            self.assertEqual((chat.calls.start, chat.calls.end), ('<tool_call>', '</tool_call>'))
            self.assertEqual(len(chat.tool_cases()), 9)
            self.assertIsNone(chat.difference(chat.tool_cases()))
            calls = tool_calls.call({'city': 'Lyon'}, {'days': 2})
            prompt = chat.prompt(HISTORY + [calls, tool_calls.RESULT], enable_thinking=False)
            first = '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Lyon</arg_value></tool_call>'
            second = '<tool_call>get_weather<arg_key>days</arg_key><arg_value>2</arg_value></tool_call>'
            self.assertEqual(prompt, START + '</think>' + first + second +
                             '</assistant>\n<tool_response>{"sky": "clear"}</tool_response>\n<assistant></think>')
            self.assertEqual(tool_calls.read(chat.calls, prompt), [('get_weather', {'city': 'Lyon'}), ('get_weather', {'days': 2})])

    @unittest.skipUnless(importlib.util.find_spec('litert_lm'), 'needs the released runtime')
    def test_runtime(self):
        from fast.check_template import check_template, tokens_of
        for size in ('XS', 'S'):
            c, _, chat = setup(self.folder, size)
            tokens = tokens_of(self.folder, c, None, [EOS, '〈|PAD|〉', '<assistant>', '</assistant>', '<tool_call>', '</tool_call>'])
            self.assertEqual(tokens, [[2], [9], [23], [24], [25], [26]])
            sentence, same, other = check_template(self.folder, c, None, chat)
            self.assertTrue(same, sentence)
            self.assertIsNone(other)

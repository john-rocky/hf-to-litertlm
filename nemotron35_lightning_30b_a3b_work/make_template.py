#!/usr/bin/env python3
"""make_template.py VENDOR.jinja OUT.jinja: the chat template of the .litertlm file from the author's chat_template.jinja
(revision a9904d24). Four edits, each asserted to hit exactly the expected number of places:
  1. a format_content macro: LiteRT-LM hands `content` as a list of parts ([{"type": "text", "text": ...}]); the
     author's template reads a string. Every read of a message's content goes through the macro (a string passes
     through unchanged).
  2. `messages[0]` is read only when the list is not empty (LiteRT-LM renders an empty list once at start).
  3. one form for every assistant turn of the history: the author's rule for turns before the last user message (an
     empty <think></think> and the answer) holds wherever the turn sits. LiteRT-LM requires render(history + message)
     to start with render(history); the author's `loop.index0 < ns.last_user_idx` renders the newest turn with its
     thought and the same turn without it one message later, which fails the second message with thinking on.
  4. a tool's result: LiteRT-LM hands it as a part {"type": "tool_response", "name": ..., "response": ...}, all
     results of one round in one message. Each part becomes the author's own <tool_response> block; a string goes in as
     it is, anything else as JSON. Text contents render as before.
"""
import hashlib
import os
import sys

VENDOR_SHA = "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9"
MACRO = """{%- macro format_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is sequence -%}
        {%- for item in content -%}
            {%- if item['type'] == 'text' -%}
                {{- item['text'] -}}
            {%- elif item['type'] == 'tool_response' -%}
                {%- if item['response'] is string -%}
                    {{- item['response'] -}}
                {%- else -%}
                    {{- item['response'] | tojson | safe -}}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
"""
TOOL_OLD = """        {{- '<tool_response>\\n' }}
        {{- message.content }}
        {{- '\\n</tool_response>\\n' }}
"""
TOOL_NEW = """        {%- if message.content is not string and message.content and message.content[0]['type'] == 'tool_response' %}
            {%- for item in message.content %}
                {{- '<tool_response>\\n' ~ format_content([item]) ~ '\\n</tool_response>\\n' }}
            {%- endfor %}
        {%- else %}
            {{- '<tool_response>\\n' }}
            {{- format_content(message.content) }}
            {{- '\\n</tool_response>\\n' }}
        {%- endif %}
"""
EDITS = [
    ('{%- if messages[0]["role"] == "system" %}', '{%- if messages and messages[0]["role"] == "system" %}', 1),
    ('{%- set system_message = messages[0]["content"] %}',
     '{%- set system_message = format_content(messages[0]["content"]) %}', 1),
    ("(message.content | default('', true))", "(format_content(message.content) | default('', true))", 1),
    ("{%- set content = message.content | default('', true) %}",
     "{%- set content = format_content(message.content) | default('', true) %}", 1),
    ("{%- set content = message.content | string %}",
     "{%- set content = format_content(message.content) | string %}", 1),
    (TOOL_OLD, TOOL_NEW, 1),
    ("'\\n' + message.content + '<|im_end|>\\n'", "'\\n' + format_content(message.content) + '<|im_end|>\\n'", 1),
    ("not (truncate_history_thinking and loop.index0 < ns.last_user_idx)", "not truncate_history_thinking", 2),
]


def main():
    raw = open(sys.argv[1], "rb").read()
    assert hashlib.sha256(raw).hexdigest() == VENDOR_SHA, "not the pinned template"
    t = raw.decode()
    for old, new, n in EDITS:
        assert t.count(old) == n, (t.count(old), n, old)
        t = t.replace(old, new)
    out = MACRO + t
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    open(sys.argv[2], "w").write(out)
    print("template", hashlib.sha256(out.encode()).hexdigest(), len(out), "chars")


if __name__ == "__main__":
    main()

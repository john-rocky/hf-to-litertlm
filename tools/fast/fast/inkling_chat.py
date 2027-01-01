"""Inkling opens a new assistant message for every part of a reply."""
from .reply_channels import EFFORTS

THOUGHT = "<|message_model|><|content_thinking|>"
TEXT = "<|message_model|><|content_text|>"
CLOSE = "<|end_message|>"
END = "<|content_model_end_sampling|>"


class Parts:
    default = (THOUGHT, CLOSE), (TEXT, CLOSE)
    switch, contexts, notes = False, EFFORTS, ()

    @staticmethod
    def completed(answer):
        return THOUGHT + answer["reasoning_content"] + CLOSE + TEXT + answer["content"] + CLOSE + END


def has_headers(template):
    return "<|content_thinking|>" in template and END in template


def matches(chat, user):
    if not has_headers(chat.author):
        return False
    answer = dict(role="assistant", reasoning_content="raven", content="cedar")
    for effort in EFFORTS:
        prompt = chat.prompt([user], **effort)
        for message, reply in ((answer, Parts.completed(answer)), (dict(role="assistant", content="cedar"), TEXT + "cedar" + CLOSE + END)):
            if chat.prompt([user, message], add_generation_prompt=False, **effort) != prompt + reply:
                return False
    return True


# The author accepts text parts directly. Only the runtime's tool responses need translation.
FRONT = """\
{%- set plain = namespace(messages=[]) -%}
{%- for message in messages -%}
    {%- set words = message.content -%}
    {%- if words and words is not string and message.role == 'tool' -%}
        {%- for part in words -%}
            {%- if part.type == 'tool_response' -%}
                {%- set result = part.response if part.response is string else part.response | tojson -%}
                {%- set plain.messages = plain.messages + [dict(role='tool', name=part.name, content=result)] -%}
            {%- else -%}
                {%- set plain.messages = plain.messages + [dict(message, content=[part])] -%}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {%- if message.role == 'assistant' and (message.reasoning_content or message.tool_calls) and words and words is not string and words | length == 1 and words[0].text == '' -%}
            {%- set message = dict(message, content='') -%}
        {%- endif -%}
        {%- set plain.messages = plain.messages + [message] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = plain.messages -%}
"""

# LiteRT-LM 0.21 accepts no arguments to tojson. Let it quote the scalar values.
COMPACT = """\
{%- macro compact(x, sort) -%}
    {%- if x is mapping -%}
        {{- '{' -}}
        {%- for k, v in (x | dictsort(case_sensitive=true) if sort else x.items()) -%}
            {{- (k | tojson) ~ ':' ~ compact(v, sort) -}}{% if not loop.last %},{% endif %}
        {%- endfor -%}
        {{- '}' -}}
    {%- elif x is iterable and x is not string and x is not none -%}
        [ {%- for v in x -%}{{ compact(v, sort) }}{% if not loop.last %},{% endif %}{%- endfor -%} ]
    {%- else -%}{{ x | tojson }}{%- endif -%}
{%- endmacro -%}
"""


def runtime(body):
    body = body.replace('rtok ~ "<|content_image|><|unused_200054|><|end_message|>"', "raise_exception('This file takes text only.')")
    for name in ("tool_state.specs", "fn.name"):
        body = body.replace(name + ' | tojson(sort_keys=true, separators=(",", ":"))', f"compact({name}, true)")
    return COMPACT + body.replace('value | tojson(separators=(",", ":"))', "compact(value, false)")

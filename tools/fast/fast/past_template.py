"""Upgrade a known fixed template or a reproducible wrapper from an older file."""
import re

from .chat_template import Chat
from .errors import Refused, TemplateError
from .past import add_channel
from .template_wrappers import BEHIND_MARK

HEADER = "<|im_start|>assistant\n"
BLOCK = "<think>\n\n</think>\n\n"
START = HEADER + BLOCK
# Match the entire text. Even a branch that only runs when the reply contains
# channels can change the refill without changing any ordinary prompt.
FIXED = """{% macro format_content(parts) %}{% for p in parts %}{{ p.text }}{% endfor %}{% endmacro %}
{% for message in messages %}{% if message.role == 'assistant' %}""" + START + """{{ format_content(message.content) }}{% else %}<|im_start|>{{ message.role }}
{{ format_content(message.content) }}{% endif %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}""" + START + """{% endif %}"""
UNKNOWN = "Unrecognized chat template. Use --form text.original --original MODEL --past author with the original model."


def generated(template, kind):
    """Recover a possible source, then require this tool to reproduce the entire old template."""
    if template.count("{%- set fast_piece %}") != 1:
        return None
    body = template.partition("{%- set fast.turn = 0 -%}")[2]
    if "{%- set talk -%}" in body:
        body = body.partition("{%- set talk -%}")[2].partition("{% endset -%}\n{{- (talk.split(cut_at))")[0]
    else:
        body = body.partition("{% endset -%}\n{{- talk_so_far[:")[0]
    body = re.sub(r"\{%- if \w+\.role == 'user' -%\}\{%- set fast.turn = fast.turn \+ 1 -%\}\{%- endif -%\}\n\{%- set fast_piece %\}", "", body)
    left, found, right = body.partition("{% endset -%}\n{%- if fast.seen and ")
    if not found or "{%- else -%}{{- fast_piece -}}{%- endif -%}" not in right:
        return None
    body = left + right.partition("{%- else -%}{{- fast_piece -}}{%- endif -%}")[2]
    if Chat(body, {}, kind).template != template:
        return None
    return Chat(body, {}, kind, past="author")


def update(meta):
    fields = {field.name for field, _ in meta.ListFields()}
    kind = meta.llm_model_type.WhichOneof("model_type")
    if kind != "generic_model" or fields.intersection(("prompt_templates", "text_content_config")):
        raise Refused("This update needs a generic model with one Jinja template and no separate reply headers.")
    if len(meta.channels) > 1 or any(c.channel_name != "thought" or not c.is_reasoning_channel for c in meta.channels):
        raise Refused("OLD already has other channels. Keep its existing chat settings.")
    text = meta.jinja_prompt_template
    if text == FIXED:
        # Send the separator with the next question, even when filtering is off.
        fresh = BEHIND_MARK % (text.replace(START, HEADER, 1), 1, '"<|im_end|>\\n"')
        start, marks, calls = START, ("<think>", "</think>"), None
    else:
        try:
            chat = generated(text, kind)
        except (TemplateError, ValueError, LookupError, ArithmeticError):
            raise Refused(UNKNOWN) from None
        if not chat or not chat.prompt_end:
            raise Refused(UNKNOWN)
        if not meta.channels or not meta.supports_thinking:
            raise Refused("OLD lacks the thought channel expected by its template.")
        fresh, start, marks, calls = chat.template, chat.prompt_end, chat.thought, chat.calls
    if meta.channels and (meta.channels[0].start, meta.channels[0].end) != marks:
        raise Refused("OLD's thought marks do not match its template exactly.")
    if meta.supports_function_calling or "tool_call_config" in fields:
        if not calls or not meta.supports_function_calling or "tool_call_config" not in fields:
            raise Refused("OLD's tool settings do not match its template.")
        from .metadata import LlmMetadata, set_calls

        expected = LlmMetadata()
        expected.llm_model_type.generic_model.SetInParent()
        set_calls(expected, calls)
        if meta.tool_call_config != expected.tool_call_config:
            raise Refused("OLD's tool parser does not match its template.")
    add_channel(meta, start)
    meta.jinja_prompt_template = fresh
    return start

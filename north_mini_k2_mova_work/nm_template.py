"""nm_template.py AUTHOR.jinja OUT.jinja: the template of the North Mini Code files, made from the author's chat_template.jinja (revision d11e61a8).

Every replacement must be found exactly once, so a file of the author in which one of these passages is different stops here. What changes, in a user's words:
1. LiteRT-LM's own thinking switch (enable_thinking) works beside the author's reasoning and reasoning_effort;
2. the start token is written out (LiteRT-LM adds none);
3. a past answer's thought is found where LiteRT-LM keeps it (channels.thought);
4. an empty message, which reaches the template as an empty list, is an empty text;
5. the results that LiteRT-LM's Python package sends after tool calls are written as the author writes tool messages. They carry the tool's
   name but no call id: each result gets the number of the next call with that name.
"""
import sys

src, out = sys.argv[1:3]
t = open(src, encoding="utf-8").read()


def swap(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old)
    t = t.replace(old, new)


# 1
swap("""(false if reasoning_effort is defined and reasoning_effort | lower == "none" else true)""",
     """(false if (reasoning_effort is defined and reasoning_effort | lower == "none") or (enable_thinking is defined and not enable_thinking) else true)""")
# 2
swap("{{ bos_token }}", '{{ "<BOS_TOKEN>" }}')
# 3
swap("""    {%- if msg.reasoning -%}
""", """    {%- if msg.channels and msg.channels.thought -%}
{{ msg.channels.thought }}
    {%- elif msg.reasoning -%}
""")
THOUGHT = "message.reasoning or message.reasoning_content or message.thinking or (message.content and message.content[0].type == \"thinking\")"
swap("{%- elif " + THOUGHT + " -%}", "{%- elif (message.channels and message.channels.thought) or " + THOUGHT + " -%}")
swap("{% if (" + THOUGHT + ") and not skip_thinking -%}", "{% if ((message.channels and message.channels.thought) or " + THOUGHT + ") and not skip_thinking -%}")
# 4
swap("""<|START_TEXT|>{{ msg }}<|END_TEXT|>
""", """<|START_TEXT|>{{ msg }}<|END_TEXT|>
    {%- elif not msg.content -%}
<|START_TEXT|><|END_TEXT|>
""")
# 5
swap("{%- macro format_tool_message(messages, tool_msg) -%}", "{%- macro format_tool_message(messages, tool_msg, number=none) -%}")
swap("{{ tool_call_id_to_int(messages, tool_msg.tool_call_id) }}",
     "{% if number is not none %}{{ number }}{% else %}{{ tool_call_id_to_int(messages, tool_msg.tool_call_id) }}{% endif %}")
swap("""        {%- if tool_msg.content is mapping or tool_msg.content is string %}
""", """        {%- set empty_text = number is none and tool_msg.content is sequence and tool_msg.content is not string and tool_msg.content is not mapping and tool_msg.content|length == 0 %}
        {%- if tool_msg.content is mapping or tool_msg.content is string or empty_text %}
""")
swap("""            {% if tool_msg.content is string -%}
""", """            {% if empty_text -%}
                {%- set text_wrapper = {"content": ""} -%}
            {%- elif tool_msg.content is string -%}
""")
swap("            {%- endif %}<|START_ACTION|>[", "            {%- endif %}{%- set calls.base = tool_idx.value %}{%- set calls.names = [] %}{%- set calls.next = 0 %}<|START_ACTION|>[")
swap("""{%- set tool_ids_seen = namespace(value=[]) %}
""", """{%- set tool_ids_seen = namespace(value=[]) %}
{%- set calls = namespace(base=0, names=[], next=0) %}
""")
swap("""                {%- set tool_idx.value = tool_idx.value + 1 %}
""", """                {%- set tool_idx.value = tool_idx.value + 1 %}
                {%- set calls.names = calls.names + [tc['function']['name']] %}
""")
swap("""    {%- elif msg_role_downcased == 'tool' and message.tool_call_id not in tool_ids_seen.value -%}
""", """    {%- elif msg_role_downcased == 'tool' and message.content and message.content is not string and message.content is not mapping and message.content[0].type == 'tool_response' -%}
<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TOOL_RESULT|>[
        {%- for item in message.content %}
            {%- set hit = namespace(i=-1) %}
            {%- for name in calls.names %}
                {%- if hit.i < 0 and loop.index0 >= calls.next and name == item.name %}{%- set hit.i = loop.index0 %}{%- endif %}
            {%- endfor %}
            {%- if hit.i < 0 %}{%- set hit.i = calls.next %}{%- endif %}
            {%- set calls.next = hit.i + 1 %}
            {%- set result = item.response if item.type == 'tool_response' else [item] %}
            {%- if result is not string and result is not mapping and result is not sequence %}{%- set result = result|tojson %}{%- endif %}
            {{- "\\n    " if loop.first else ",\\n    " }}{{ format_tool_message(messages, {"content": result}, calls.base + hit.i) }}
        {%- endfor %}

]<|END_TOOL_RESULT|><|END_OF_TURN_TOKEN|>
    {%- elif msg_role_downcased == 'tool' and message.tool_call_id not in tool_ids_seen.value -%}
""")
open(out, "w", encoding="utf-8").write(t)
print("NM_TEMPLATE", len(t.encode()), "bytes")

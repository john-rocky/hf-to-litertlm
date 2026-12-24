"""Adapt a K2 checkpoint's chat template for LiteRT-LM.

Write the start token and keep the newlines around thoughts. Use the runtime's
thought channels and unpack tool results. Expand schema references with a loop.
Each fixed substitution checks that its source text occurs as expected."""
import re
import sys

src, out = sys.argv[1:3]
t = open(src, encoding="utf-8").read()
SMALL = "content.lstrip('\\n')" in t  # Check which form of the template the checkpoint uses.


def swap(old, new, n=1):
    global t
    assert t.count(old) == n, (t.count(old), old)
    t = t.replace(old, new)


swap("{{- bos_token }}", "{{- '" + ("<|begin_of_text|>" if SMALL else "<|ifm|begin_of_text|>") + "' -}}")
swap("""        {{- '<|ifm|im_start|>' + message.role }}
        {% generation %}
        {%- if think_tag -%}""", """        {{- '<|ifm|im_start|>' + message.role + '\\n' -}}
        {%- if think_tag -%}""")
swap("        {%- endgeneration -%}\n", "")
swap("""        {%- if message.think is defined and message.think is string -%}
""", """        {%- if message.channels and message.channels.thought is string -%}
            {%- set thinking_content = message.channels.thought -%}
        {%- elif message.channels and message.channels.thought_fast is string -%}
            {%- set thinking_content = message.channels.thought_fast -%}
            {%- set think_tag = 'ifm|think_fast' -%}
        {%- elif message.channels and message.channels.thought_faster is string -%}
            {%- set thinking_content = message.channels.thought_faster -%}
            {%- set think_tag = 'ifm|think_faster' -%}
        {%- elif message.think is defined and message.think is string -%}
""")
if SMALL:
    for name in ("thought", "thought_fast", "thought_faster"):
        swap("set thinking_content = message.channels." + name + " -%}", "set thinking_content = message.channels." + name + ".rstrip('\\n') -%}")
swap("""        {%- elif message.think is not defined and message.reasoning is not defined and message.reasoning_content is not defined and message.think_fast is not defined and message.think_faster is not defined -%}
            {{- raise_exception("Assistant message is missing a thinking field. Provide one of: think, reasoning, reasoning_content, think_fast, think_faster.") -}}
""", """        {%- elif message.think is not defined and message.reasoning is not defined and message.reasoning_content is not defined and message.think_fast is not defined and message.think_faster is not defined -%}
            {%- set think_tag = {'medium': 'ifm|think_fast', 'low': 'ifm|think_faster'}[reasoning_effort | default('high')] | default('ifm|think') -%}
""")
swap("""        {{- render_tool_response_messages(message.content) }}
""", """        {%- if message.content and message.content is not string and message.content is not mapping and message.content[0].type == 'tool_response' -%}
            {%- for item in message.content -%}
                {%- set result = item.response if item.type == 'tool_response' else [item] -%}
                {%- if result is sequence and result is not string and result is not mapping and result | length == 0 -%}{%- set result = '[]' -%}{%- endif -%}
                {{- render_tool_response_messages(result) }}
            {%- endfor -%}
        {%- elif message.content is sequence and message.content is not string and message.content is not mapping and message.content | length == 0 -%}
            {{- render_tool_response_messages('') }}
        {%- else -%}
            {{- render_tool_response_messages(message.content) }}
        {%- endif -%}
""")

# Expand schema references with a loop the runtime can render.
PAIRS = re.compile(r"\{%- set (spec|fnp\.p) = dict\(\((REFS\.defs\[_k2?\]|_d\[_k\]) \| items \| list\) \+ \((spec|fnp\.p) \| items \| rejectattr\('0', 'equalto', '\$ref'\) \| list\)\)"
                   r"(?: if (\(.*?\)) else spec)? -%\}")


def merged(m):
    name, base, old, cond = m.groups()
    assert name == old
    s = ("{%- set MG.d = dict(" + base + ") -%}{%- for mk, mv in " + old + " | items -%}{%- if mk != '$ref' -%}{%- set MG.d = dict(MG.d, **{mk: mv}) -%}{%- endif -%}{%- endfor -%}"
         "{%- set " + name + " = MG.d -%}")
    return "{%- if " + cond + " -%}" + s + "{%- endif -%}" if cond else s


t, n = PAIRS.subn(merged, t)
assert n and "dict((" not in t, n
swap("{%- set REFS = namespace(defs={}, seen='|') -%}", "{%- set REFS = namespace(defs={}, seen='|') -%}{%- set MG = namespace(d={}) -%}")
print("K2_TEMPLATE references put in place at", n, "spots")
t = re.sub(r"\{#-.*?-#\}\n?", "", t, flags=re.S)
assert "{#" not in t
t = re.sub(r"\n[ \t]+(?=\{%-|\{\{-)", "\n", t)  # an indent before a tag that eats the white space before it
t = re.sub(r"(?<=-%\})\n+(?=\{%-|\{\{-)", "\n", t)
open(out, "w", encoding="utf-8").write(t)
print("K2_TEMPLATE", len(t.encode()), "bytes")

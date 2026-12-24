"""k2_template.py AUTHOR.jinja OUT.jinja: the template of the K2 file, made from the author's chat_template.jinja (revision 920c221b) by the replacements below.

Every replacement must be found exactly once, so a file of the author in which one of these passages is different stops here. What changes, in a user's words:
1. the start token is written out (LiteRT-LM adds none);
2. the marks that only the author's training needs ({% generation %}) are gone; the line break they left behind is written out;
3. a past answer's thought is found where LiteRT-LM keeps it (channels.thought, thought_fast, thought_faster); a past answer without one is an empty thought, where the author stops with an error;
4. the results that LiteRT-LM's Python package sends after a tool call become one tool message each, as the author writes them (an empty list, where the author stops with an error, is written as []); an empty text, which reaches the template as an empty list, is an empty result again;
5. a referenced schema ($ref) is put in place by a loop, because LiteRT-LM's template engine lacks the function the author uses;
6. a past answer that comes as text with a closing mark in it (at effort low the file has no channel) is cut at the last of the three closing marks; what stands before it is that answer's thought
   and gets its place between the marks of that kind, as the author writes it when the thought is handed over by itself. No mark: as in 3.
Comments of the author that print nothing are left out to save room.
"""
import re
import sys

src, out = sys.argv[1:3]
t = open(src, encoding="utf-8").read()
SMALL = "content.lstrip('\\n')" in t  # K2 Horizon 0.9B has a template of its own: another start token, and it writes the line break before the closing tag itself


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
swap("""            {%- set think_tag = {'medium': 'ifm|think_fast', 'low': 'ifm|think_faster'}[reasoning_effort | default('high')] | default('ifm|think') -%}
""", """            {%- set think_tag = {'medium': 'ifm|think_fast', 'low': 'ifm|think_faster'}[reasoning_effort | default('high')] | default('ifm|think') -%}
            {%- set CUT = namespace(tag='', tail=content, head='') -%}
            {%- for tag in ['ifm|think', 'ifm|think_fast', 'ifm|think_faster'] -%}
                {%- set parts = content.split('</' + tag + '>') -%}
                {%- if parts | length > 1 and (not CUT.tag or parts[-1] | length < CUT.tail | length) -%}
                    {%- set CUT.tag = tag -%}
                    {%- set CUT.tail = parts[-1] -%}
                    {%- set before = parts[:-1] -%}
                    {%- set CUT.head = before | join('</' + tag + '>') -%}
                {%- endif -%}
            {%- endfor -%}
            {%- if CUT.tag -%}
                {%- set think_tag = CUT.tag -%}
                {%- set thinking_content = CUT.head -%}
                {%- set content = CUT.tail -%}
            {%- endif -%}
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

# 5. LiteRT-LM's template engine cannot make a dictionary from a list of pairs, which the author uses to put a referenced schema ($ref) in place: a loop makes the same one.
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

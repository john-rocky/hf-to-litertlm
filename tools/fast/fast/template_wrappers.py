"""What the chat template of a file has around the author's template, so that the runtime writes the author's prompts with it."""
FRONT = """\
{#- The runtime hands the content of a message over as a list of parts; the template below expects text. -#}
{%- set plain = namespace(messages=[]) -%}
{%- for message in messages -%}
    {%- set words = namespace(text='', emitted=false) -%}
    {%- if message.content is string -%}
        {%- set words.text = message.content -%}
    {%- elif message.content -%}
        {%- for part in message.content -%}
            {%- if part is string -%}
                {%- set words.text = words.text + part -%}
            {%- elif part.type == 'text' -%}
                {%- set words.text = words.text + part.text -%}
            {%- elif part.type == 'tool_response' -%}
                {%- set words.emitted = true -%}
                {%- set answer = part.response if part.response is string else part.response | tojson -%}
                {%- set plain.messages = plain.messages + [dict(role='tool', name=part.name, content=answer)] -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if message.role != 'tool' or words.text or not words.emitted -%}
        {%- set plain.messages = plain.messages + [dict(message, content=words.text)] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = plain.messages -%}
"""


def tool_results(unwrap, value):
    """Split tool responses for authors who already handle parts."""
    return """\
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
        {%- if UNWRAP -%}
            {%- set message = dict(message, content=VALUE) -%}
        {%- endif -%}
        {%- set plain.messages = plain.messages + [message] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = plain.messages -%}
""".replace("UNWRAP", unwrap).replace("VALUE", value)


TOOL_RESULTS = tool_results("words and words is not string and words is not mapping and words | length == 1 "
                            "and words[0].type == 'text' and (words[0].text is none or words[0].text is mapping)", "words[0].text")
# The same loop for a template that takes the parts as they are.
PARTS = """\
{%- set plain = namespace(messages=[]) -%}
{%- for message in messages -%}
    {%- set words = message.content -%}
    {%- set plain.messages = plain.messages + [message] -%}
{%- endfor -%}
{%- set messages = plain.messages -%}
"""
# Llama 2 writes the start token in front of every question. There only the first one is taken away.
CUT_START = """\
{%%- set written -%%}%s{%% endset -%%}
{{- written[%d:] -}}"""
NO_START = "{%- set bos_token = '' -%}\n"  # the runtime puts the start token in front by itself
NOTHING = "{%%- set %s = %s | default(none) -%%}\n"  # see Chat.for_the_runtime
NO_THOUGHTS = """\
{%- if message.role == 'assistant' and message.reasoning_content is undefined -%}
    {%- set message = dict(message, reasoning_content='') -%}
{%- endif -%}
"""
# Some templates retain thoughts only until the next question.
FORGET = """\
{%- set thoughts = dict(reasoning_content='') if message.role == 'assistant' and message.reasoning_content else dict() -%}
{%- set message = dict(message, **thoughts) -%}
"""
ANSWER_AT_ONCE = "{%- set enable_thinking = enable_thinking | default(false) -%}\n"
# The runtime writes a talk twice, up to the last answer and with the next message behind it, and hands on what is new. Some templates
# write the last answer in another way than an earlier one. So the first text is written with a message behind it too, and cut off there.
NEXT = "(the next message)"
LAST_ANSWER = "(messages | last).role == 'assistant' and not add_generation_prompt"
OPEN_END = """\
{%%- set cut_at = '' -%%}
{%%- if """ + LAST_ANSWER + """ -%%}%s{%%- endif -%%}
{%%- set talk -%%}%s{%% endset -%%}
{{- (talk.split(cut_at))[:-1] | join(cut_at) if cut_at and cut_at in talk else talk -}}"""
# Later questions reach the model in the author's form too: what the author writes behind the mark of an answer stands in front of the next message.
ANSWERED = "not add_generation_prompt and messages and (messages | last).role == 'assistant'"
BEHIND_MARK = """\
{%%- set talk_is_answered = """ + ANSWERED + """ -%%}
{%%- set talk_so_far -%%}%s{%% endset -%%}
{{- talk_so_far[:-%d] if talk_is_answered and talk_so_far.endswith(%s) else talk_so_far -}}"""
BEHIND_ANSWER = "{%%- set cut_at = %s -%%}{%%- set messages = messages + [dict(role='user', content=%s)] -%%}"
CALL_NAME = "((messages | last).tool_calls[0].function | default((messages | last).tool_calls[0])).name"
BEHIND_CALL = "{%%- set cut_at = %s -%%}{%%- set messages = messages + [dict(role='tool', name=" + CALL_NAME + ", content=%s)] -%%}"


def keep_media(template):
    """Some authors accept both text and lists. Keep the whole list when it carries a picture."""
    words = FRONT[FRONT.index("{%- set words ="):]
    media = words.replace("emitted=false", "emitted=false, media=false")
    media = media.replace("{%- elif part.type == 'tool_response' -%}", """{%- elif part.type in ['image', 'image_url', 'video', 'audio'] -%}
                {%- set words.media = true -%}
            {%- elif part.type == 'tool_response' -%}""")
    media = media.replace("content=words.text", "content=(message.content if words.media else words.text)")
    return template.replace(words, media, 1)

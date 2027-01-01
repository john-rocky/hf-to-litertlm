"""Write picture placeholders only for image parts of a conversation."""
import re

from . import metadata, tool_calls
from .chat_template import FRONT, USER, TemplateError, parts, render
from .errors import Refused
from .media import Media

PAD = "<|image_pad|>"
LONGER = r"""(['"])([^'"\n]*)%s([^'"\n]*)\1"""  # the word inside a string of the template
RESERVED = PAD, "<image>", "<start_of_image>", "<|video_pad|>"
# Choose the image tag after the template has joined all the text parts.
OPEN = """{%- macro picture_text(messages, picture) -%}
"""
CLOSE = """{% endmacro -%}
{%- set picture = namespace(tag='<|picture|>') -%}
{%- set picture_prompt = picture_text(messages, picture) -%}
{%- if picture.tag in picture_prompt -%}
    {%- for part in picture_prompt.split('<|picture') -%}
        {%- if picture.tag in picture_prompt -%}
            {%- set picture.tag = '<|picture' ~ loop.index ~ '|>' -%}
        {%- endif -%}
    {%- endfor -%}
    {%- set picture_prompt = picture_text(messages, picture) -%}
{%- endif -%}
{{- picture_prompt | replace('<|image_pad|>', '< |image_pad|>') | replace('<image>', '< image>')
    | replace('<start_of_image>', '< start_of_image>') | replace('<|video_pad|>', '< |video_pad|>')
    | replace(picture.tag, '<|image_pad|>') -}}"""


def guarded(text):
    for word in RESERVED:
        text = text.replace(word, "< " + word[1:])
    return text


def has_images(chat, word):
    try:
        prompt = chat.expected([dict(role="user", content=[dict(type="image"), dict(type="text", text="Hello")])])
    except TemplateError:
        return False
    return word in prompt


def split_alike(chat):
    """Whether the author's template writes a text as one string and a text in parts in the same way."""
    text = "Hello"
    try:
        return chat.expected([dict(role="user", content=text)]) == chat.expected([dict(role="user", content=[dict(type="text", text=text)])])
    except TemplateError:
        return True


def adapt(media, chat, word):
    """Preserve the author's ordering of text and pictures, including image-first prompts."""
    native = has_images(chat, word)
    alike = not native or split_alike(chat)
    template = chat.template
    if native:
        # Keep the list of user parts for the template's own image branch.
        before = "{%- if message.content is string -%}"
        after = """{%- if message.role == 'user' -%}
        {%- set words.text = message.content -%}
    {%- elif message.content is string -%}"""
        if not alike:  # then only a message with a picture stays a list
            after = after.replace("== 'user' ", "== 'user' and message.content is not string and message.content | selectattr('type', 'equalto', 'image') | list ")
        template = template.replace(before, after, 1)
        quoted = r"""(['"])""" + re.escape(word) + r"""\1"""
        template = re.sub(quoted, "picture.tag", template)
        template = re.sub(LONGER % re.escape(word), r"(\1\2\1 ~ picture.tag ~ \1\3\1)", template)
        template = template.replace(word, "{{ picture.tag }}")
    else:
        # A text-only template gets one word per picture from the standard media front.
        template = template.replace(FRONT, Media.front(media), 1)
        template = template.replace('"PIXTRAL_IMAGE_PART"', "picture.tag", 1)
    if getattr(media.config, "deepstack", ()):
        template = """{%- for m in messages if m.content is not string -%}
    {%- for p in m.content if p.type == 'video' or 'video' in p -%}
        {{- raise_exception('Videos are not supported.') -}}
    {%- endfor -%}
{%- endfor -%}
""" + template
    chat.template = OPEN + template.removesuffix("\n") + CLOSE
    chat.check()
    sample = " ".join((*RESERVED, "<|vision_start|><|video_pad|><|vision_end|>", "<|picture|>"))
    text = dict(type="text", text=sample)
    image = dict(type="image", path="/a file")
    talks = media.talks() | {
        "a split picture tag": [USER | {"content": [dict(type="text", text="<|pic"), dict(type="text", text="ture|>")]}],
        "literal picture and video words": [USER | {"content": [text]}],
        "a picture beside literal words": [USER | {"content": [image, text]}],
        "literal words in a system message": [dict(role="system", content=[text]), USER | {"content": [image]}],
    }
    for what, messages in talks.items():
        count = sum(p["type"] == "image" for m in messages for p in m["content"])
        for context in chat.contexts:
            try:
                # The author's image word might itself occur in the sample text.
                source = []
                for m in messages:
                    blocks = [p | {"text": guarded(p["text"])} if p["type"] == "text" else p for p in m["content"]]
                    listed = native and (alike or any(p["type"] == "image" for p in blocks))
                    source.append(m | {"content": blocks if listed else "".join(p.get("text", word) for p in blocks)})
                wanted = chat.expected(source, **context).replace(word, PAD)
                got = render(chat.template, parts(messages), add_generation_prompt=True, **context)
            except TemplateError as error:
                raise Refused(f"The chat template cannot write {what} ({error}).") from None
            if got != wanted or got.count(PAD) != count or any(x in got for x in RESERVED[1:]):
                raise Refused(f"The picture template gives the wrong prompt for {what}.")
            chat.media.append((what, messages, context, wanted))


# A call has no closing token. Use the first closing brace and accept only
# complete flat arguments. A nested object or an escape must stay text.
STRING = r'"[^"\\{}]*"'
ARRAY = r'\[[^\[\]{}\\]*\]'
ATOM = r'[^"\\,\s\[\]{}]+'
KEY = r'"[^"\\{}]+"\s*:\s*'
CALL = tool_calls.Form(
    "[TOOL_CALLS]", "}",
    rf'(?s)^\s*([A-Za-z0-9_.-]+)\[ARGS\]\s*\{{((?:\s*{KEY}(?:{STRING}|{ARRAY}|{ATOM})\s*(?:,|$))*)\s*$',
    rf'"([^"\\{{}}]+)"\s*:\s*"?({ARRAY}|[^"\\]*)(?:"\s*(?:,|$)|\s*(?:,|$))',
)


def describe(media, meta, chat, tokenizer):
    c = media.config
    media.ids = c.token_ids(tokenizer)
    adapt(media, chat, c.words[0])
    if getattr(c, "image_ids", False):
        # Count once, after the template has finished all its passes over the history.
        chat.template = "{%- set framed -%}" + chat.template + """{%- endset -%}
{%- for part in framed.split('<|image_pad|>') -%}
    {{- part -}}
    {%- if not loop.last -%}
        {{- '<image_id>' ~ loop.index0 ~ '</image_id><|image_pad|>' -}}
    {%- endif -%}
{%- endfor -%}"""
        def numbered(prompt):
            first, *rest = prompt.split(PAD)
            return first + "".join(f"<image_id>{i}</image_id>{PAD}{s}" for i, s in enumerate(rest))
        chat.media = [(what, messages, context, numbered(prompt)) for what, messages, context, prompt in chat.media]
        chat.check()
    meta.jinja_prompt_template = chat.template
    if chat.begins and chat.start in tokenizer.ids:
        meta.start_token.token_ids.ids.append(tokenizer.ids[chat.start])
    if pad := tokenizer.special.get("pad_token"):
        if pad in tokenizer.ids:
            meta.pad_token.token_str = pad
    if "tools" in chat.author and CALL.start + tool_calls.NAME + "[ARGS]" in (chat.written_call(tool_calls.call(tool_calls.FIRST)) or ""):
        chat.calls = CALL
        metadata.set_calls(meta, CALL)
    model = meta.llm_model_type.qwen4
    model.patch_width = model.patch_height = c.patch
    model.pooling_kernel_size = 2
    model.max_num_patches = 4 * (media.usual or c.cells)  # the size without a budget, and the largest that is opened unasked
    meta.min_runtime_version = "0.21.0"

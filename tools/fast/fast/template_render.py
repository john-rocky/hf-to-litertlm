"""Compile Jinja locally and translate expressions for the runtime."""
import json
import re
from datetime import datetime
from functools import lru_cache

import jinja2
import jinja2.ext
import jinja2.sandbox

from .errors import TemplateError, Unusable

SPARK_TOOL = r"{{- '\n' + (tool.function | tojson(separators=(',', ':'))) }}"
SPARK_VALUE = "{{- '<arg_key>' ~ k ~ '</arg_key><arg_value>' ~ (v if v is string else v | tojson(separators=(', ', ': '))) ~ '</arg_value>' }}"


def spark_tools(template):
    return ("<｜start▁of▁sentence｜><|Bot|>" in template and "{%- for tool in tools %}" in template
            and "{%- for k, v in args.items() %}" in template and SPARK_TOOL in template and SPARK_VALUE in template)


@lru_cache(maxsize=32)
def compiled(template):
    """Compile for the local Jinja checks."""
    from .inkling_chat import has_headers

    def stop(message):
        raise TemplateError(message)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    if has_headers(template) or spark_tools(template):
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, **kw: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, **kw)
    else:
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, **kw: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent)
    # Two filters that only the runtime has; templates of published files use them.
    env.filters["lstrip"], env.filters["rstrip"] = (lambda text, letters=None: str(text).lstrip(letters)), (lambda text, letters=None: str(text).rstrip(letters))
    env.globals.update(raise_exception=stop, strftime_now=lambda form: datetime.now().strftime(form))
    try:
        return env.from_string(without_marks(template))
    except jinja2.TemplateError as error:
        raise TemplateError(str(error)) from None


def render(template, messages, **context):
    """Render a prompt for the local checks."""
    try:
        return compiled(template).render(messages=messages, **context)
    except (MemoryError, TemplateError):
        raise
    except Exception as e:  # A template expression can also raise an ordinary Python exception.
        raise TemplateError(str(e)) from None


def without_marks(template):
    """Marks for training, {% generation %} and its end, print nothing, and only the transformers library knows them. Something has to stand in
    their place: the white space in front of them would go with them otherwise, taken away by a block that comes behind."""
    template = re.sub(r"\{%(-?)\s*generation\s*(-?)%\}", r"{%\1 if true \2%}", template)
    return re.sub(r"\{%(-?)\s*endgeneration\s*(-?)%\}", r"{%\1 endif \2%}", template)


def with_first_space(template):
    """The lines that are put in front of the template take the white space behind them away. So what it begins with is written as a text."""
    rest = template.lstrip()
    space = template[: len(template) - len(rest)]
    if re.match(r"\{[%#{]-", rest):  # the template takes it away itself
        space = ""
    elif re.match(r"\{[%#](?!\+)", rest):  # the library takes away what stands in front of a block on its own line
        space = space.rstrip(" \t")
    return f"{{{{- {json.dumps(space)} -}}}}{rest}" if space else template


# A name with all that follows it: x.content.split('a')[0]
CHAIN = r"""(?<![\w.'"])[A-Za-z_]\w*(?:\.\w+|\[[^\[\]]*\]|\((?:[^()'"]|'[^']*'|"[^"]*")*\))*"""


def in_words_of_the_runtime(template):
    """The template engine of the runtime (LiteRT-LM 0.21.0) lacks a few things, and it knows other words for the same. Each change stands
    between the marks of the template only, and check() and check_template.py hold the result against the author's prompts."""

    if spark_tools(template):
        from .inkling_chat import COMPACT

        template = COMPACT + template.replace(SPARK_TOOL, r"{{- '\n' + (compact(tool.function, false)) }}")
        template = template.replace(SPARK_VALUE, SPARK_VALUE.replace("(separators=(', ', ': '))", ""))

    def inside(tag):
        # The runtime sorts a new call's keys, then puts the name first in history.
        if call := re.fullmatch(r"(\{\{-?\s*)(\w+\.function)(\s*\|\s*tojson\s*-?\}\})", tag[0]):
            f = call[2]
            return (call[1] + f"(dict(name={f}.name, arguments={f}.arguments) "
                    f"if {f} | length == 2 and {f}.name is defined and {f}.arguments is defined else {f})" + call[3])
        text = re.sub(rf"({CHAIN})\.(title|capitalize|lstrip)\(\)", r"(\1 | \2)", tag[0])  # a text has no such method there, but the filters exist
        while (changed := re.sub(rf"({CHAIN})(?<=\))(?=\[(?!(?:0|-1)\]))", r"(\1)", text)) != text:  # an index behind a call is a fault of syntax there; the common [0] and [-1] it mostly knows
            text = changed
        return text

    template = re.sub(r"\{[{%].*?[}%]\}", inside, template, flags=re.DOTALL)
    return re.sub(r"%\}\n\n\Z", "%}\n", template)  # the library drops the last line break of the source before it reads it


def group_suffix_filter(template):
    """The runtime can apply trim to the result of endswith instead of its argument."""
    return re.sub(r"(\{%-?\s*(?:if|elif)\s+\w+\.endswith\()\s*(\w+\s*\|\s*trim)\s*\)", r"\1(\2))", template)


def none_is_no_list(template, name):
    """In the template engine of the runtime `none is iterable` is true, and in the library it is false."""
    template = re.sub(rf"\b{name} is iterable\b", f"({name} is iterable and {name} is not none)", template)
    return re.sub(rf"\b{name} is not iterable\b", f"({name} is not iterable or {name} is none)", template)



def read_template(path):
    try:
        text = path and path.read_text(encoding="utf-8")
        if path and not text.strip():
            raise Unusable(f"{path} is empty, so it can not be a template")
        return text
    except OSError as e:
        raise Unusable(f"{path} can not be read: {e.strerror}") from None
    except UnicodeDecodeError:
        raise Unusable(f"{path} is no text, so it can not be a template") from None


def parts(messages):
    """The messages as the runtime hands them over."""
    def content(message):
        text = message.get("content", "")
        if isinstance(text, list):
            return text
        if message["role"] != "tool":
            return [{"type": "text", "text": text}]
        try:
            response = json.loads(text)
        except (TypeError, ValueError):
            response = "" if text is None else text
        return [{"type": "tool_response", "name": message.get("name", ""), "response": response}]

    return [m | {"content": content(m)} for m in messages]

"""Compile Jinja locally and translate expressions for the runtime."""
import json
import re
from datetime import datetime
from functools import lru_cache

import jinja2
import jinja2.ext
import jinja2.sandbox

from .errors import Refusal, TemplateError, Unusable
from .internlm_words import add_bos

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
        raise Refusal(message)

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
        if tag["raw"]:
            return tag[0]
        # The runtime sorts a new call's keys, then puts the name first in history.
        if call := re.fullmatch(r"(\{\{-?\s*)(\w+\.function)(\s*\|\s*tojson\s*-?\}\})", tag[0]):
            f = call[2]
            return (call[1] + f"(dict(name={f}.name, arguments={f}.arguments) "
                    f"if {f} | length == 2 and {f}.name is defined and {f}.arguments is defined else {f})" + call[3])
        # Keep the quotes so calls with string arguments still match.
        literals = []

        def hide(match):
            # The runtime finds a method such as replace('a', 'b') on one line only: a line break inside the quotes is written as an escape.
            literals.append(re.sub(r"(?<!\\)(?:\r\n|\r|\n)", r"\\n", match[0]))
            return f"'{len(literals)-1}'"

        text = jinja2.lexer.string_re.sub(hide, tag[0])
        text = re.sub(r"tojson\(\s*ensure_ascii\s*=\s*[Ff]alse\s*\)", "tojson", text)
        text = re.sub(rf"({CHAIN})\.(title|capitalize|lstrip|upper|lower)\(\)", r"(\1 | \2)", text)
        # A delimiter in a formatted message. The runtime has split, but no find.
        def find(match):
            name, index = match.groups()
            needle = f"'{index}'"
            if literals[int(index)] in ("''", '""'):
                return "0"
            return f"(({name}.split({needle}) | first | length) if {needle} in {name} else -1)"

        text = re.sub(rf"({CHAIN})\.find\(\s*'(\d+)'\s*\)", find, text)
        while (changed := re.sub(rf"({CHAIN})(?<=\))(?=\[(?!(?:0|-1)\]))", r"(\1)", text)) != text:  # an index behind a call is a fault of syntax there; the common [0] and [-1] it mostly knows
            text = changed
        return re.sub(r"'(\d+)'", lambda m: literals[int(m[1])], text)

    tag = r"\{[{%](?:" + jinja2.lexer.string_re.pattern + r"""|[^'"])*?[}%]\}"""
    raw = r"\{%[-+]?\s*raw\s*[-+]?%\}.*?\{%[-+]?\s*endraw\s*[-+]?%\}"
    template = re.sub(f"(?P<raw>{raw})|{tag}", inside, template, flags=re.DOTALL)
    return re.sub(r"%\}\n\n\Z", "%}\n", template)  # the library drops the last line break of the source before it reads it


def group_suffix_filter(template):
    """The runtime can apply trim to the result of endswith instead of its argument."""
    return re.sub(r"(\{%-?\s*(?:if|elif)\s+\w+\.endswith\()\s*(\w+\s*\|\s*trim)\s*\)", r"\1(\2))", template)


def none_is_no_list(template, name):
    """In the template engine of the runtime `none is iterable` is true, and in the library it is false."""
    template = re.sub(rf"\b{name} is iterable\b", f"({name} is iterable and {name} is not none)", template)
    return re.sub(rf"\b{name} is not iterable\b", f"({name} is not iterable or {name} is none)", template)



PLAIN = "{% for m in messages %}{{ m.content if m.content is string else m.content | map(attribute='text') | join }}{% endfor %}"


def plain_template(folder):
    """For a model that only goes on with a text: the text as it is, behind the start token where the tokenizer writes one in front of plain text."""
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8")) if (folder / name).is_file() else {}
    settings = read("tokenizer_config.json")
    usual = settings.get("bos_token")
    usual = usual.get("content") if isinstance(usual, dict) else usual
    starts, start = add_bos(settings), usual
    if starts is None:
        start = None
        from .byte_bpe import tokenizer_file
        from .find_model import SENTENCE_PIECE

        with tokenizer_file(folder) as path:
            if not path.is_file() and any((folder / name).is_file() for name in SENTENCE_PIECE):
                from .sentence_piece import check

                # The converted processor defaults to BOS for Llama and no BOS for T5.
                return ("{{ bos_token }}" if check(settings) else "") + PLAIN
            last = (json.loads(path.read_text(encoding="utf-8")).get("post_processor") or {}) if path.is_file() else {}
        for p in last.get("processors", [last]):
            if p.get("type") in ("BertProcessing", "RobertaProcessing"):
                start = p["cls"][0] + (start or "")
            elif p.get("type") == "TemplateProcessing":
                prefix = []
                for part in p["single"]:
                    if "SpecialToken" not in part:
                        break
                    name = part["SpecialToken"]["id"]
                    special = p.get("special_tokens", {}).get(name, {})
                    tokens = special.get("tokens") or [name]
                    if "ids" in special and len(tokens) != len(special["ids"]):
                        raise Unusable("Give --template FILE. The processor lacks the text of a start token.")
                    prefix.extend(tokens)
                if prefix:
                    start = "".join(prefix) + (start or "")
        starts = start is not None
    if not starts:
        return PLAIN
    # Another token than the usual one stands in the template by its name.
    return ("{{ bos_token }}" if start == usual else "{{ " + json.dumps(start, ensure_ascii=False) + " }}") + PLAIN


def is_plain(path):
    return path == "plain" or str(path) == "plain" and not path.exists()


def read_example(path):
    """Keep the message out of the stored template and the command in the file."""
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise Unusable(f"Cannot read --example {path} as UTF-8 ({error}).") from None
    if not text.strip():
        raise Unusable(f"Give --example a file with one message. {path} is empty.")
    return text.removesuffix("\n")


def read_template(path, folder=None):
    if folder and is_plain(path):
        return plain_template(folder)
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

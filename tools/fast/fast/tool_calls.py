"""Reads from the chat template how the model writes the call of a tool, so that the runtime can take it out of an answer.

The template is asked to write a call whose name and values are known. What stands between these words are the marks of the model, and
from them come the two patterns that the file gives to the runtime. Then the template writes more calls, and the patterns have to give
back the same names and values. If they do not, the file says nothing about calls, and a call stays a part of the text."""
import json
import re
from typing import NamedTuple

NAME = "get_weather"
TOOL = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": "Tells the weather of a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]},
    },
}
RESULT = {"role": "tool", "name": NAME, "content": '{"sky": "clear"}'}
FIRST = {"city": "Lyon", "days": 407}
TRIALS = [(FIRST,), ({},), ({"city": 'a "b", c\nd'},), ({"city": "Lyon"}, {"days": 2})]  # each is one answer with one call or two
TAG = r"<[^<>]*>"


class Form(NamedTuple):
    start: str  # the mark that opens a call, or all calls of an answer
    end: str
    call: str  # finds the name and the arguments between these marks
    argument: str  # finds the name and the value of an argument; empty when the arguments are JSON


MINICPM5 = Form("<function name=", "</function>", "", "")  # the runtime has its own patterns for the type of that name
QWEN = Form("<tool_call>", "</tool_call>", "", "")  # what the runtime takes for the two Qwen types when a file names no marks


def call(*arguments):
    """An answer that calls the tool, once for each of the arguments."""
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": NAME, "arguments": x}} for x in arguments]}


def find_form(write, kind="generic_model"):
    """The form of the calls, or None. `write` gives the text of such an answer, or None when the template refuses it. `kind` is the type that the
    file names: with minicpm5 the runtime does not ask the file for a form, and with a Qwen type it reads all between the two marks as JSON."""
    written = write(call(FIRST)) or ""
    if kind == "minicpm5":
        return MINICPM5 if all(read_minicpm5(write(call(*x)) or "") == [(NAME, {key: str(value) for key, value in x[0].items()})] for x in TRIALS if len(x) == 1) else None
    form = json_form(written) or marks_form(written)
    if kind != "generic_model" and form is None:
        form = QWEN  # JSON in another spelling, for example without spaces
    if form is None:
        return None

    def matches(candidate):
        parse = read if kind == "generic_model" or candidate.argument else read_json
        for arguments in TRIALS:
            sample = write(call(*arguments))
            if sample is not None and parse(candidate, sample) != [(NAME, x) for x in arguments]:
                return False
        return True

    if matches(form):
        return form
    # A wrapper around the entire answer can hide the marks repeated for each call.
    if kind == "generic_model" and form.argument:
        inner = marks_form(written, inner=True)
        if inner and inner != form and matches(inner):
            return inner
    return None


def json_form(written):
    """<tool_call>{"name": NAME, "arguments": {...}}</tool_call>"""
    found = re.search(rf'(<[^<>\s]+>)\s*\{{"name": "{NAME}", "arguments": \{{[^{{}}]*\}}\}}\s*(<[^<>\s]+>)', written)
    if found and re.sub(r"\W", "", found[1]) == re.sub(r"\W", "", found[2]):  # the same word opens and closes
        return Form(found[1], found[2], r'(?s)"name":\s*"([^"]+)",\s*"arguments":\s*(\{.*\})\s*\}', "")
    return None


def marks_form(written, inner=False):
    """<function=NAME><parameter=KEY>VALUE</parameter></function> and its relatives: every name and every value stands between marks."""
    (key, value), (next_key, next_value) = FIRST.items()
    found = re.fullmatch(rf"(.*){NAME}(.*?){key}(.*?){value}(.*?){next_key}(.*?){next_value}(.*)", written, re.DOTALL)
    if not found:
        return None
    head, before_key, before_value, between, before_next, tail = found.groups()
    opens_key = before_key[max(before_key.rfind("<"), 0) :]
    closes_value = between.removesuffix(opens_key)
    if "<" not in opens_key or closes_value == between or before_value != before_next or not tail.startswith(closes_value.rstrip()):
        return None
    around = marks_around(head, tail[len(closes_value.rstrip()) :], inner)
    if around is None:
        return None
    start, opens_call, closes_call, end = around
    call = rf'(?s){loose(opens_call)}\s*([^<>"\s]+)\s*{loose(before_key.removesuffix(opens_key))}(.*?){loose(closes_call) or "$"}'
    argument = rf'(?s){loose(opens_key)}\s*([^<>"\s]+)\s*{loose(before_value)}{line_break(before_value[-1:])}(.*?){line_break(closes_value[:1])}{loose(closes_value)}'
    return Form(start, end, call, argument)


def marks_around(head, tail, inner=False):
    """(the mark that opens a call, what follows up to the name, what ends the call, the mark that closes it), from the text around it."""
    run = re.search(rf"((?:{TAG}\s*)*)(<[^<>]*)?$", head)
    begun = run[2] or ""
    tags = list(re.finditer(TAG, run[1]))
    for tag in reversed(tags) if inner else tags:
        end = tag[0].replace("<", "</", 1)
        if end in tail:
            return tag[0], run[1][tag.end() :] + begun, tail[: tail.index(end)], end
    word = re.match(r"<([^\s<>=]+)", begun)  # the name stands inside the first mark: <function name="NAME">
    if word and (end := f"</{word[1]}>") in tail:
        return begun, "", tail[: tail.index(end)], end
    return None


def loose(marks):
    """A pattern for these marks that leaves the white space between them open."""
    return r"\s*".join(re.escape(x) for x in marks.split())


def line_break(letter):
    return r"\n?" if letter == "\n" else ""


def read(form, written):
    """The calls in a text, [(name, arguments)], read as the runtime reads them; None when a part is not understood."""
    calls = []
    for block in re.findall(f"(?s){re.escape(form.start)}(.*?){re.escape(form.end)}", written):
        found = re.findall(form.call, block)
        if not found:
            return None
        calls += [(name, by_marks(form, inside) if form.argument else plain(inside)) for name, inside in found]
    return calls


def read_json(form, written):
    """The same for a Qwen type: what stands between two marks is one call in JSON, or a list of calls."""
    calls = []
    for block in re.findall(f"(?s){re.escape(form.start)}(.*?){re.escape(form.end)}", written):
        found = plain(block)
        for x in found if isinstance(found, list) else [found]:
            if not isinstance(x, dict) or set(x) != {"name", "arguments"} or not isinstance(x["arguments"], dict):
                return None
            calls.append((x["name"], x["arguments"]))
    return calls


def read_minicpm5(written):
    """The same for the type minicpm5, as LiteRT-LM 0.21.0 does it (minicpm5_data_processor.cc): one call at most, at the first "<function", but with
    the arguments of all that follow. A value ends at the first "</param>" and stays a text."""
    written = written[max(written.find("<function"), 0) :]
    pattern = lambda text: re.compile(text.replace("_", r"[ \t\n\f\r]"), re.DOTALL)  # what RE2 takes for \s
    found = pattern(r"""<function_+name_*=_*["']([^"']+)["']_*>""").match(written)
    values = pattern(r"""<param_+name_*=_*["']([^"']+)["']_*>(.*?)</param>""").findall(written[found.end() :]) if found else ()
    inside = lambda value: value[9:-3] if len(value) >= 12 and value.startswith("<![CDATA[") and value.endswith("]]>") else value
    return [(found[1], {key: inside(value) for key, value in values})] if found else []


def by_marks(form, inside):
    """A value stays text where the tool asks for a text. Every other value is read as JSON, if it is JSON."""
    kinds = TOOL["function"]["parameters"]["properties"]
    return {key: value if kinds.get(key, {}).get("type") == "string" else plain(value) for key, value in re.findall(form.argument, inside)}


def plain(text):
    try:
        return json.loads(text)
    except ValueError:
        return text

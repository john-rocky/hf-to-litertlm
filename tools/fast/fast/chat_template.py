"""Takes a chat template over from the original model, and shows that the prompts stay the same.

The runtime differs from the library that the author wrote the template for: it hands the content of a message over as a list of parts,
not as text. Most templates then print nothing in its place, without an error. So a few lines are put in front of the author's template
that turn the parts into text again, and the template itself stays as it is.
"""
import json
import re
from datetime import datetime
from functools import lru_cache
from itertools import product

import jinja2
import jinja2.ext
import jinja2.sandbox

from .errors import Refused

FRONT = """\
{#- The runtime hands the content of a message over as a list of parts; the template below expects text. -#}
{%- set plain = namespace(messages=[]) -%}
{%- for message in messages -%}
    {%- set words = namespace(text='') -%}
    {%- if message.content is string -%}
        {%- set words.text = message.content -%}
    {%- elif message.content -%}
        {%- for part in message.content -%}
            {%- if part.type == 'text' -%}
                {%- set words.text = words.text + part.text -%}
            {%- elif part.type == 'tool_response' -%}
                {%- set answer = part.response if part.response is string else part.response | tojson -%}
                {%- set plain.messages = plain.messages + [dict(role='tool', name=part.name, content=answer)] -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if message.role != 'tool' or words.text -%}
        {%- set plain.messages = plain.messages + [dict(message, content=words.text)] -%}
    {%- endif -%}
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
{#- The template below wants the thoughts of every earlier answer. An answer that comes without them gets an empty text. -#}
{%- set plain = namespace(messages=[]) -%}
{%- for message in messages -%}
    {%- set thoughts = dict(reasoning_content=message.reasoning_content | default('')) if message.role == 'assistant' else dict() -%}
    {%- set plain.messages = plain.messages + [dict(message, **thoughts)] -%}
{%- endfor -%}
{%- set messages = plain.messages -%}
"""
ANSWER_AT_ONCE = "{%- set enable_thinking = enable_thinking | default(false) -%}\n"
# The runtime writes a talk twice, up to the last answer and with the next question behind it, and hands on what is new. Some templates
# write the last answer in another way than an earlier one. So the first text is written with a question behind it too, and cut off there.
NEXT = "(the next question)"
OPEN_END = """\
{%%- set ends_with_answer = (messages | last).role == 'assistant' and not add_generation_prompt -%%}
{%%- if ends_with_answer -%%}{%%- set messages = messages + [dict(role='user', content=%s)] -%%}{%%- endif -%%}
{%%- set talk -%%}%s{%% endset -%%}
{{- talk.split(%s)[0] if ends_with_answer else talk -}}"""

QUESTION, ANSWER = "What is the capital of France?", "The capital of France is Paris."
USER, ASSISTANT = {"role": "user", "content": QUESTION}, {"role": "assistant", "content": ANSWER}
SYSTEM, AGAIN = {"role": "system", "content": "Answer in one sentence."}, {"role": "user", "content": "And of Italy?"}
NO_THOUGHT, A_THOUGHT = {"reasoning_content": ""}, {"reasoning_content": "The user asks for a city."}
NONE = {"tools": None, "documents": None}
TALKS = {
    "a question": [USER],
    "a system message and a question": [SYSTEM, USER],
    "a second question": [USER, ASSISTANT, AGAIN],
    "a system message and a second question": [SYSTEM, USER, ASSISTANT, AGAIN],
}
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Tells the weather of a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


class TemplateError(Exception):
    """The author's template refuses this conversation, for example a system message."""


def read(folder):
    """The author's template, from the place where the transformers library looks first."""
    if (folder / "chat_template.jinja").is_file():
        return (folder / "chat_template.jinja").read_text(encoding="utf-8")
    path = folder / "tokenizer_config.json"
    found = json.loads(path.read_text(encoding="utf-8")).get("chat_template") if path.is_file() else None
    if isinstance(found, list):  # several templates with names
        found = {x["name"]: x["template"] for x in found}.get("default")
    if not found:
        raise Refused("The model has no chat template, so nothing says how a question has to be written. Give one with --template FILE.")
    return found


@lru_cache(maxsize=32)
def compiled(template):
    """The template as the transformers library reads it."""

    def stop(message):
        raise TemplateError(message)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, **kw: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent)
    # Two filters that only the runtime has; templates of published files use them.
    env.filters["lstrip"], env.filters["rstrip"] = (lambda text, letters=None: str(text).lstrip(letters)), (lambda text, letters=None: str(text).rstrip(letters))
    env.globals.update(raise_exception=stop, strftime_now=lambda form: datetime.now().strftime(form))
    return env.from_string(without_marks(template))


def render(template, messages, **context):
    """The prompt as the transformers library writes it."""
    try:
        return compiled(template).render(messages=messages, **context)
    except (jinja2.TemplateError, TypeError) as e:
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

    def inside(tag):
        text = re.sub(rf"({CHAIN})\.(title|capitalize|lstrip)\(\)", r"(\1 | \2)", tag[0])  # a text has no such method there, but the filters exist
        while (changed := re.sub(rf"({CHAIN})(?<=\))(?=\[(?!(?:0|-1)\]))", r"(\1)", text)) != text:  # an index behind a call is a fault of syntax there; the common [0] and [-1] it mostly knows
            text = changed
        return text

    template = re.sub(r"\{[{%].*?[}%]\}", inside, template, flags=re.DOTALL)
    return re.sub(r"%\}\n\n\Z", "%}\n", template)  # the library drops the last line break of the source before it reads it


def none_is_no_list(template, name):
    """In the template engine of the runtime `none is iterable` is true, and in the library it is false."""
    template = re.sub(rf"\b{name} is iterable\b", f"({name} is iterable and {name} is not none)", template)
    return re.sub(rf"\b{name} is not iterable\b", f"({name} is not iterable or {name} is none)", template)


def parts(messages):
    """The messages as the runtime hands them over."""
    return [{**m, "content": [{"type": "text", "text": m["content"]}]} for m in messages]


def marks_of_thought(template, prompt):
    """(what stands in front of the thoughts, what ends them), or None. `prompt` asks for an answer with thoughts; most templates open them there."""
    if opened := re.search(r"<([^<>/\s]*think[^<>/\s]*)>\n?$", prompt):
        return opened[0], f"</{opened[1]}>"
    return ("<think>", "</think>") if "<think>" in template else None


class Chat:
    """The author's template and the one for the file, with what can be seen from the prompts that they write."""

    def __init__(self, template, special):
        template = re.sub("\r\n?", "\n", template)  # as the library reads it; the runtime would write the \r
        self.author, self.special, self.start = template, special, special.get("bos_token", "")
        self.wants_thoughts = self.refuses([USER, ASSISTANT]) and not self.refuses([USER, ASSISTANT | NO_THOUGHT])
        plain, thinking, direct = (self.prompt([USER], **x) for x in ({}, {"enable_thinking": True}, {"enable_thinking": False}))
        self.begins = bool(self.start) and plain.startswith(self.start) and not self.prompt([USER], bos_token="").startswith(self.start)
        starts_again = self.begins and self.start_comes_again()
        self.can_think = thinking != direct
        self.left_open = self.can_think and plain not in (thinking, direct)
        self.thought = marks_of_thought(template, thinking)
        named = "".join(f"{{%- set {k} = {json.dumps(v, ensure_ascii=False)} -%}}\n" for k, v in special.items() if k in template and (k != "bos_token" or starts_again or not self.begins))
        front = (NO_THOUGHTS if self.wants_thoughts else "") + named + (NO_START if self.begins and not starts_again else "") + (ANSWER_AT_ONCE if self.left_open else "")
        body = re.sub(r"tojson\(\s*ensure_ascii\s*=\s*[Ff]alse\s*\)", "tojson", in_words_of_the_runtime(with_first_space(without_marks(template))))
        if starts_again:
            body = CUT_START % (body.removesuffix("\n"), len(self.start))
        self.answer_end = self.after_answer()
        self.template = self.for_the_runtime(front, body, [])
        if self.difference():
            self.template = self.for_the_runtime(front, body, [x for x in NONE if re.search(rf"\b{x}\b", template)])

    def for_the_runtime(self, front, body, nothing):
        """The template of the file. Without tools or documents the library gives the template none for them, and the runtime does not name them
        at all. Most templates take both; `nothing` lists the names that have to be none."""
        front = FRONT + "".join(NOTHING % (x, x) for x in nothing) + front
        for x in nothing:
            body = none_is_no_list(body, x)
        self.template = front + body
        if self.second_question_fails() and (opening := self.question_opening()):
            word = lambda text: json.dumps(text, ensure_ascii=False)
            return front + OPEN_END % (word(NEXT), body.removesuffix("\n"), word(opening + NEXT))
        return self.template

    def prompt(self, messages, **context):
        """What the author's template writes in front of the next answer."""
        if self.wants_thoughts:
            messages = [m | NO_THOUGHT if m["role"] == "assistant" else m for m in messages]
        return render(self.author, messages, **{"add_generation_prompt": True, **NONE, **self.special, **context})

    def refuses(self, messages):
        try:
            render(self.author, messages, **NONE, **self.special)
        except TemplateError:
            return True
        return False

    def start_comes_again(self):
        try:
            return self.start in self.prompt([USER, ASSISTANT, AGAIN])[len(self.start) :]
        except TemplateError:
            return False

    def after_answer(self):
        """The text that ends an answer."""
        return self.prompt([USER, ASSISTANT], add_generation_prompt=False).rpartition(ANSWER)[2]

    def question_opening(self):
        """What stands between the end of an answer and the next question, or None when the template takes no second question."""
        try:
            between = self.prompt([USER, ASSISTANT, AGAIN], add_generation_prompt=False).rpartition(ANSWER)[2].partition(AGAIN["content"])[0]
        except TemplateError:
            return None
        ours, theirs = (re.findall(r"<[^<>]*>|\[[^\[\]]*\]|[^<\[]+|.", text) for text in (between, self.answer_end))
        same = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        return "".join(ours[same:])

    def expected(self, messages, **context):
        """The prompt that the file has to write: the author's, without the start token that the runtime adds."""
        if self.left_open:
            context = {"enable_thinking": False, **context}
        text = self.prompt(messages, **context)
        return text[len(self.start) :] if self.begins else text

    def cases(self):
        """[(what it is, messages, context, prompt)] for every conversation that the author's template takes."""
        found = []
        for what, messages in TALKS.items():
            for context in ({}, {"enable_thinking": True}, {"enable_thinking": False}) if self.can_think else ({},):
                name = what if not context else f"{what}, thinking {'on' if context['enable_thinking'] else 'off'}"
                try:
                    found.append((name, messages, context, self.expected(messages, **context)))
                except TemplateError:
                    continue
        return found

    def difference(self):
        """(what, the prompt of the file, the author's) for the first conversation that the two write differently, both with the same library."""
        for what, messages, context, wanted in self.cases():
            try:
                got = render(self.template, parts(messages), add_generation_prompt=True, **context)
            except TemplateError as e:
                got = f"an error, {e}"
            if got != wanted:
                return what, got, wanted
        return None

    def check(self):
        """Holds the template of the file against the author's. The runtime itself is asked in check_template.py."""
        if found := self.difference():
            what, got, wanted = found
            text = f"The chat template can not be taken over. For {what} it writes {got[-150:]!r} in the file, and {wanted[-150:]!r} in the transformers library"
            raise Refused(f"{text}. Give a template with --template FILE.")

    def second_question_fails(self):
        """True when a longer talk, as the file writes it, does not begin with the shorter one. The runtime then stops at the second question.

        The runtime takes the thoughts out of an answer and gives them to the template apart. Many templates write them for the last answer only."""
        answers = [ASSISTANT, ASSISTANT | A_THOUGHT] if self.thought else [ASSISTANT]
        for answer, context in product(answers, ({}, {"enable_thinking": True}, {"enable_thinking": False})):
            try:
                before = render(self.template, parts([USER, answer]), add_generation_prompt=False, **context)
                after = render(self.template, parts([USER, answer, AGAIN]), add_generation_prompt=True, **context)
            except TemplateError:
                return True
            if ANSWER not in before or not after.startswith(before):
                return True
        return False

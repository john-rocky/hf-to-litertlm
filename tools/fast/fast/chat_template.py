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
from .tool_calls import FIRST, NAME, RESULT, TOOL, call, find_form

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
# When an answer with thoughts is whole, the runtime goes back to where the last message came in and reads that message and the answer again, now
# without the thoughts. Some templates write the thoughts in front of a call of a tool until the next question comes. The text up to the call
# then holds them and the text up to the answer does not, and the runtime stops. These lines empty the thoughts of every answer first.
FORGET = """\
{#- The runtime cannot keep the thoughts in front of a call only until the next question, so they are left out from the start. -#}
{%- set plain = namespace(messages=[]) -%}
{%- for message in messages -%}
    {%- set thoughts = dict(reasoning_content='') if message.role == 'assistant' and message.reasoning_content else dict() -%}
    {%- set plain.messages = plain.messages + [dict(message, **thoughts)] -%}
{%- endfor -%}
{%- set messages = plain.messages -%}
"""
ANSWER_AT_ONCE = "{%- set enable_thinking = enable_thinking | default(false) -%}\n"
# The runtime writes a talk twice, up to the last answer and with the next message behind it, and hands on what is new. Some templates
# write the last answer in another way than an earlier one. So the first text is written with a message behind it too, and cut off there.
NEXT = "(the next message)"
OPEN_END = """\
{%%- set cut_at = '' -%%}
{%%- if (messages | last).role == 'assistant' and not add_generation_prompt -%%}%s{%%- endif -%%}
{%%- set talk -%%}%s{%% endset -%%}
{{- talk.split(cut_at)[0] if cut_at else talk -}}"""
BEHIND_ANSWER = "{%%- set cut_at = %s -%%}{%%- set messages = messages + [dict(role='user', content=%s)] -%%}"
BEHIND_CALL = "{%%- set cut_at = %s -%%}{%%- set messages = messages + [dict(role='tool', name=(messages | last).tool_calls[0].function.name, content=%s)] -%%}"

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
WITH_A_TOOL = {"a question with a tool": [USER]}
WITH_A_CALL = {"the answer of a tool": [USER, call(FIRST), RESULT], "a question behind the answer of a tool": [USER, call(FIRST), RESULT, ASSISTANT, AGAIN]}
CALLED, SAID = call(FIRST) | A_THOUGHT, ASSISTANT | A_THOUGHT
SWITCHES = {}, {"enable_thinking": True}, {"enable_thinking": False}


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
    part = lambda m: {"type": "tool_response", "name": m["name"], "response": json.loads(m["content"])} if m["role"] == "tool" else {"type": "text", "text": m["content"]}
    return [{**m, "content": [part(m)]} for m in messages]


def marks_of_thought(template, prompt):
    """(what stands in front of the thoughts, what ends them), or None. `prompt` asks for an answer with thoughts; most templates open them there."""
    if opened := re.search(r"<([^<>/\s]*think[^<>/\s]*)>\n?$", prompt):
        return opened[0], f"</{opened[1]}>"
    if "[THINK]" in prompt:  # Ministral Reasoning: the system message tells the model to use these
        return "[THINK]", "[/THINK]"
    return ("<think>", "</think>") if "<think>" in template else None


class Chat:
    """The author's template and the one for the file, with what can be seen from the prompts that they write."""

    def __init__(self, template, special, kind="generic_model"):
        template = re.sub("\r\n?", "\n", template)  # as the library reads it; the runtime would write the \r
        self.author, self.special, self.start = template, special, special.get("bos_token", "")
        self.wants_thoughts = self.refuses([USER, ASSISTANT]) and not self.refuses([USER, ASSISTANT | NO_THOUGHT])
        plain, thinking, direct = (self.prompt([USER], **x) for x in ({}, {"enable_thinking": True}, {"enable_thinking": False}))
        self.begins = bool(self.start) and plain.startswith(self.start) and not self.prompt([USER], bos_token="").startswith(self.start)
        starts_again = self.begins and self.start_comes_again()
        self.can_think, self.thinks_unasked = thinking != direct, plain == thinking
        self.left_open = self.can_think and plain not in (thinking, direct)
        self.thought = marks_of_thought(template, thinking)
        named = "".join(f"{{%- set {k} = {json.dumps(v, ensure_ascii=False)} -%}}\n" for k, v in special.items() if k in template and (k != "bos_token" or starts_again or not self.begins))
        front = (NO_THOUGHTS if self.wants_thoughts else "") + named + (NO_START if self.begins and not starts_again else "") + (ANSWER_AT_ONCE if self.left_open else "")
        body = re.sub(r"tojson\(\s*ensure_ascii\s*=\s*[Ff]alse\s*\)", "tojson", in_words_of_the_runtime(with_first_space(without_marks(template))))
        if starts_again:
            body = CUT_START % (body.removesuffix("\n"), len(self.start))
        self.answer_end = self.opening([USER, ASSISTANT], ANSWER)
        self.calls = find_form(self.written_call, kind) if re.search(r"\btools\b", template) else None
        self.template = self.for_the_runtime(front, body)
        if self.calls and (self.difference(self.tool_cases()) or self.stops_behind([USER], call(FIRST), RESULT) or self.stops_behind([USER, call(FIRST), RESULT], ASSISTANT, AGAIN)):
            self.calls = None
            self.template = self.for_the_runtime(front, body)
        self.forgets, self.stops = False, self.stops_when_read_again()
        if self.stops:
            plain, self.template = self.template, self.for_the_runtime(FORGET + front, body)
            if self.difference() or self.difference(self.tool_cases()) or self.stops_when_read_again():
                self.template = plain
            else:
                self.forgets, self.stops = True, None
        self.offers_tools = bool(self.tool_cases()) and not self.difference(self.tool_cases())

    def for_the_runtime(self, front, body):
        """Build the runtime template. If it differs on the comparison cases, retry with defaults for referenced optional variables such as tools or documents."""
        self.template = self.with_open_end(front, body, [])
        if self.difference():
            return self.with_open_end(front, body, [x for x in NONE if re.search(rf"\b{x}\b", self.author)])
        return self.template

    def with_open_end(self, front, body, nothing):
        """`nothing` lists the names that have to be none."""
        front = FRONT + "".join(NOTHING % (x, x) for x in nothing) + front
        for x in nothing:
            body = none_is_no_list(body, x)
        self.template = front + body
        question = self.second_question_fails() and self.opening([USER, ASSISTANT], ANSWER, AGAIN)
        result = self.calls and self.stops_behind([USER], call(FIRST), RESULT) and self.opening([USER, call(FIRST)], self.calls.end, RESULT)
        lines = [text % tuple(json.dumps(x, ensure_ascii=False) for x in (opening + NEXT, NEXT)) if opening else "" for text, opening in ((BEHIND_CALL, result), (BEHIND_ANSWER, question))]
        if question or result:
            inside = f"{{%- if (messages | last).tool_calls -%}}{lines[0]}{{%- else -%}}{lines[1]}{{%- endif -%}}" if self.calls else lines[1]
            return front + OPEN_END % (inside, body.removesuffix("\n"))
        return self.template

    def prompt(self, messages, **context):
        """What the author's template writes in front of the next answer."""
        if self.wants_thoughts:
            messages = [m | NO_THOUGHT if m["role"] == "assistant" else m for m in messages]
        return render(self.author, messages, **{"add_generation_prompt": True, **NONE, **self.special, **context})

    def refuses(self, messages, **context):
        try:
            render(self.author, messages, **{**NONE, **self.special, **context})
        except TemplateError:
            return True
        return False

    def start_comes_again(self):
        try:
            return self.start in self.prompt([USER, ASSISTANT, AGAIN])[len(self.start) :]
        except TemplateError:
            return False

    def written_call(self, answer):
        """An answer that calls a tool, as the author's template writes it, or None when it refuses that."""
        try:
            return self.prompt([USER, answer], tools=[TOOL], add_generation_prompt=False).rpartition(QUESTION)[2]
        except TemplateError:
            return None

    def opening(self, talk, end, follow=None):
        """What stands between the end of an answer and the message that follows, or None when the template takes no such message. Without
        `follow`: the text that ends the answer. `end` is the last thing that the model itself writes there."""
        given = {"add_generation_prompt": False} | ({"tools": [TOOL]} if "tool_calls" in talk[-1] else {})
        last = self.prompt(talk, **given).rpartition(end)[2]
        if follow is None:
            return last
        try:
            between = self.prompt([*talk, follow], **given).rpartition(end)[2].partition(follow["content"])[0]
        except TemplateError:
            return None
        ours, theirs = (re.findall(r"<[^<>]*>|\[[^\[\]]*\]|[^<\[]+|.", text) for text in (between, last))
        same = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        return "".join(ours[same:])

    def expected(self, messages, **context):
        """The prompt that the file has to write: the author's, without the start token that the runtime adds."""
        if self.left_open:
            context = {"enable_thinking": False, **context}
        text = self.prompt(messages, **context)
        return text[len(self.start) :] if self.begins else text

    def cases(self, talks=TALKS, every=False, **given):
        """[(what it is, messages, context, prompt)] for every conversation that the author's template takes. `every`: with the switch for the thoughts
        turned both ways, also where a question alone does not show it."""
        found = []
        for what, messages in talks.items():
            for context in SWITCHES if every or self.can_think else ({},):
                name = what if not context else f"{what}, thinking {'on' if context['enable_thinking'] else 'off'}"
                try:
                    found.append((name, messages, context | given, self.expected(messages, **context, **given)))
                except TemplateError:
                    continue
        return found

    def tool_cases(self, every=False):
        """The same for conversations with a tool, where the tool is in the prompt: a template can leave it out, always or in one way of thinking.
        Where the form of a call is not known, no call ever comes back to the template. `every`: those too whose prompt does not show the tool."""
        if not re.search(r"\btools\b", self.author):
            return []
        talks = WITH_A_TOOL | WITH_A_CALL if self.calls else WITH_A_TOOL
        if every:
            return self.cases(talks, True, tools=[TOOL])
        without = {what: prompt for what, *_, prompt in self.cases(talks)}
        return [case for case in self.cases(talks, tools=[TOOL]) if without.get(case[0]) != case[3]]

    def other_thoughts(self):
        """{effort: what ends the thoughts}: with some values of reasoning_effort a few models write other marks around their thoughts."""
        found = {}
        for effort in ("low", "medium", "high") if self.thought and "reasoning_effort" in self.author else ():
            try:
                marks = marks_of_thought(self.author, self.prompt([USER], reasoning_effort=effort))
            except TemplateError:
                continue
            if marks and marks != self.thought:
                found[effort] = marks[1]
        return found

    def difference(self, cases=None):
        """(what, the prompt of the file, the author's) for the first conversation that the two write differently, both with the same library."""
        for what, messages, context, wanted in self.cases() if cases is None else cases:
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
        return self.stops_behind([USER], ASSISTANT, AGAIN)

    def stops_behind(self, talk, answer, follow):
        """Return true if rendering fails, the first rendering omits the answer, or the continued rendering does not start with the first.
        For tool calls, check for the tool name in place of the answer text.

        The runtime takes the thoughts out of an answer and gives them to the template apart. Many templates write them for the last answer only."""
        shown, given = (NAME, {"tools": [TOOL]}) if any("tool_calls" in m for m in (*talk, answer)) else (ANSWER, {})
        for thoughts, context in product(({}, A_THOUGHT) if self.thought else ({},), SWITCHES):
            try:
                before = render(self.template, parts([*talk, answer | thoughts]), add_generation_prompt=False, **context, **given)
                after = render(self.template, parts([*talk, answer | thoughts, follow]), add_generation_prompt=True, **context, **given)
            except TemplateError:
                return True
            if shown not in before or not after.startswith(before):
                return True
        return False

    def modes(self):
        """The ways to ask in which the answers carry thoughts."""
        if not self.can_think:
            return [{}]
        return [{"enable_thinking": True}, {}] if self.thinks_unasked else [{"enable_thinking": True}]

    def thought_cases(self, every=False):
        """Talks with thoughts and a tool, as the template of the file writes them. The author's may keep thoughts that this one leaves out, or take no such talk."""
        if not (self.calls and self.thought):
            return []
        talks = {"the answer of a tool, with thoughts": [USER, CALLED, RESULT], "a question behind the answer of a tool, with thoughts": [USER, CALLED, RESULT, SAID, AGAIN]}
        found = []
        for (what, talk), mode in product(talks.items(), SWITCHES if every else self.modes()):
            given = mode | {"tools": [TOOL]}
            try:
                found.append((what, talk, given, render(self.template, parts(talk), add_generation_prompt=True, **given)))
            except TemplateError:
                continue
        return found

    def stops_when_read_again(self):
        """The first of these talks in which the runtime would stop at the end of an answer because of thoughts, in words, or None. This is worked out
        from the prompts: it takes what it reads again from two texts, the talk up to where the last message came in and the talk up to the answer, and
        the second has to begin with the first. Where the prompt does not open the thoughts itself, it goes back only to the end of the prompt."""
        if not self.thought:
            return None
        talks = {"a second question": ([USER, SAID], AGAIN, SAID)}
        if self.calls:
            loop = [USER, CALLED, RESULT, CALLED]
            talks |= {"the answer of a tool": (loop[:2], RESULT, SAID), "the answer of a tool that leads to another call": (loop[:2], RESULT, CALLED),
                      "the answer of a second tool": (loop, RESULT, SAID), "a question behind the answer of a tool": ([*loop[:3], SAID], AGAIN, CALLED)}
        for (what, (talk, message, answer)), mode in product(talks.items(), self.modes()):
            given = mode | ({"tools": [TOOL]} if self.calls else {})
            write = lambda messages, ask: render(self.template, parts(messages), add_generation_prompt=ask, **given)
            try:
                begun = write([*talk, message], True)
                if begun.rfind(self.thought[0]) > begun.rfind(self.thought[1]):
                    begun = write(talk, False)
                if not write([*talk, message, answer], False).startswith(begun):
                    return what
            except TemplateError:
                if not self.refuses([*talk, message, answer], add_generation_prompt=False, **given):  # else its author takes no such talk either
                    return what
        return None

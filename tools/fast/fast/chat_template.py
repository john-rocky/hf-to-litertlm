"""Adapt a chat template and compare selected prompts with a local Jinja approximation.

Content, start tokens, optional variables and the default thinking mode can be
normalized. Completed histories may be rewritten to keep the next prompt compatible.
"""
import json
import re
from copy import copy
from datetime import datetime
from itertools import product

import jinja2.meta

from . import inkling_chat, reply_channels
from .classic import DEFAULTS as CLASSICS
from .errors import Refused
from .reply_channels import SWITCHES, marks_of_thought
from .template_render import TemplateError, compiled, group_suffix_filter, in_words_of_the_runtime, none_is_no_list, parts, render, with_first_space, without_marks
from .template_wrappers import (
    ANSWER_AT_ONCE, ANSWERED, BEHIND_ANSWER, BEHIND_CALL, BEHIND_MARK, CALL_NAME, CUT_START, FORGET, FRONT, LAST_ANSWER, NEXT, NOTHING, NO_START, NO_THOUGHTS, OPEN_END, PARTS, TOOL_RESULTS,
)
from .thought_history import loses_thought, retention
from .thought_rewind import condition, earlier_answers, prefix, empty_thought, replay_answers, rewind_failure, with_empty_thought, without_thoughts
from .tool_calls import FIRST, NAME, RESULT, TOOL, call, find_form
from .wholes import IDEFICS, INTERNVL, LLAVA, QWEN2_VL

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
OFF = SWITCHES[2]
ONE_QUESTION = "This file takes one question in each conversation. Start a new one for the next."
LIMIT = """{%- set asked = namespace(once=false) -%}
{%- for item in messages -%}
    {%- if item.role == 'user' -%}
        {%- if asked.once -%}{{- raise_exception('""" + ONE_QUESTION + """') -}}{%- endif -%}
        {%- set asked.once = true -%}
    {%- endif -%}
{%- endfor -%}
"""


INTERN_SYSTEM = {
    "Hermes-2": "你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。",
    "internvl2_5": "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。",
}


def intern_chat(name):
    """The chat method supplies a system message even when the Jinja file omits it."""
    if name == "internlm2-chat":
        name = "Hermes-2"
    if name not in INTERN_SYSTEM:
        raise Refused(f"Give --template FILE for the InternVL conversation {name}.")
    end = "<|im_end|>" + ("\n" if name == "internvl2_5" else "")
    return """{% if messages and messages[0].role != 'system' %}<|im_start|>system
SYSTEMEND{% endif %}{% for m in messages %}<|im_start|>{{ m.role }}
{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<IMG_CONTEXT>\\n' }}{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}END{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}""".replace("SYSTEM", INTERN_SYSTEM[name]).replace("END", end)


def read(folder, *, optional=False, pictures=False):
    """The author's template, from the place where the transformers library looks first."""
    path, saved = folder / "config.json", folder / "chat_template.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    kind = config.get("model_type")
    if kind == "got_ocr2":
        from .ocr import GOT_PROMPT
        return GOT_PROMPT
    intern = kind == "internvl_chat" and (config.get("llm_config") or {}).get("model_type") == "internlm2"
    if kind == "internvl_chat" and config.get("template") and not intern:
        return intern_chat(config["template"])
    preset = pictures and intern and config.get("template") == "internlm2-chat"
    if not preset and (folder / "chat_template.jinja").is_file():
        return (folder / "chat_template.jinja").read_text(encoding="utf-8")
    path = folder / "tokenizer_config.json"
    settings = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    found = None if preset else settings.get("chat_template")
    if isinstance(found, list):  # several templates with names
        found = {x["name"]: x["template"] for x in found}.get("default")
    # Some processors save the template separately from the tokenizer.
    processor = kind in (*IDEFICS, *LLAVA, "dots_ocr") or pictures and kind == "qwen3_vl_moe"
    if not preset and saved.is_file() and (processor or not found and kind in (*QWEN2_VL, *INTERNVL, "qwen3_vl_moe", *CLASSICS)):
        data = json.loads(saved.read_text(encoding="utf-8"))
        found = data.get("chat_template") if isinstance(data, dict) else None
        if not isinstance(found, str):
            raise Refused("Give a string for chat_template in chat_template.json.")
    if not found and intern and config.get("template"):
        start = "{{ bos_token }}" if settings.get("add_bos_token", True) else ""
        return start + intern_chat(config["template"])
    if not found and optional:
        return None
    if not found:
        raise Refused("The model has no chat template, so nothing says how a question has to be written. Give one with --template FILE. For a model that only goes on with a text, write --template plain.")
    return found


def stored(meta):
    """The template in the metadata of a file. Some files have only the words in front of and behind each message: then a template that writes the same."""
    words = meta.prompt_templates
    pairs = ("user", words.user), ("assistant", words.model), ("system", words.system)
    if (meta.jinja_prompt_template or not (words.user.prefix or words.user.suffix)
            or any(re.search(r"{[{%#]", text) for _, x in pairs for text in (x.prefix, x.suffix))):
        return meta.jinja_prompt_template
    said = lambda text: "{{ " + json.dumps(text, ensure_ascii=False) + " }}"
    roles = "".join("{% " + ("elif" if i else "if") + f" m.role == '{role}' %}}" + said(x.prefix) + "{{ text }}" + said(x.suffix)
                    for i, (role, x) in enumerate(pairs))
    return ("{% for m in messages %}{% set text = m.content if m.content is string else m.content | map(attribute='text') | join %}" + roles
            + "{% endif %}{% endfor %}{% if add_generation_prompt %}" + said(words.model.prefix) + "{% endif %}")


def needs_parts(template, special, questions=(USER, AGAIN)):
    """Try the author's string input first, then a list of text parts."""
    given = NONE | special | {"add_generation_prompt": True}

    def keeps_questions(split):
        for message in questions:
            try:
                text = render(template, parts([message]) if split else [message], **given)
            except TemplateError:
                return False
            if message["content"] not in text:
                return False
            if split and re.search(r"""\{\s*['"][^'"]+['"]\s*:|\[\s*['"{]""", text.replace(message["content"], "text")):
                return False
        return True

    return not keeps_questions(False) and keeps_questions(True)


def complete_turns(template, special, *, example=None):
    """Disable what the file does behind the last answer, to see that turn as its author writes it."""
    return Chat(template.replace(ANSWERED, "false").replace(LAST_ANSWER, "false"), special, example=example)


class Chat:
    """The author's template and the one for the file, with what can be seen from the prompts that they write."""

    def __init__(self, template, special, kind="generic_model", *, content=list, front=FRONT, past="prompt", one_question=False, example=None):
        template = re.sub("\r\n?", "\n", template)  # as the library reads it; the runtime would write the \r
        self.author, self.special, self.start = template, special, special.get("bos_token", "")
        self.media, self.content = [], content
        self.kept_empty = None
        self.earlier = False
        self.one_question, self.example = one_question, example
        self.user = USER if example is None else USER | {"content": example}
        self.again = AGAIN
        questions = (self.user,) if one_question or example is not None else (self.user, self.again)
        self.as_parts = needs_parts(template, special, questions)
        env = compiled(template).environment
        names = jinja2.meta.find_undeclared_variables(env.parse(without_marks(template)))
        self.uses_effort = "reasoning_effort" in names
        self.wants_thoughts = not one_question and self.refuses([self.user, ASSISTANT]) and not self.refuses([self.user, ASSISTANT | NO_THOUGHT])
        self.second_unverified = False
        if example is not None and not one_question:
            # A repeated question can hide a lost answer. Keep any tags around the example's text.
            tagged = re.sub(r"(?<=>)[^<>]+(?=<)", "Again", example, count=1)
            for text in dict.fromkeys((example + "?", tagged, AGAIN["content"], "Again")):
                if text == example:
                    continue
                self.again = USER | {"content": text}
                try:
                    self.prompt([self.user, ASSISTANT, self.again])
                    break
                except TemplateError:
                    continue
            else:
                self.second_unverified = True
        self.front = "" if self.as_parts else front
        if self.wants_thoughts:
            self.front = self.with_lines(NO_THOUGHTS)
        # A switch of another name. Those that only decide which earlier thoughts stay do not change the prompt for a first question.
        self.other_switch = next((name for name in sorted(names - {"enable_thinking", "preserve_thinking"}) if re.search(r"(^|_)think(ing)?($|_)", name)
                                  and self.switches(name)), None)
        plain = self.prompt([self.user])
        try:
            thinking, direct = (self.prompt([self.user], **x) for x in SWITCHES[1:])
        except TemplateError:
            thinking = direct = plain
        self.can_think, self.thinks_unasked = thinking != direct, plain == thinking
        self.left_open = self.can_think and plain not in (thinking, direct)
        self.contexts, self.text_content = SWITCHES, None
        # A start token in metadata precedes every prompt, even one with a system message.
        self.begins = False
        if self.start and plain.startswith(self.start) and not self.prompt([self.user], bos_token="").startswith(self.start):
            starts = None if one_question else TALKS | {"an assistant first": [ASSISTANT, self.user], "an assistant alone": [ASSISTANT]}
            self.begins = all(text.startswith(self.start) for *_, text in self.cases(starts, every=True))
        starts_again = not one_question and self.begins and self.start_comes_again()
        # Never copy a reply header from the example into the file.
        self.named = None if one_question else reply_channels.find(self, USER, names)
        self.multipart = not self.named and inkling_chat.matches(self, self.user)
        if self.multipart:
            self.named = inkling_chat.Parts()
            if not one_question:
                self.front = inkling_chat.FRONT
        if self.named:
            self.thought, self.text_content = self.named.default
            self.contexts = self.named.contexts
            if not self.can_think and self.named.switch:
                self.thinks_unasked = self.named.thinks_unasked
            self.can_think = self.named.switch
            self.left_open = False
        else:
            if example is not None:
                try:
                    thinking = self.prompt([USER], enable_thinking=True)
                except TemplateError:
                    thinking = ""
            self.thought = marks_of_thought(template, thinking)
            if not self.thought and "<seed:think>" in template:
                turn = self.stable_header(lambda date: self.prompt([USER, SAID], add_generation_prompt=False, **date))
                if turn and "<seed:think>" + SAID["reasoning_content"] + "</seed:think>" in turn:
                    self.thought = "<seed:think>", "</seed:think>"
        self.prompt_marks = self.thought, self.text_content
        self.reply_marks = self.mark_warning = None
        self.prompt_end = self.repair = None
        named = "".join(f"{{%- set {k} = {json.dumps(v, ensure_ascii=False)} -%}}\n" for k, v in special.items() if k in template and (k != "bos_token" or starts_again or not self.begins))
        front = named + (NO_START if self.begins and not starts_again else "") + (ANSWER_AT_ONCE if self.left_open else "")
        body = in_words_of_the_runtime(with_first_space(without_marks(template)))
        if starts_again:
            body = CUT_START % (body.removesuffix("\n"), len(self.start))
        if self.multipart:
            body = inkling_chat.runtime(body)
        if one_question:
            self.answer_end = inkling_chat.END if self.multipart else ""
            self.behind_mark = ""
            self.calls = self.stops = self.thinking_on_stops = self.thinking_off_stops = None
            self.retention, self.repair_if, self.repair_states = [], "true", [{}]
            self.offers_tools = self.forgets = False
            self.at_once, self.tool_direct, self.direct = [], [], [[], []]
            self.template = self.for_the_runtime(LIMIT + front, body)
            return
        self.answer_end = self.opening([self.user, ASSISTANT], ANSWER) or ""
        # A part can end inside a reply. Only the following EOS ends generation.
        pair = re.fullmatch(r"(<[^<>]+>)(<[^<>]+>)", self.answer_end)
        if pair and self.multipart:
            after_thought = self.opening([self.user, SAID], SAID["reasoning_content"])
            if after_thought and after_thought.startswith(pair[1]) and ANSWER in after_thought:
                self.answer_end = pair[2]
        self.calls = find_form(self.written_call, kind) if re.search(r"\btools\b", template) else None
        self.template = self.for_the_runtime(front, body)
        if self.calls and (self.difference(self.tool_cases()) or self.stops_behind([self.user], call(FIRST), RESULT) or self.stops_behind([self.user, call(FIRST), RESULT], ASSISTANT, self.again)):
            self.calls = None
            self.template = self.for_the_runtime(front, body)
        original_template, open_end = self.unrepaired, self.template
        self.at_once = self.wants_an_answer_at_once()
        self.tool_direct = self.wants_an_answer_at_once(tools=[TOOL]) if "tools" in template else self.at_once
        self.direct = [[i for i, x in enumerate(SWITCHES) if x in group] for group in (self.at_once, self.tool_direct)]
        self.retention, self.repair_if, self.repair_states = retention(self, names, SWITCHES)
        self.thinking_on_stops = self.stops_when_read_again()
        if self.thinking_on_stops and not self.other_switch:
            plain, original = self.template, self.front
            forget = FORGET
            if self.retention:
                forget = "{%- if " + self.repair_if + " -%}" + forget + "{%- endif -%}"
            self.front = self.with_lines(forget)
            self.template = self.for_the_runtime(front, body)
            if self.difference() or self.difference(self.tool_cases()) or self.stops_when_read_again():
                self.template, self.front = plain, original
            else:
                self.thinking_on_stops = None
        self.offers_tools = bool(self.tool_cases()) and not self.difference(self.tool_cases())
        self.thinking_off_stops = self.direct_stop()
        if not self.other_switch and any(self.direct) and (self.thinking_on_stops or self.thinking_off_stops):
            self.take_thoughts_out()
        self.stops = self.stops_where(self.contexts)
        if self.stops or self.second_question_fails():
            # A failed repair must not leave half a rewrite or a synthetic question behind.
            self.template = original_template
            self.repair = None
            self.thinking_off_stops = self.direct_stop()
        if past == "author":
            from .past import author_past

            if candidate := author_past(self):
                self.template, self.prompt_end, self.thought = candidate
                self.prompt_marks = self.thought, self.text_content
                self.thinking_off_stops = self.thinking_on_stops = self.stops = None
        if self.template == original_template and NEXT in open_end and self.at_once and not self.left_open and self.second_question_fails():
            self.keep_empty_thought(open_end)
        if self.thought and self.template == original_template and self.second_question_fails():
            trial = copy(self)
            trial.template = earlier_answers(group_suffix_filter(self.unrepaired))
            trial.earlier = True
            if trial.keeps_answers(self.calls):
                self.template, self.earlier = trial.template, True
                self.stops = self.thinking_on_stops = self.thinking_off_stops = None
        self.end_at_the_mark()
        self.forgets = loses_thought(self, self.contexts, parts, A_THOUGHT["reasoning_content"])

    def keep_empty_thought(self, open_end):
        """The next-question repair can remove an empty thought already written by the prompt."""
        trial = copy(self)
        trial.template = open_end
        if trial.second_question_fails() or not (marks := trial.marks_to_keep()):
            return
        trial.template = with_empty_thought(group_suffix_filter(open_end), marks, condition(self.direct))
        trial.kept_empty = marks[1]
        if not trial.keeps_answers(self.calls):
            return
        body = group_suffix_filter(self.unrepaired)
        split = parts([self.user])
        if not self.as_parts and not self.refuses(split, add_generation_prompt=True) and self.prompt(split) == self.prompt([self.user]):
            body = body.replace(FRONT, TOOL_RESULTS, 1)
        trial.template = replay_answers(body)
        if not trial.keeps_answers(self.calls or "tool_calls" in self.author):
            return
        self.template, self.kept_empty = trial.template, trial.kept_empty
        self.stops = self.thinking_on_stops = self.thinking_off_stops = None

    def keeps_answers(self, calls):
        if not self.template or self.difference(self.cases(every=True) + self.tool_cases(every=True)):
            return False
        if self.second_question_fails() or self.stray_mark_fails() or self.stops_where(self.contexts):
            return False
        if self.stops_when_read_again() or self.direct_stop():
            return False
        return not calls or not (self.stops_behind([self.user], call(FIRST), RESULT) or self.stops_behind([self.user, call(FIRST), RESULT], ASSISTANT, self.again))

    def end_at_the_mark(self):
        """A finished talk ends at the mark of its last answer. What the author writes behind the mark stands in front of the next message."""
        mark = re.match(r"\s*(?:<[^<>]*>|\[[^\[\]]*\])", self.answer_end)
        self.behind_mark = self.answer_end[mark.end() :] if mark else ""
        if not self.behind_mark:
            return
        plain, fails = self.template, self.second_question_fails()
        cases = self.cases(every=True) + self.tool_cases(every=True) + self.thought_cases(every=True)
        before = self.written(cases)
        self.template = BEHIND_MARK % (plain.removesuffix("\n"), len(self.behind_mark), json.dumps(self.answer_end, ensure_ascii=False))
        if self.written(cases) != before or self.direct_stop() != self.thinking_off_stops or self.stops_where(self.contexts) != self.stops or self.second_question_fails() != fails:
            self.template, self.behind_mark = plain, ""

    def switches(self, name):
        """Does this name, set to true or to false, change the prompt for a first question? A template that wants a word there, such as "on", refuses both."""
        try:
            return self.prompt([self.user], **{name: True}) != self.prompt([self.user], **{name: False})
        except TemplateError:
            return False

    def with_lines(self, lines):
        """The loop over the messages in front of the author's template, with these lines at the start of each turn."""
        return (self.front or PARTS).replace("{%- set words =", lines + "{%- set words =", 1)

    def for_the_runtime(self, front, body):
        """Build the runtime template. If it differs on the comparison cases, retry with defaults for referenced optional variables such as tools or documents."""
        self.template = self.with_open_end(front, body, [])
        if self.difference():
            return self.with_open_end(front, body, [x for x in NONE if re.search(rf"\b{x}\b", self.author)])
        return self.template

    def with_open_end(self, front, body, nothing):
        """`nothing` lists the names that have to be none."""
        front = self.front + "".join(NOTHING % (x, x) for x in nothing) + front
        for x in nothing:
            body = none_is_no_list(body, x)
        self.unrepaired = self.template = front + body
        if self.one_question:
            return self.template
        fails, stray = self.second_question_fails(), self.stray_mark_fails()
        question = (fails or stray) and self.opening([self.user, ASSISTANT], ANSWER, self.again)
        result = self.calls and self.stops_behind([self.user], call(FIRST), RESULT) and self.opening([self.user, call(FIRST)], self.calls.end, RESULT)
        if not (question or result):
            return self.template
        text = json.dumps(NEXT)
        user = f"[dict(type='text', text={text})]" if self.as_parts else text
        tool = f"[dict(type='tool_response', name={CALL_NAME}, response={text})]" if self.as_parts else text

        def repaired(question):
            inside = BEHIND_ANSWER % (json.dumps(question + NEXT, ensure_ascii=False), user) if question else ""
            if self.calls:
                line = BEHIND_CALL % (json.dumps(result + NEXT, ensure_ascii=False), tool) if result else ""
                inside = f"{{%- if (messages | last).tool_calls -%}}{line}{{%- else -%}}{inside}{{%- endif -%}}"
            return front + OPEN_END % (inside, body.removesuffix("\n"))

        if fails or not question:
            return repaired(question)
        # Only a stray mark asked for the header behind an answer. Keep it where it costs nothing else.
        plain, self.template = repaired("") if result else self.template, repaired(question)
        if (self.difference() or self.second_question_fails() or self.stray_mark_fails()
                or self.calls and (self.difference(self.tool_cases()) or self.stops_behind([self.user, call(FIRST), RESULT], ASSISTANT, self.again))):
            self.template = plain
        return self.template

    def prompt(self, messages, **context):
        """Render the source with normalized input and defaults."""
        if self.wants_thoughts:
            messages = [NO_THOUGHT | m if m["role"] == "assistant" else m for m in messages]
        return render(self.author, self.content(parts(messages) if self.as_parts else messages), **{"add_generation_prompt": True, **NONE, **self.special, **context})

    def refuses(self, messages, **context):
        try:
            render(self.author, self.content(parts(messages) if self.as_parts else messages), **{**NONE, **self.special, **context})
        except TemplateError:
            return True
        return False

    def start_comes_again(self):
        try:
            return self.start in self.prompt([self.user, ASSISTANT, self.again])[len(self.start) :]
        except TemplateError:
            return False

    def written_call(self, answer):
        """An answer that calls a tool, as the author's template writes it, or None when it refuses that."""
        try:
            return self.prompt([self.user, answer], tools=[TOOL], add_generation_prompt=False).rpartition(self.user["content"])[2]
        except TemplateError:
            return None

    def opening(self, talk, end, follow=None):
        if follow is None:
            return self._opening(talk, end, follow, {})
        if self.as_parts and follow["role"] == "tool":
            follow = follow | {"content": NEXT}
        return self.stable_header(lambda date: self._opening(talk, end, follow, date))

    def stable_header(self, probe):
        """Store only headers independent of the day of conversion."""
        try:
            if "strftime_now" not in self.author:
                return probe({})
            first, second = (probe({"strftime_now": day.strftime}) for day in (datetime(2024, 1, 2), datetime(2025, 6, 13)))
            return first if first == second else None
        except TemplateError:
            return None

    def _opening(self, talk, end, follow, date):
        """What stands between the end of an answer and the message that follows, or None when the template takes no such message. Without
        `follow`: the text that ends the answer. `end` is the last thing that the model itself writes there."""
        given = date | {"add_generation_prompt": False} | ({"tools": [TOOL]} if "tool_calls" in talk[-1] else {})
        try:
            _, found, last = self.prompt(talk, **given).rpartition(end)
            if follow is None:
                return last if found or not self.one_question else None
            between = self.prompt([*talk, follow], **given).rpartition(end)[2].partition(follow["content"])[0]
        except TemplateError:
            return None
        ours, theirs = (re.findall(r"<[^<>]*>|\[[^\[\]]*\]|[^<\[]+|.", text) for text in (between, last))
        same = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        return "".join(ours[same:])

    def expected(self, messages, **context):
        """Use the author's prompt, retaining any repaired prefill at its original answer boundary."""
        if self.left_open:
            context = {"enable_thinking": False, **context}
        source = self
        if self.kept_empty:
            source = copy(self)
            source.author = replay_answers(self.author, prefill=False) or self.author
            context["fast_answer"] = {}
        text = source.prompt(messages, **context)
        if self.kept_empty:
            for i in reversed(range(len(messages) - 1)):
                if messages[i]["role"] != "assistant":
                    continue
                prompt = source.prompt(messages[:i], **(context | {"add_generation_prompt": True, "fast_answer": messages[i]}))
                start = prompt.removesuffix(self.kept_empty)
                if prompt.endswith(self.kept_empty) and text.startswith(start):
                    text = prompt + text[len(start):]
        return text.removeprefix(self.start) if self.begins else text

    def tool_prompt(self, messages, context, text):
        """Allow only the empty block that changes when the call becomes history."""
        if self.earlier and self.calls and messages[-1]["role"] == "tool":
            try:
                later = self.expected([*messages, ASSISTANT, self.again], **context)
            except TemplateError:
                return text
            before, mark, rest = text.rpartition(self.calls.start)
            history = later.rpartition(self.calls.start)[0]
            shorter, longer = sorted((before, history), key=len)
            if mark and longer.startswith(shorter) and re.fullmatch(r"<think>\s*</think>\s*", longer[len(shorter):]):
                text = history + mark + rest
        return text

    def check_part(self, what, messages, context, kind, number, counts):
        advice = "Give a compatible template with --template FILE."
        try:
            wanted = self.expected(messages, **context)
            got = render(self.template, parts(messages), add_generation_prompt=True, **context)
        except (TemplateError, ValueError, LookupError, ArithmeticError) as error:
            raise Refused(f"The chat template cannot write {what}. It says “{error}”. {advice}") from None
        found = counts(got)
        if found[kind] < number:
            raise Refused(f"The new chat template loses an {kind} placeholder in {what}. {advice}")
        if found[kind] != number or sum(found.values()) != number:
            raise Refused(f"The new chat template writes extra placeholders in {what}. {advice}")
        if got != wanted:
            raise Refused(f"The new prompt differs from the author's for {what}. {advice}")
        self.media.append((what, messages, context, wanted))

    def cases(self, talks=None, every=False, **given):
        """[(what it is, messages, context, prompt)] for every conversation that the author's template takes. `every`: with the switch for the thoughts
        turned both ways, also where a question alone does not show it."""
        found = []
        for what, messages in (TALKS if talks is None else talks).items():
            if self.one_question and any(m["role"] == "assistant" for m in messages):
                continue
            if self.example is not None:
                messages = [self.user if m is USER else self.again if m is AGAIN else m for m in messages]
            for context in self.contexts if every or self.can_think or self.text_content or self.one_question and "enable_thinking" in self.author else ({},):
                name = what
                if "reasoning_effort" in context:
                    name += ", reasoning effort " + context["reasoning_effort"]
                if "enable_thinking" in context:
                    name = f"{name}, thinking {'on' if context['enable_thinking'] else 'off'}"
                try:
                    found.append((name, messages, context | given, self.expected(messages, **context, **given)))
                except TemplateError:
                    continue
        return found + self.media if talks is None else found

    def tool_cases(self, every=False):
        """The same for conversations with a tool, where the tool is in the prompt: a template can leave it out, always or in one way of thinking.
        Where the form of a call is not known, no call ever comes back to the template. `every`: those too whose prompt does not show the tool."""
        if self.one_question or not re.search(r"\btools\b", self.author):
            return []
        talks = WITH_A_TOOL | WITH_A_CALL if self.calls else WITH_A_TOOL
        if every:
            return self.cases(talks, True, tools=[TOOL])
        without = {what: prompt for what, *_, prompt in self.cases(talks)}
        return [case for case in self.cases(talks, tools=[TOOL]) if without.get(case[0]) != case[3]]

    def other_thoughts(self):
        """{effort: what ends the thoughts}: with some values of reasoning_effort a few models write other marks around their thoughts."""
        from .thought_marks import prompts

        return {level: pair[1] for level, pair in prompts(self, self.template).items() if pair and pair != self.thought}

    def difference(self, cases=None):
        """(what, the prompt of the file, the author's) for the first conversation that the two write differently, both with the same library."""
        for what, messages, context, wanted in self.cases() if cases is None else cases:
            try:
                got = render(self.template, parts(messages), add_generation_prompt=True, **context)
            except TemplateError as e:
                got = f"an error, {e}"
            if got != self.tool_prompt(messages, context, wanted):
                return what, got, wanted
        return None

    def check(self):
        """Holds the template of the file against the author's. The runtime itself is asked in check_template.py."""
        if found := self.difference():
            what, got, wanted = found
            text = f"The chat template can not be taken over. For {what} it writes {got[-150:]!r} in the file, and {wanted[-150:]!r} in the local check"
            raise Refused(f"{text}. Give a template with --template FILE.")

    def second_question_fails(self):
        return self.stops_behind([self.user], ASSISTANT, self.again)

    def stray_mark_fails(self):
        """A model can close a thought that it never opened. Some authors cut an earlier answer there and leave the last one whole; the runtime then
        refuses the next question."""
        if not self.thought:
            return False
        return self.stops_behind([self.user], ASSISTANT | {"content": ANSWER + self.thought[1].strip() + ANSWER}, self.again)

    def stops_behind(self, talk, answer, follow):
        """The runtime must be able to continue from the completed answer, with or without thoughts."""
        shown = NAME if "tool_calls" in answer else ANSWER
        result = "739152846" if follow["role"] == "tool" else ""
        if result:
            follow = follow | {"content": json.dumps({"sky": result})}
        given = {"tools": [TOOL]} if any("tool_calls" in m for m in (*talk, answer)) else {}
        # A header inferred from question two can change with the turn number or a system message.
        earlier = [[]]
        if NEXT in self.template:
            earlier = [system + [self.user, ASSISTANT | {"content": "Paris."}] * n for system, n in product(([], [SYSTEM]), range(4))]
        for history, thoughts, context in product(earlier, ({}, A_THOUGHT) if self.thought else ({},), SWITCHES):
            messages = [*history, *talk, answer | thoughts]
            try:
                before = render(self.template, parts(messages), add_generation_prompt=False, **context, **given)
                after = render(self.template, parts([*messages, follow]), add_generation_prompt=True, **context, **given)
            except TemplateError:
                if history and self.refuses([*messages, follow], add_generation_prompt=True, **context, **given):
                    continue
                if context and self.refuses([self.user], add_generation_prompt=True, **context, **given):
                    continue
                return True
            if shown not in before or NEXT in before or not after.startswith(before) or (result and result not in after[len(before):]):
                return True
        return False

    def modes(self):
        """Thinking modes inferred from one user question."""
        if not self.can_think:
            found = [{}]
        else:
            found = [{"enable_thinking": True}, {}] if self.thinks_unasked else [{"enable_thinking": True}]
        return [x for x in found if x not in self.at_once]

    def wants_an_answer_at_once(self, **given):
        """Probe all switch settings for this tool context."""
        if not self.thought:
            return []
        try:
            prompts = [render(self.template, parts([self.user]), add_generation_prompt=True, **x, **given) for x in SWITCHES]
        except TemplateError:
            return []
        off = prompts[2]
        if not empty_thought(off, self.thought) and (off == prompts[1] or prefix("", off, self.thought) == ""):
            return []
        return [x for x, text in zip(SWITCHES, prompts) if text == off]

    def direct_stop(self):
        return self.first_stop([case for i, x in enumerate(SWITCHES) for flags in self.repair_states
                                for case in self.cases_read_again(x | flags) if i in self.direct[bool(case[4].get("tools"))]])

    def thought_cases(self, every=False):
        """Talks with thoughts and a tool, as the template of the file writes them. The author's may keep thoughts that this one leaves out, or take no such talk."""
        if not (self.calls and self.thought):
            return []
        talks = {"the answer of a tool, with thoughts": [self.user, CALLED, RESULT], "a question behind the answer of a tool, with thoughts": [self.user, CALLED, RESULT, SAID, self.again]}
        found = []
        for (what, talk), mode in product(talks.items(), SWITCHES if every else self.modes()):
            given = mode | {"tools": [TOOL]}
            try:
                found.append((what, talk, given, render(self.template, parts(talk), add_generation_prompt=True, **given)))
            except TemplateError:
                continue
        return found

    def histories(self, context):
        """[(what it is, messages, an answer with a thought, the message behind it, context, what has to stand in the answer)] for one way to ask. A model that is to answer at once thinks all
        the same now and then."""
        if self.one_question or not self.thought:
            return []
        talks = [("a question", [self.user], SAID, self.again, context, ANSWER),
                 ("a literal tag", [self.user], SAID | {"content": "Say <think>"}, self.again, context, "Say <think>"),
                 ("a question with a system message", [SYSTEM, self.user], SAID, self.again, context, ANSWER)]
        if "tools" in self.author:
            tools = context | {"tools": [TOOL]}
            talks.append(("a question with a tool", [self.user], SAID, self.again, tools, ANSWER))
        if self.calls:
            talks += [("a call of a tool", [self.user], CALLED, RESULT, tools, NAME),
                      ("the answer of a tool", [self.user, call(FIRST), RESULT], SAID, self.again, tools, ANSWER),
                      ("the answer of a tool after a thought", [self.user, CALLED, RESULT], SAID, self.again, tools, ANSWER)]
        if self.text_content:
            def expected(answer, given, shown):
                if self.multipart:
                    return self.named.completed(answer)
                return shown if "tool_calls" in answer else self.named.answer_header(given) + shown

            return [(what, talk, answer | {"channels": {"thought": answer["reasoning_content"]}}, follow, given, expected(answer, given, shown))
                    for what, talk, answer, follow, given, shown in talks]
        return talks

    def cases_read_again(self, context):
        found = []
        for what, messages, answer, follow, given, shown in self.histories(context):
            plain = [{key: value for key, value in message.items() if key not in ("reasoning_content", "channels")} for message in [*messages, answer, follow]]
            try:
                self.prompt(plain[:-2], **given)
                self.prompt(plain, **given)
                self.prompt([*messages, answer], add_generation_prompt=False, **given)
                self.prompt([*messages, answer, follow], **given)
            except TemplateError:
                continue
            found.append((what, messages, answer, follow, given, shown))
        return found

    def stops_where(self, ways):
        """The first stop in one of these ways to ask."""
        return self.first_stop([case for x in ways for case in self.cases_read_again(x)])

    def first_stop(self, cases):
        def write(messages, ask, context):
            return render(self.template, parts(messages), add_generation_prompt=ask, **context)

        return rewind_failure(cases, self.thought, write, TemplateError, self.prompt_end)

    def read_again(self):
        """Selected histories that passed the Python checks."""
        cases = [case for x in self.contexts for case in self.cases_read_again(x) if not self.first_stop([case])]
        if self.prompt_end:
            from .past import plain_replies

            cases.extend(plain_replies(self))
        return cases

    def excluded(self, selected):
        return [case[0] for x in self.contexts for case in self.histories(x) if case not in selected]

    def written(self, cases):
        """The texts for these talks, with and without the beginning of an answer at the end."""
        found = []
        for (_, messages, context, _), ask in product(cases, (True, False)):
            try:
                found.append(render(self.template, parts(messages), add_generation_prompt=ask, **context))
            except TemplateError as error:
                found.append((str(error),))
        return found

    def take_thoughts_out(self):
        """Keep the first repair that passes the probes and preserves unaffected modes."""
        plain, stops_on = self.template, self.thinking_on_stops
        talks = self.cases(every=True) + self.tool_cases(every=True)
        unchanged = talks + [case for case in self.thought_cases(every=True)
                             if {k: v for k, v in case[2].items() if k != "tools"} not in self.tool_direct]
        ways = [(None, False)]
        if marks := self.marks_to_keep():
            ways.append((marks, False))
            if stops_on:
                ways.append((marks, True))
        best = plain
        for marks, always in ways:
            if not always and not self.thinking_off_stops:
                continue
            check = talks if always else unchanged
            self.template = plain
            before = self.written(check)
            candidate = without_thoughts(self.front or PARTS, plain.removeprefix(self.front), self.direct, marks, always, self.repair_if)
            if not candidate:
                continue
            self.template = candidate
            if self.direct_stop() or self.written(check) != before:
                continue
            on = (self.stops_when_read_again() or self.stops_where(self.modes())) if always else stops_on
            if always and on:
                continue
            best, self.thinking_off_stops, self.thinking_on_stops = self.template, None, on
            self.repair = self.front or PARTS, plain.removeprefix(self.front), self.direct, marks, always, self.repair_if
            if not on:
                break
        self.template = best

    def marks_to_keep(self):
        """The assistant header, empty channel and whether calls need it even without reasoning."""
        return self.stable_header(self._marks)

    def _marks(self, date):
        given = date | OFF | ({} if self.at_once else {"tools": [TOOL]})
        direct = render(self.template, parts([self.user]), add_generation_prompt=True, **given)
        empty = empty_thought(direct, self.thought)
        if not empty:
            return None
        before = render(self.template, parts([self.user]), add_generation_prompt=False, **given)
        begin, every = direct.removesuffix(empty).removeprefix(before), False
        if self.calls:
            try:
                loop = self.prompt([self.user, call(FIRST), RESULT], tools=[TOOL], **OFF, **date).removesuffix(empty)
            except TemplateError:
                return None
            every = begin + empty in loop
        return (begin, empty, every) if begin.strip() else None

    def stops_when_read_again(self):
        """Check prefixes across consecutive turns in selected thinking modes."""
        if not self.thought:
            return None
        talks = {"a second question": ([self.user, SAID], self.again, SAID)}
        if self.calls:
            loop = [self.user, CALLED, RESULT, CALLED]
            talks |= {"the answer of a tool": (loop[:2], RESULT, SAID), "the answer of a tool that leads to another call": (loop[:2], RESULT, CALLED),
                      "the answer of a second tool": (loop, RESULT, SAID), "a question behind the answer of a tool": ([*loop[:3], SAID], self.again, CALLED)}
        for (what, (talk, message, answer)), mode, flags in product(talks.items(), self.modes(), self.repair_states):
            given = flags | mode | ({"tools": [TOOL]} if self.calls else {})
            write = lambda messages, ask: render(self.template, parts(messages), add_generation_prompt=ask, **given)
            try:
                begun = prefix(write(talk, False), write([*talk, message], True), self.thought, self.prompt_end)
                whole = write([*talk, message, answer], False)
                shown = NAME if "tool_calls" in answer else ANSWER
                if begun is None or not whole.startswith(begun) or shown not in whole[len(begun):]:
                    return what
            except TemplateError:
                if not self.refuses([*talk, message, answer], add_generation_prompt=False, **given):  # else its author takes no such talk either
                    return what
        return None

"""Infer named reply headers from complete assistant turns.

The runtime treats a literal header quoted in an answer as a header and handles it differently in streams and whole replies.
"""
import re
from os.path import commonprefix

from .errors import TemplateError, Unusable
from .tool_calls import FIRST, TOOL, call

SWITCHES = {}, {"enable_thinking": True}, {"enable_thinking": False}
FIELDS = "thinking", "reasoning_content", "reasoning"
EFFORTS = ({}, {"reasoning_effort": "low"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "high"})
OPENING = r"<([^<>/\s]*think[^<>/\s]*)>"
TAG = r"<[^<>\s]+>"
HEADER = re.compile(rf"({TAG})[\w.-]+({TAG})")
ANSWER = "  A 'quote' & a line\n\u4e8c.  "
THOUGHT = "  Why?\nHere. "


def marks_of_thought(template, prompt, *, level=None):
    """For a strength, accept only a single opening at the end of the prompt."""
    if opened := re.search(OPENING + (r"|\[THINK\]" if level else r"\n?$"), prompt):
        if level and prompt[opened.end():].strip():
            raise Unusable(f"At {level} the prompt has a closed thought or text after an opening mark.")
        start = prompt[opened.start():] if level else opened[0]
        return start, f"</{opened[1]}>" if opened[1] else "[/THINK]"
    if level:
        return None
    if "[THINK]" in prompt:  # Ministral Reasoning: the system message tells the model to use these
        return "[THINK]", "[/THINK]"
    return ("<think>", "</think>") if "<think>" in template else None


def find(chat, user, names):
    """Use complete turns first. A mention of <think> says little about an assistant turn."""
    default = chat.stable_header(lambda date: infer(chat.prompt, user, date))
    if default:
        return Named(chat, user, names, default)


def setting(context):
    return context.get("enable_thinking"), context.get("reasoning_effort")


class Named:
    """One file can use only one pair of headers across all modes."""

    def __init__(self, chat, user, names, default):
        self.default = default
        self.notes = []
        efforts = EFFORTS if "reasoning_effort" in names else ({},)
        self.switch = chat.can_think or any(changes_turn(chat, user, effort) for effort in efforts)
        modes = SWITCHES if self.switch else ({},)
        self.contexts = tuple(mode | effort for mode in modes for effort in efforts)
        self.answers = {}
        pairs = {(None, None): default}
        for context in self.contexts:
            key = setting(context)
            if context:
                pairs[key] = chat.stable_header(lambda date: infer(chat.prompt, user, date | context))
            # A mode without thoughts or a turn with tools can have a different history prefix.
            for extra in ({}, {"tools": [TOOL]}) if "tools" in chat.author else ({},):
                header = chat.stable_header(lambda date: history_header(chat, user, date | context | extra))
                if header is not None:
                    self.answers[key, bool(extra)] = header
        self.thinks_unasked = pairs.get((True, None)) == default
        coverage = {}
        for effort in efforts:
            same = tuple(mode.get("enable_thinking") for mode in modes
                         if pairs[setting(mode | effort)] == default or opens_the_answer(chat, user, mode | effort, default))
            if len(same) != len(modes):
                coverage.setdefault(same, []).append(effort.get("reasoning_effort", "default"))
        for same, levels in coverage.items():
            where = " for reasoning_effort " + ", ".join(levels) if len(efforts) > 1 else ""
            states = ["the default" if mode is None else "enable_thinking=" + str(mode).lower() for mode in same]
            if states:
                self.notes.append(f"The file separates the reply headers{where} only with {' or '.join(states)}.")
            else:
                self.notes.append(f"The reply headers{where} differ from those in the file.")
        for name in other_channels(chat, user, self.contexts, default):
            self.notes.append(f"Text in the {name!r} channel stays visible with its header, and the answer follows directly behind it.")

    def answer_header(self, context):
        return self.answers.get((setting(context), bool(context.get("tools"))), self.default[1][0])


def opens_the_answer(chat, user, context, default):
    """Whether the prompt ends with the header of the answer. The reply then has none."""
    header = chat.stable_header(lambda date: chat.prompt([user], **date | context))
    return header is not None and header.endswith(default[1][0])


def unknown_header(chat, user, context):
    """What a template writes between the opening of the assistant's turn and the answer, where it holds a tag that is no mark of a thought."""
    question = chat.prompt([user], add_generation_prompt=False, **context)
    role = chat.prompt([user], **context).removeprefix(question)
    turn, answer, _ = chat.prompt([user, dict(role="assistant", content="raven")], add_generation_prompt=False, **context).removeprefix(question).partition("raven")
    if not role or not answer:
        return ""
    header = turn[len(commonprefix((role, turn))):]
    for mark in chat.thought or ():
        header = header.replace(mark, "")
    return header.strip() if re.search(TAG, header) else ""


def history_header(chat, user, context):
    answer = dict(role="assistant", content=ANSWER)
    begun = chat.prompt([user], **context)
    continued = chat.prompt([user, answer, user], add_generation_prompt=False, **context)
    if continued.startswith(begun) and ANSWER in continued[len(begun):]:
        return continued[len(begun):].partition(ANSWER)[0]


def changes_turn(chat, user, effort):
    """A switch may affect only a completed assistant turn."""
    answer = dict(role="assistant", content=ANSWER)
    talks = [[user], [user, answer], [user, answer, user]]
    talks.extend([user, answer | {field: THOUGHT}] for field in FIELDS)
    for talk in talks:
        try:
            on, off = (chat.prompt(talk, add_generation_prompt=len(talk) == 1, **mode, **effort) for mode in SWITCHES[1:])
        except TemplateError:
            continue
        if on != off:
            return True
    return False


def other_channels(chat, user, contexts, default):
    """Read only the assistant's output, including tool headers with constraints before the body."""
    (thought, _), (final, _) = default
    opening, body = HEADER.fullmatch(thought).groups()
    pattern = re.compile(re.escape(opening) + r"([\w.-]+)(?:\s+.*?)?" + re.escape(body))
    known = {pattern.fullmatch(header)[1] for header in (thought, final)}
    names = set()
    answer = dict(role="assistant", content=ANSWER)
    for context in contexts:
        for message, extra in ((answer, {}), (answer, {"tools": [TOOL]}), (call(FIRST), {"tools": [TOOL]})):
            given = context | extra | {"add_generation_prompt": False}
            try:
                before = chat.prompt([user], **given)
            except TemplateError:
                continue
            for field in ({}, *({key: THOUGHT} for key in FIELDS)):
                try:
                    turn = chat.prompt([user, message | field], **given)
                except TemplateError:
                    continue
                if turn.startswith(before):
                    names.update(pattern.findall(turn[len(before):]))
    return sorted(names - known)


def infer(prompt, user, context):
    """Compare both forms after the same generation prompt, including the next turn."""
    def completed(*messages):
        return prompt([user, *messages], add_generation_prompt=False, **context)

    question = completed()
    begun = prompt([user], **context)
    if not begun.startswith(question) or not (role := begun[len(question):]):
        return None
    answer = dict(role="assistant", content=ANSWER)
    direct = completed(answer)
    if not direct.startswith(begun):
        return None
    before, _, stop = direct[len(begun):].partition(ANSWER)
    final = before.rpartition(role)[2]
    header = HEADER.fullmatch(final)
    if not header or not re.fullmatch(TAG, stop):
        return None

    found = None
    for field in FIELDS:
        try:
            whole = completed(answer | {field: THOUGHT})
        except TemplateError:
            continue
        if whole == direct:
            continue
        first, _, rest = whole[len(begun):].partition(THOUGHT)
        start = first.rpartition(role)[2]
        opening = HEADER.fullmatch(start)
        end, separator, after = rest.partition(role)
        if not whole.startswith(begun) or not separator or not after.endswith(final + ANSWER + stop):
            return None
        if not opening or opening.groups() != header.groups() or start == final or not re.fullmatch(TAG, end):
            return None
        middle = after.removesuffix(ANSWER + stop)

        # Other complete channels can stand before either payload.
        def extras(prefix, last):
            pieces = prefix.split(end + role)
            if pieces[-1] != last:
                return False
            for piece in pieces[:-1]:
                extra = HEADER.match(piece)
                if not extra or extra.groups() != header.groups() or extra[0] in (start, final):
                    return False
            return True

        if not extras(before, final) or not extras(first, start) or not extras(middle, final):
            return None
        if end == stop or end in start or end in final or start in role or final in role:
            return None
        marks = (start, end + role), (final, end)
        if found and marks != found:
            return None
        found = marks

        # Reject fixed, trimmed, duplicated or conditional payloads. The earlier
        # answer must use the same closing mark as the analysis turn.
        for text, thought in ((ANSWER, THOUGHT), ("Yes", "Perhaps")):
            plain = dict(role="assistant", content=text)
            said = plain | {field: thought}
            if completed(plain) != begun + before + text + stop:
                return None
            if completed(said) != begun + first + thought + end + role + middle + text + stop:
                return None
            continued = completed(plain, user)
            earlier, _, tail = continued[len(begun):].partition(text)
            if not continued.startswith(begun) or not extras(earlier, final) or not tail.startswith(end) or completed(said, user) != continued:
                return None
    return found


def unwrap(text, marks):
    """Keep text outside wrappers and accept an open final segment at the stop token."""
    start, end = marks
    visible = []
    while text:
        before, _, body = text.partition(start)
        inside, _, text = body.partition(end)
        visible.extend((before, inside))
    return "".join(visible)


def stored_prompt_end(meta):
    return next((c.start for c in meta.channels if c.channel_name == "prompt_end" and c.start and not c.end and not c.is_reasoning_channel), None)


def stored_marks(meta):
    text = meta.text_content_config
    for channel in meta.channels:
        if channel.channel_name == "thought" and text.start and text.end:
            return (channel.start, channel.end), (text.start, text.end)
    return None


def begins_a_header(path, text):
    """Whether a reply that was cut at its limit shows the beginning of a header of this file: the runtime gives out what it could not match."""
    from .check_text import LlmMetadata
    from .container import Container

    container, text = Container(path), text.strip()
    marks = next((stored_marks(LlmMetadata.FromString(bytes(container.data(s)))) for s in container.sections if s.kind == "LlmMetadataProto"), None)
    return bool(text and marks) and any(mark.strip().startswith(text) for pair in marks for mark in pair)


DEFAULT = "Ask uses the template default. An application can pass reasoning_effort in extra context."


def ask_mode(think, named, switch):
    if not named or switch:
        return bool(think)
    if think is not None:
        raise Unusable("This template has no enable_thinking switch. Omit --think. " + DEFAULT)
    return None


def thinking_options(lm, think):
    if think is None:
        return {}
    return dict(extra_context={"enable_thinking": think}, thinking_config=lm.ThinkingConfig(enable_thinking=think))


def distinct(marks, sources):
    seen = {}
    for label, mark, source in zip(("thought start", "thought end", "answer start", "answer end"), marks, sources):
        name = f"{label} {source!r}"
        if mark in seen:
            raise Unusable(f"The {seen[mark]} and {name} both decode to {mark!r}.")
        seen[mark] = name


def decoded_marks(chat, round_trip):
    """Cut the marks out of complete decoded replies. A decoder may treat the first word specially."""
    (start, end), content = chat.prompt_marks
    if content and end == content[1] and chat.multipart:
        # Inkling repeats literal headers and uses the same close for both parts.
        final = content[0]
        probes = (start, final, end, (start + "raven" + end + final + "cedar" + end) * 2 + chat.answer_end)
        if tuple(round_trip(probes)) != probes:
            chat.mark_warning = "The tokenizer changes the reply markers or text, so thoughts and answers appear together in the reply."
            chat.thought = chat.text_content = None
            return None
        return chat.prompt_marks
    samples = (("raven", "cedar"), ("violet", "maple"))
    probes = []
    for thought, answer in samples:
        if chat.text_content:
            final, close = content
            direct = final + answer
            probes.extend((start + thought + end + direct + chat.answer_end, direct + chat.answer_end, direct + close))
        else:
            probes.append(start + thought + end + answer + chat.answer_end)
    replies = iter(round_trip(tuple(probes)))

    def cut(thought, answer):
        whole = next(replies)
        if whole.count(thought) != 1 or whole.count(answer) != 1:
            return None
        opening, _, rest = whole.partition(thought)
        middle, _, tail = rest.partition(answer)
        if not opening or not middle or answer not in rest:
            return None
        if not chat.text_content:
            # The runtime also looks for an open thought in the literal prompt.
            if opening.startswith(start) and not opening[len(start):].strip():
                opening = start
            # With a space behind the mark, the runtime would miss a thought that a line end follows.
            return (opening, end if middle.strip() == end else middle), None
        direct, earlier = next(replies), next(replies)
        final, _, stop = direct.partition(answer)
        if not final or stop != tail or not middle.endswith(final) or not earlier.startswith(final + answer):
            return None
        closing = middle.removesuffix(final)
        close = earlier.removeprefix(final + answer)
        # A generated thought may omit the tokenizer's leading space.
        # The answer needs its space to preserve the next prompt's tokens.
        sources = start, end, *content
        distinct((opening, closing, final, close), sources)
        if opening != opening.rstrip():
            opening = opening.rstrip()
            distinct((opening, closing, final, close), sources)
        if not opening or not close or not closing.startswith(close):
            return None
        return (opening, closing), (final, close)

    found = cut(*samples[0])
    if found and found == cut(*samples[1]):
        if not content and found[0] != (start, end):
            # One pair in metadata must also recognize a thought opened by the prompt.
            opened, closed = found[0]
            for *_, prompt in chat.cases():
                if (prompt.rfind(start) > prompt.rfind(end)) != (prompt.rfind(opened) > prompt.rfind(closed)):
                    chat.mark_warning = f"The decoded thought marks {found[0]!r} conflict with the prompt. Thoughts may be visible."
                    return chat.prompt_marks
        return found
    if chat.text_content:
        raise Unusable("The tokenizer does not preserve the named reply headers and their contents consistently.")
    chat.mark_warning = f"The tokenizer could not preserve the test reply with {start!r} and {end!r}. Thoughts may be visible."
    return chat.prompt_marks

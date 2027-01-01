"""Find a generation-only thought by comparing turns, including the next question."""
from copy import copy
from itertools import product

from .chat_template import AGAIN, ANSWER, ASSISTANT, OFF, SWITCHES, SYSTEM, USER
from .errors import Refused, TemplateError
from .forms import version
from .template_render import parts, render
from .template_wrappers import keep_media
from .thought_rewind import empty_thought, output_loop, prefix, without_thoughts
from .tool_calls import FIRST, NAME as TOOL_NAME, RESULT, TOOL, call

NAME = "prompt_end"
MIN_RUNTIME = "0.21.0"
COST = ("Keep channel filtering on. LiteRT-LM reads affected turns twice, including any media. "
        "Finished replies include an empty prompt_end channel. Use --past prompt for long inputs or older runtimes.")


def assistant_header(suffix, marks):
    """The complete assistant header must distinguish the two starts, even in a stream."""
    block = empty_thought(suffix, marks)
    if not block:
        return None
    header = suffix.removesuffix(block)
    start, end = marks
    if not header.strip() or start.rstrip("\n") in header or end in header or start.startswith(header):
        return None
    return header


def endings(chat, date):
    """One literal start for every turn that needs it. Never take letters from the user's message."""
    found = set()
    for extra, system, mode in product(({}, {"tools": [TOOL]}) if "tools" in chat.author else ({},), ([], [SYSTEM]), SWITCHES):
        given = date | extra | mode
        for n in range(3):
            talk = [*system, *([USER, ASSISTANT] * n), AGAIN if n else USER]
            try:
                prompt = chat.expected(talk, **given)
            except TemplateError:
                continue
            base = chat.expected(talk, add_generation_prompt=False, **given)
            if not prompt.startswith(base):
                return None
            suffix = prompt[len(base):]
            header = assistant_header(suffix, chat.thought)
            if not header:
                if empty_thought(suffix, chat.thought):
                    return None
                continue
            done = chat.expected([*talk, ASSISTANT], add_generation_prompt=False, **given)
            later = chat.expected([*talk, ASSISTANT, AGAIN], **given)
            kept = prompt + ANSWER + chat.answer_end
            clean = base + header + ANSWER + chat.answer_end
            if later.startswith(kept) and done == kept:
                continue
            if done not in (kept, clean) or not later.startswith(clean):
                return None
            if mode.get("enable_thinking") and chat.expected(talk, **(given | OFF)) != prompt:
                return None
            found.add(suffix)
    return found.pop() if len(found) == 1 else None


def turn_switch(body):
    """Use the switch of the answer in a loop that consults it again."""
    loop = output_loop(body)
    if not loop:
        return body
    start, stop, item = loop
    if "enable_thinking" not in body[start:stop]:
        return body
    switch = """{%- if ITEM.role == 'assistant' and ITEM.channels -%}
    {%- if 'prompt_end' in ITEM.channels -%}{%- set enable_thinking = false -%}
    {%- elif 'thought' in ITEM.channels -%}{%- set enable_thinking = true -%}{%- endif -%}
{%- endif %}"""
    return body[:start] + switch.replace("ITEM", item) + body[start:]


def writes(chat, talk, ask, context):
    return render(chat.template, parts(talk), add_generation_prompt=ask, **context)


def plain_replies(chat):
    """Include the empty channel in the checks with the released runtime."""
    for what, talk, given, prompt in chat.cases(every=True) + chat.tool_cases(every=True):
        if prompt.endswith(chat.prompt_end) and not isinstance(talk[-1].get("content"), list):
            answer = ASSISTANT | {"channels": {NAME: ""}}
            end = chat.answer_end.removesuffix(getattr(chat, "behind_mark", ""))
            yield what, talk, answer, AGAIN, given, ANSWER + end


def check_turn(chat, history, question, answer, given):
    """Return the recorded reply only if the refill and every next mode agree."""
    talk = [*history, question]
    old = writes(chat, history, False, given) if history and history[-1]["role"] == "assistant" else ""
    prompt = writes(chat, talk, True, given)
    saved = prefix(old, prompt, chat.thought, chat.prompt_end)
    if saved is None:
        return None
    if prompt.endswith(chat.prompt_end):
        base = writes(chat, talk, False, given)
        if saved != old or prompt != base + chat.prompt_end:
            return None
        answer = answer | {"channels": {NAME: ""}}
        if "tool_calls" not in answer:
            header = assistant_header(chat.prompt_end, chat.thought)
            unexpected = {"reasoning_content": "Why?", "channels": {NAME: "", "thought": "Why?"}}
            for reply in (answer, answer | unexpected, answer | {"content": "yes"}, answer | {"content": ""}):
                wanted = base + header + reply["content"] + chat.answer_end
                if writes(chat, talk + [reply], False, given) != wanted:
                    return None
    elif saved == old:
        answer = answer | {"reasoning_content": "Why?", "channels": {"thought": "Why?"}}
    talk.append(answer)
    done = writes(chat, talk, False, given)
    follow = RESULT if "tool_calls" in answer else AGAIN
    if not done.startswith(saved) or (TOOL_NAME if follow is RESULT else ANSWER) not in done[len(saved):]:
        return None
    for mode in SWITCHES:
        changed = {k: v for k, v in given.items() if k != "enable_thinking"} | mode
        if writes(chat, talk, False, changed) != done or not writes(chat, talk + [follow], True, changed).startswith(done):
            return None
    return answer


def compatible(chat):
    options = ({}, {"tools": [TOOL]}) if "tools" in chat.author else ({},)
    for extra, system, mode in product(options, ([], [SYSTEM]), SWITCHES):
        given = extra | mode
        if chat.refuses([*system, USER], **given):
            continue
        if not check_turn(chat, system, USER, ASSISTANT, given):
            return False
        if extra and chat.calls:
            called = check_turn(chat, system, USER, call(FIRST), given)
            if not called or not check_turn(chat, [*system, USER, called], RESULT, ASSISTANT, given):
                return False
    return True


def author_past(original):
    """Keep the old template and settings together if any check fails."""
    if original.named or original.other_switch or "channels" in original.author or "is_appending_to_prefill" in original.author:
        return None
    chat = copy(original)
    try:
        if not chat.thought:
            if not chat.expected([USER], **OFF).rstrip().endswith("<|channel>thought\n<channel|>"):
                return None
            chat.thought = "<|channel>thought\n", "<channel|>"
        chat.prompt_end = chat.stable_header(lambda date: endings(chat, date))
        if not chat.prompt_end:
            return None
        if chat.repair:
            chat.template = without_thoughts(*chat.repair, replay=True)
        if not chat.as_parts and ("image" in chat.author or "audio" in chat.author):
            chat.template = keep_media(chat.template)
        chat.template = turn_switch(chat.template)
        # With prefill_preface_on_init, a first refill subtracts the empty
        # history even when the runtime skipped an empty preface at startup.
        try:
            writes(chat, [], False, {})
        except TemplateError:
            chat.template = "{% if messages or add_generation_prompt or tools %}" + chat.template + "{% endif %}"
        if (chat.direct_stop() or chat.stops_when_read_again() or chat.stops_where(chat.contexts)
                or chat.first_stop(plain_replies(chat)) or chat.second_question_fails()
                or chat.difference() or chat.difference(chat.tool_cases()) or not compatible(chat)):
            return None
    except (TemplateError, ValueError, LookupError, ArithmeticError):
        return None
    return chat.template, chat.prompt_end, chat.thought


def add_channel(meta, start):
    if not start or (meta.supports_thinking and not meta.channels):
        raise Refused("The file needs a separate start for the prompt and a first channel for thoughts.")
    for channel in meta.channels:
        if (channel.channel_name != "thought" or not channel.start or not channel.end
                or start.startswith(channel.start) or channel.start.startswith(start)
                or start.rfind(channel.start) > start.rfind(channel.end)):
            raise Refused("The thought marks conflict with the end of the prompt. Use --past prompt.")
    meta.channels.add(channel_name=NAME, start=start, end="", is_reasoning_channel=False)
    if version(meta.min_runtime_version or "0") < version(MIN_RUNTIME):
        meta.min_runtime_version = MIN_RUNTIME

"""Repair selected thought histories for the runtime's prefix checks.

A completed answer must keep the prompt prefix. If this turn opened a thought,
the prefix ends just before this turn. The next input must keep the completed
answer. Some authors remove thought delimiters when the next question arrives.
"""
import json
import re

STOPS = "found incompatible prefixes or a missing answer in the thought check for {}."
MARK = "~!~empty thought~!~"
THOUGHT = "(message.reasoning_content or (message.channels and 'thought' in message.channels))"


def condition(ways):
    """Use the actual switch settings found with and without tools."""
    def switches(group):
        tests = ("enable_thinking is undefined", "enable_thinking is true", "enable_thinking is false")
        return "true" if len(group) == 3 else " or ".join(tests[i] for i in sorted(group)) or "false"

    bare, tools = map(switches, ways)
    if bare == tools:
        return bare
    return f"((tools and ({tools})) or (not tools and ({bare})))"


def output_loop(body):
    """The last complete loop over messages or a slice of them. Leave unfamiliar structures alone."""
    stack, found = [], None
    for tag in re.finditer(r"\{%-?\s*(for|endfor)\b.*?%\}", body, re.S):
        if tag[1] == "for":
            stack.append(tag)
        elif stack:
            start = stack.pop()
            match = re.fullmatch(r"\{%-?\s*for\s+(\w+)\s+in\s+(?:messages|rest|loop_messages)\s*(?:\[[^\]]+\]|\|\s*list)?\s*-?%\}", start[0])
            if match:
                found = start.end(), tag.start(), match[1]
    return found


ANSWER_MODE = """{%- if fast_answer.role == 'assistant' -%}
    {%- if fast_answer.enable_thinking is defined -%}{%- set enable_thinking = fast_answer.enable_thinking -%}
    {%- elif fast_answer.channels and 'prompt_end' in fast_answer.channels -%}{%- set enable_thinking = false -%}
    {%- elif fast_answer.channels and 'thought' in fast_answer.channels -%}{%- set enable_thinking = true -%}{%- endif -%}
{%- endif %}"""


def earlier_answers(template):
    """Use the author's history branch from the first completion, including calls awaiting a result."""
    if not (loop := output_loop(template)):
        return None
    left, right, _ = loop
    body = template[left:right]
    # Leave the scan for the last question and any explicit preservation switch intact.
    rule = r"(\{%-?\s*(?:if\s+|set\s+keep_thinking\s*=\s*(?:preserve_thinking\s+or\s+)?))loop\.index0\s*>\s*\w+\.last_(?:query|user)_index\b"
    changed, count = re.subn(rule, r"\1false", body)
    if count == 1 and "<think>" in body and "</think>" in body:
        return template[:left] + changed + template[right:]


def replay_answers(template, *, prefill=True):
    """Let the author write the prefill on every direct reply, including its own exceptions."""
    if not (loop := output_loop(template)):
        return None
    left, right, name = loop
    body = template[left:right]
    mode = re.search(r"\{%-? set thinking_on = [^%]+%\}", template[:left])
    switch = ANSWER_MODE + (mode[0] if mode else "")
    # Only the last-answer thought may depend on the mode or the last turn.
    thought = (r"""\{%-?\s*if [^%]*loop\.last[^%]*%\}\s*(?:\{\{-?\s*['"])?<think>"""
               r"""[^%]*?</think>(?:(?:\\n)*['"]\s*-?\}\})?\s*\{%-?\s*endif\b""")
    rest, count = re.subn(thought, "", body)
    if count != (2 if mode else 1) or re.search(r"loop\s*\.\s*last|enable_thinking|thinking_on", rest):
        return None
    if prefill:
        direct = "not thinking_on" if mode else "enable_thinking is false"
        body = body.replace("loop.last", f"((loop.last and add_generation_prompt) or {direct})")
    else:
        # In a comparison, switch to the next answer's mode only after writing its history.
        end = template.index("%}", right) + 2
        template = template[:end] + switch + template[end:]
    body = body.replace("if keep_thinking and thinking_on",
                        "if keep_thinking and thinking_on and (preserve_thinking or _has_cfm or (loop.last and add_generation_prompt))")
    return template[:left] + switch.replace("fast_answer", name) + body + template[right:]


def without_thoughts(front, body, ways, marks=None, always=False, repair_if="true", *, replay=False):
    """Clear reasoning in the content pass. Where needed, restore an empty thought at the start of the author's rendered turn."""
    turns = "{%- for message in messages -%}\n"
    if turns not in front:
        return None
    setup = "" if replay and always else "{%- set fast_direct = " + condition(ways) + " -%}\n"
    setup += "{%- set fast = namespace(turn=0, seen=[]) -%}\n"
    keep = """{%- if message.role == 'user' -%}
        {%- set fast.turn = fast.turn + 1 -%}
    {%- elif message.role == 'assistant' and ACTIVE and THOUGHT -%}
        {%- set fast.seen = fast.seen + [fast.turn] -%}
        {%- set message = dict(message, reasoning_content='', fast_thought=true) -%}
    {%- endif -%}
    """
    active, thought = "true" if always else "fast_direct", THOUGHT
    if replay:
        # A later switch must not put back a thought taken out on this turn.
        if not always:
            active = "('prompt_end' in message.channels if message.channels else fast_direct)"
        if marks and marks[2]:
            thought = "(" + THOUGHT + " or (message.channels and 'prompt_end' in message.channels))"
    if repair_if != "true":
        active += " and (" + repair_if + ")"
    keep = keep.replace("ACTIVE", active).replace("THOUGHT", thought)
    front = setup + front.replace(turns, turns + "    " + keep, 1)  # before other lines empty the thought
    if not marks or (replay and not marks[2]):
        return front + body
    # A tool result can still need the empty thought in front of the call.
    when = "ITEM.fast_thought and ITEM.tool_calls" if replay else "ITEM.fast_thought and (fast_direct or ITEM.tool_calls)"
    if marks[2]:
        when += " or (ITEM.tool_calls and fast.turn in fast.seen)"
    return with_empty_thought(body, marks, when, front=front)


def with_empty_thought(body, marks, when, *, front=""):
    """Keep the prompt's empty thought on the corresponding assistant turns."""
    loop = output_loop(body)
    if not loop:
        return None
    left, right, name = loop
    header, empty, _ = marks
    # Capture just this message. A quoted header in content or a function argument cannot move its start.
    before = "{%- set fast_piece %}"
    active = "ITEM.role == 'assistant' and (" + when + ")"
    if front:
        front += "{%- set fast.turn = 0 -%}"
        before = "{%- if ITEM.role == 'user' -%}{%- set fast.turn = fast.turn + 1 -%}{%- endif -%}\n" + before
        active = "fast.seen and " + active
    after = """{% endset -%}
{%- if ACTIVE
       and fast_piece.startswith(HEADER) and not fast_piece.startswith(FULL) -%}
    {{- FULL + fast_piece[SIZE:] -}}
{%- else -%}{{- fast_piece -}}{%- endif -%}"""
    after = after.replace("ACTIVE", active).replace("SIZE", str(len(header)))
    after = after.replace("HEADER", json.dumps(header, ensure_ascii=False)).replace("FULL", json.dumps(header + empty, ensure_ascii=False))
    inside = before.replace("ITEM", name) + body[left:right] + after.replace("ITEM", name)
    return front + body[:left] + inside + body[right:]


def empty_thought(prompt, marks):
    """The empty thought and its white space at the end of a prompt that asks for an answer without thoughts, or None."""
    start, end = marks
    _, opened, rest = prompt.rpartition(start.rstrip("\n"))
    thought, closed, after = rest.partition(end)
    return opened + rest if opened and closed and not thought.strip() and not after.strip() else None


def prefix(earlier, begun, marks, prompt_end=None):
    if not begun.startswith(earlier):
        return None
    turn = begun[len(earlier):]
    # GetOpenChannelName searches the entire new text. With an empty end,
    # even a quoted start leaves a channel open until generation begins.
    if prompt_end and prompt_end in turn:
        return earlier
    return earlier if turn.rfind(marks[0]) > turn.rfind(marks[1]) else begun


def rewind_failure(cases, marks, write, error_type, prompt_end=None):
    """Predict the first incompatible prefix, missing probe or rendering error."""
    for what, messages, answer, follow, context, shown in cases:
        history, earlier = [*messages, answer], messages[:-1]
        try:
            old = write(earlier, False, context) if any(m["role"] != "system" for m in earlier) else ""
            prompt = write(messages, True, context)
            begun = prefix(old, prompt, marks, prompt_end)
            completed = write(history, False, context)
            if begun is None or not completed.startswith(begun) or shown not in completed[len(begun):]:
                return f"{what}, when the answer is read again"
            if "prompt_end" in answer.get("channels", {}):
                if not prompt_end or not prompt[len(old):].endswith(prompt_end):
                    return f"{what}, when the prompt should open prompt_end"
                block = empty_thought(prompt_end, marks)
                if not block or completed != prompt.removesuffix(block) + shown:
                    return f"{what}, when the empty thought should disappear"
            elif "channels" in answer and "tool_calls" not in answer and completed != begun + shown:
                return f"{what}, when the answer is read again"
            if not write([*history, follow], True, context).startswith(completed):
                return f"{what}, when the talk goes on"
        except error_type:
            return f"{what}, when the template writes an answer with a thought"
    return None


def outcome(stop, again, excluded, short):
    """Report rendering failures separately from histories left out."""
    if not (again or excluded or stop):
        return ""
    if stop:
        text = stop if stop.startswith("Template error") else "The runtime " + STOPS.format(stop)
    else:
        text = f"Compatible prefixes in {len(again) - len(short)} attempted thought cases."
    if excluded:
        text += f" Local checks skipped {len(excluded)} histories, starting with {excluded[0]}."
    if short:
        text += f" For lack of room, {len(short)} histories were not asked, starting with {short[0]}."
    return text + " This check rendered prompts. No thought was generated or removed."

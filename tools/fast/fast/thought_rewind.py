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


def without_thoughts(front, body, ways, marks=None, always=False, repair_if="true"):
    """Clear reasoning in the content pass. Where needed, restore an empty thought at the start of the author's rendered turn."""
    turns = "{%- for message in messages -%}\n"
    if turns not in front:
        return None
    direct = condition(ways)
    setup = "{%- set fast_direct = " + direct + " -%}\n"
    setup += "{%- set fast = namespace(turn=0, seen=[]) -%}\n"
    keep = """{%- if message.role == 'user' -%}
        {%- set fast.turn = fast.turn + 1 -%}
    {%- elif message.role == 'assistant' and ACTIVE and THOUGHT -%}
        {%- set fast.seen = fast.seen + [fast.turn] -%}
        {%- set message = dict(message, reasoning_content='', fast_thought=true) -%}
    {%- endif -%}
    """
    keep = keep.replace("ACTIVE", "true" if always else "fast_direct").replace("THOUGHT", THOUGHT)
    if repair_if != "true":
        keep = keep.replace("and " + THOUGHT, "and (" + repair_if + ") and " + THOUGHT)
    front = setup + front.replace(turns, turns + "    " + keep, 1)  # before other lines empty the thought
    if not marks:
        return front + body
    loop = output_loop(body)
    if not loop:
        return None
    left, right, name = loop
    header, empty, every = marks
    # Capture just this message. A quoted header in content or a function argument cannot move its start.
    before = """{%- if ITEM.role == 'user' -%}{%- set fast.turn = fast.turn + 1 -%}{%- endif -%}
{%- set fast_piece %}"""
    after = """{% endset -%}
{%- if fast.seen and ITEM.role == 'assistant' and (WHEN)
       and fast_piece.startswith(HEADER) and not fast_piece.startswith(FULL) -%}
    {{- FULL + fast_piece[SIZE:] -}}
{%- else -%}{{- fast_piece -}}{%- endif -%}"""
    when = "ITEM.fast_thought and (fast_direct or ITEM.tool_calls)"
    if every:
        when += " or (ITEM.tool_calls and fast.turn in fast.seen)"
    after = after.replace("WHEN", when).replace("SIZE", str(len(header)))
    after = after.replace("HEADER", json.dumps(header, ensure_ascii=False)).replace("FULL", json.dumps(header + empty, ensure_ascii=False))
    inside = before.replace("ITEM", name) + body[left:right] + after.replace("ITEM", name)
    return front + "{%- set fast.turn = 0 -%}" + body[:left] + inside + body[right:]


def empty_thought(prompt, marks):
    """The empty thought and its white space at the end of a prompt that asks for an answer without thoughts, or None."""
    start, end = marks
    _, opened, rest = prompt.rpartition(start.rstrip("\n"))
    thought, closed, after = rest.partition(end)
    return opened + rest if opened and closed and not thought.strip() and not after.strip() else None


def prefix(earlier, begun, marks):
    if not begun.startswith(earlier):
        return None
    turn = begun[len(earlier):]
    return earlier if turn.rfind(marks[0]) > turn.rfind(marks[1]) else begun


def rewind_failure(cases, marks, write, error_type):
    """Predict the first incompatible prefix, missing probe or rendering error."""
    for what, messages, answer, follow, context, shown in cases:
        history, earlier = [*messages, answer], messages[:-1]
        try:
            old = write(earlier, False, context) if any(m["role"] != "system" for m in earlier) else ""
            begun = prefix(old, write(messages, True, context), marks)
            completed = write(history, False, context)
            if begun is None or not completed.startswith(begun) or shown not in completed[len(begun):]:
                return f"{what}, when the answer is read again"
            # A named final channel must refill just its header and the original answer.
            if "channels" in answer and "tool_calls" not in answer and completed != begun + shown:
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

"""Read every closing mark of a thought as the first one."""
import json
from copy import deepcopy

from . import line_ends, stop_list
from .errors import Unusable
from .message_text import FORM as MESSAGES

FORM = "tokenizer.thought_marks"
EFFORTS = "none", "minimal", "low", "medium", "high", "xhigh", "max"


def prompts(chat, template):
    """The marks actually opened by the prompt, including their white space."""
    from .chat_template import USER, TemplateError, compiled, marks_of_thought, parts

    if not chat.uses_effort:
        return {}
    render = compiled(template).render
    found = {}
    contexts = {"default": {}, **{e: dict(reasoning_effort=e) for e in EFFORTS}, "off": dict(enable_thinking=False)}
    for mode in ({}, {"enable_thinking": True}):
        marks = {}
        for level, context in contexts.items():
            try:
                text = render(messages=parts([USER]), add_generation_prompt=True, **(mode | context))
            except TemplateError:  # The author refuses this strength.
                continue
            marks[level] = marks_of_thought("", text.rpartition(USER["content"])[2], level=level)
        if mode:
            marks.pop("off", None)
        if len(set(marks.values())) <= 1:
            continue
        for level in ("none", "off"):
            if (pair := marks.pop(level, None)) and pair != chat.thought:
                raise Unusable("A prompt with thinking off would open a new channel.")
        for level, pair in marks.items():
            if pair and found.get(level) not in (None, pair):
                level += " with thinking on"
            if pair or level not in found:
                found[level] = pair
    return found


def change(template, tokenizer, meta=None, chat=None):
    """Return the checked tokenizer and a note. Leave both sections alone on any failure."""
    if "reasoning_effort" not in template:
        return None, None
    try:
        from .chat_template import complete_turns
        from .check_template import reply_texts
        from .metadata import LlmMetadata, as_section

        chat = chat or complete_turns(template, {})
    except Exception:  # A broken template must not prevent a graph rewrite.
        return None, None
    if chat.named:
        return None, "The template uses named reply headers."
    try:
        levels = prompts(chat, template)
    except Unusable as why:
        return None, str(why)
    except Exception:
        return None, "The template failed while checking reasoning_effort."
    pairs = list(dict.fromkeys(pair for pair in levels.values() if pair))
    if len(pairs) < 2:
        return None, "Changing reasoning_effort does not select different thought marks."
    if not chat.thought or chat.thought not in pairs:
        return None, "The template has no clear first thought mark."
    if len(pairs) > 5:
        return None, "The template needs more than five thought channels."
    pairs.sort(key=lambda pair: pair != chat.thought)
    words = [opening.rstrip() for opening, _ in pairs]
    if len(set(words)) < len(words):
        return None, "The white space after a thought mark varies with the strength."
    if any(a in b for a in words for b in words if a != b):
        return None, "The opening marks of two thoughts overlap."
    where = "With reasoning_effort=" + ", ".join(level for level, pair in levels.items() if pair and pair != chat.thought) + ", "
    try:
        data = tokenizer()
        doc, ids = line_ends.unpack(data)
        for word, (_, close) in zip(words, pairs):
            if word not in ids or close not in ids:
                return None, where + "a thought mark is missing from the vocabulary."
            if any(close in token and close != token for token in ids):
                return None, where + "another token contains a closing mark."
        end = chat.thought[1]
        expected = LlmMetadata()
        for i, (start, _) in enumerate(pairs, 1):
            name = "thought" if i == 1 else f"thought_{i}"
            expected.channels.add(channel_name=name, start=start, end=end, is_reasoning_channel=True)
        owner = meta is not None and (not meta.supports_thinking or meta.HasField("text_content_config") or meta.channels != expected.channels[:1])
        if not owner:
            decoder = doc["decoder"]
            if line_ends.mend({"decoder": deepcopy(decoder)}, ids) in (line_ends.UNKNOWN, line_ends.BOUNDARIES):
                return None, where + "the decoder cannot safely change the closing marks."
            rest = decoder["decoders"] if decoder["type"] == "Sequence" else [decoder]
            steps = [dict(type="Replace", pattern={"String": close}, content=end) for _, close in pairs[1:]]
            doc["decoder"] = dict(type="Sequence", decoders=steps + rest)
            data = as_section(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode())
        rows = [(start, close) for start, _ in pairs for _, close in pairs]
        texts = reply_texts(max(256, len(ids)), data, tuple(s + "thought" + c + "answer" for s, c in rows))
        decoded = dict(zip(rows, texts, strict=True))
        if owner and meta.channels != expected.channels:
            def covered(start, close):
                return any(c.start and start.startswith(c.start) and (c.is_reasoning_channel or c.channel_name == "thought")
                           and decoded[start, close] == start + "thought" + c.end + "answer" for c in meta.channels)

            count = sum(not covered(*pair) for level, pair in levels.items() if pair and level != "default")
            who = "One strength of thinking shows its thought" if count == 1 else f"{count} strengths of thinking show their thought"
            note = who + " with the owner's channels." if count else ""
            if any(not covered(*row) for row in rows):
                note += " A different closing mark can hide the answer."
            return None, note.strip() or None
        if any(text != start + "thought" + end + "answer" for (start, _), text in decoded.items()):
            return None, where + "the decoder does not match the thought channels."
        if owner:
            return None, None
        if meta is None:
            chat.thought_channels = expected.channels
        else:
            meta.channels.extend(expected.channels[1:])
        return data, (f"Separate thoughts from answers at {len(pairs)} strengths of thinking (--form {FORM}). "
                      f"The decoder writes {end} even for other closing marks quoted in an answer.")
    except Exception:
        return None, where + "the tokenizer check failed."


def matches(old, new, runtime="", *, lines=True):
    """Allow the two sections only together, with the usual optional repairs."""
    from .check_inplace import only_later
    from .oldest import notes_about_model

    try:
        (a,), (b,) = ([c.data(s) for s in c.sections if s.kind == stop_list.KIND] for c in (old, new))
        before, after = (notes_about_model(stop_list.KIND, data) for data in (a, b))
        if before.channels == after.channels:
            return False
        both = [stop_list.FORM] * (before.stop_tokens != after.stop_tokens) + [MESSAGES] * (before.jinja_prompt_template != after.jinja_prompt_template)
        plan = stop_list.StopList(old, only=(FORM, *both))
        if not plan.token or not (plan.packed == b or runtime and only_later(plan.packed, b, stop_list.KIND, runtime)):
            return False
        token, = (s for s in new.sections if "Tokenizer" in s.kind)
        data = new.data(token)
        return token.kind == line_ends.KIND and (line_ends.text_of(plan.tokenizer) == line_ends.text_of(data)
                                                or lines and line_ends.only_line_ends(plan.tokenizer, data))
    except Exception:
        return False

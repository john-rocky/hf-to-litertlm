"""Mend a chat template that loses the text of a message.

LiteRT-LM 0.18.0 and later hand over each message as a list of parts, [{"type": "text", "text": ...}]. Some templates only take a text. Then the
question is missing from the prompt without an error, or the runtime stops. The lines that `model` puts in front of such a template mend that."""
import importlib.util
import json
import re
from functools import lru_cache
from typing import NamedTuple

from .errors import Refusal, Refused, Unusable

FORM = "metadata.message_text"
HOW = f"To mend only the chat template, run uv run fast.py file OLD.litertlm NEW.litertlm --form {FORM}"
OTHER = "This tool cannot mend this template. Take the one of the original model with --form text.original --original MODEL"
NO_LIBRARY = "Install jinja2 to check whether the chat template keeps the text of every message (pip install -r requirements.txt)."
KEPT = "The chat template writes the text of every message."
WHY = "LiteRT-LM 0.18.0 and later hand over each message as a list of parts, and the chat template of this file takes a text, so "
LOSES, LISTS, STOPS = "loses", "writes", "stops with an error at"
MODES = {}, {"enable_thinking": False}
PRINTED = re.compile("""['"]type['"]: ?['"](image|audio|tool_response)['"]""")  # a whole part in a prompt, as a list in brackets


def talks():
    """(what may be lost, the talk, the messages whose text has to come back)"""
    from .chat_template import AGAIN, ASSISTANT, SYSTEM, USER

    yield "the question", [USER], [USER]
    yield "a system text", [SYSTEM, USER], [SYSTEM]
    yield "the earlier turns", [USER, ASSISTANT, AGAIN], [USER, ASSISTANT]


def written(template, messages, **context):
    from .chat_template import render

    return render(template, messages, add_generation_prompt=True, **context)


def lost(template):
    """What happens to a text that the template writes from plain messages and not from parts. A difference between the two template engines does not
    count: an error is one in the runtime too if it names the list or if the template raises it itself."""
    from .chat_template import TemplateError, parts

    found = {}
    for what, talk, asked in talks() if template else ():
        try:
            plain = written(template, talk)
        except TemplateError:
            continue
        texts = [m["content"] for m in asked if m["content"] in plain]
        try:
            given = written(template, parts(talk))
        except TemplateError as why:
            if texts and (isinstance(why, Refusal) or "list" in str(why)):
                found[what] = STOPS
            continue
        if any(text not in given for text in texts):
            found[what] = LOSES
        elif texts and "[{" in given and "[{" not in plain:
            found[what] = LISTS
    return found


def sentence(found):
    if found.get("the question") == STOPS:
        return WHY + "every question ends in an error."
    said = []
    for how in (LOSES, LISTS, STOPS):
        if names := [what for what, state in found.items() if state == how]:
            said.append(f"{how} {' and '.join(names)}" + " as a list in brackets" * (how == LISTS))
    return WHY + "it " + ", and ".join(said) + "."


class Mend(NamedTuple):
    """The new metadata, None where there is none, and what the template loses without it."""
    packed: bytes | None = None
    lost: dict = {}
    notice: str | None = None

    def report(self, taken):
        if not self.lost:
            return {"message_text_notice": self.notice} if self.notice else {}
        return {"message_text": {"form": FORM, "what": sentence(self.lost), "lost": self.lost, "mended": taken, "command": HOW if self.packed else OTHER}}


def other_parts():
    """(a talk with a part that is no text, the same talk without it or with another one, what else the template gets)"""
    from .chat_template import FIRST, RESULT, TOOL, USER, call, parts

    question, = parts([USER])
    for part in {"type": "image", "path": "/picture.png"}, {"type": "audio", "path": "/sound.wav"}:
        yield [question | {"content": [part, *question["content"]]}], [question], {}
    called, = parts([call(FIRST)])
    bare = {key: value for key, value in called.items() if key != "content"}
    for asked in called, bare:  # the runtime can leave out the empty text beside a call
        for answers in ('{"sky": "clear"}', '{"sky": "grey"}'), ("clear", "grey"):
            yield *([question, asked, *parts([RESULT | {"content": answer}])] for answer in answers), {"tools": [TOOL]}


def mended(template):
    """The template with the lines in front, or None unless it then writes from parts what it writes from plain text."""
    from .chat_template import FRONT, TemplateError, parts
    from .template_render import with_first_space

    def attempt(template, talk, **context):
        try:
            return written(template, talk, **context)
        except TemplateError:
            return None

    new = FRONT + with_first_space(template)
    for context in MODES:
        for talk, other, more in other_parts():
            # These lines leave out a picture and a sound, and write the answer of a tool as text. What the template wrote of them itself has to stay.
            shown = attempt(template, talk, **context, **more)
            if shown is None or PRINTED.search(shown) or shown == attempt(template, other, **context, **more):
                continue
            if attempt(new, talk, **context, **more) != shown:
                return None
        for _, talk, _ in talks():
            try:
                plain = written(template, talk, **context)
            except TemplateError:
                continue
            try:
                if written(new, parts(talk), **context) != plain:
                    return None
            except TemplateError:
                return None
    return new


@lru_cache(maxsize=2)
def runs(template, kind, tokenizer):
    """Whether the released runtime writes the same prompts as the local check. A model of one small layer stands in for the weights."""
    if importlib.util.find_spec("litert_lm") is None:
        return True
    from .chat_template import TemplateError
    from .check_original import in_own_process
    from .check_template import small_config, small_model
    from .metadata import LlmMetadata

    meta = LlmMetadata(max_num_tokens=512, jinja_prompt_template=template)
    meta.llm_model_type.generic_model.SetInParent()
    meta.stop_tokens.add().token_ids.ids.append(0)
    wanted = []
    for _, talk, _ in talks():
        try:
            wanted.append((talk, written(template, talk)))
        except TemplateError:
            pass
    sections = [("LlmMetadataProto", {}, meta.SerializeToString()), (kind, {}, tokenizer)]
    try:
        with small_model(None, small_config(256, 512), None, sections=sections) as path:
            found, error = in_own_process("fast.check_template", path, data=json.dumps({"prompts": [(talk, {}) for talk, _ in wanted]}))
    except (OSError, Refused, Unusable):  # no room for the small model
        return True
    # Where the runtime does not open the small model, the local check stands, as it does without a runtime.
    return found[0] == [text for _, text in wanted] if found else "apply template" not in error


def change(data, kind, tokenizer):
    """`tokenizer` gives the bytes of that section, which may have to be downloaded."""
    from .oldest import notes_about_model

    notes = notes_about_model("LlmMetadataProto", data)
    try:
        found = lost(notes.jinja_prompt_template)
    except ImportError:
        return Mend(notice=NO_LIBRARY)
    if not found:
        return Mend()
    new = mended(notes.jinja_prompt_template)
    if not new or not runs(new, kind, bytes(tokenizer())):
        return Mend(lost=found)
    notes.jinja_prompt_template = new
    return Mend(notes.SerializeToString(deterministic=True), found)


def fault(template):
    """What the template loses, as a sentence, or None."""
    found = lost(template)
    return sentence(found) if found else None


def way_out(path):
    """The command for a file with this fault, the same in `look`, `test` and the notes: only some templates can be mended."""
    from .container import Container
    from .stop_list import StopList

    return StopList(Container(path), only=FORM).message.report(False).get("message_text", {}).get("command", OTHER)


def of_file(path):
    from .container import Container
    from .oldest import notes_about_model

    container = Container(path)
    notes = [s for s in container.sections if s.kind == "LlmMetadataProto"]
    return fault(notes_about_model(notes[0].kind, container.data(notes[0])).jinja_prompt_template) if len(notes) == 1 else None


def copied(path):
    """A note for the commands that copy the settings of their input."""
    try:
        return (why := of_file(path)) and f"{why} {way_out(path)}"
    except (ImportError, OSError, Unusable):  # the work is done, and this is a note
        return None


def told(report):
    """The lines of the command `file`. It never copies such a template in silence, and writes nothing where the tool cannot mend it."""
    row = report.get("message_text")
    if notice := report.get("message_text_notice"):
        yield f"look at   {notice}"
    if not row:
        return
    if row["mended"]:
        yield f"template  {row['what']} The new file turns the parts into text first."
    elif row.get("command") == HOW:  # one other change was asked for by name
        yield f"look at   {row['what']} This form leaves that as it is. {HOW}"
    else:
        why = Refused(f"{row['what']} {OTHER}. Nothing was written.")
        why.front = ""
        raise why

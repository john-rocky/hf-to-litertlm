"""What the model reads before it answers."""
import hashlib
import re
from pathlib import Path

from .errors import Unusable
from .recall import CHATS

TOKENS, COPY_TOKENS, CHAT_TOKENS = 1024, 160, 80
BAD_CHAT = "Use a template that accepts alternating user and assistant messages and keeps the earlier turns."
AT_LEAST = 64
BAD_TEMPLATE = "Give --template a readable Jinja file that writes a question for this model."
MONTHS = "January February March April May June July August September October November December".split()


def template_of(path):
    if path is None:
        return None, None
    try:
        data = Path(path).read_bytes()
        template = data.decode("utf-8")
        if template.strip() and "\0" not in template:
            return template, hashlib.sha256(data).hexdigest()
    except (OSError, UnicodeError):
        pass
    raise Unusable(BAD_TEMPLATE)


def record(text, count):
    return {"prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "prompt_tokens": count}


def dated(day, text, question):
    year, month, number = re.split("-", day)
    days = {number, str(int(number))}
    months = {month, str(int(month))}
    name = MONTHS[int(month) - 1]
    names = name, name[:3]
    forms = {day}
    for d in days:
        for m in months:
            forms.update((f"{year}-{m}-{d}", f"{year}/{m}/{d}", f"{d}/{m}/{year}", f"{m}/{d}/{year}"))
        for name in names:
            forms.update((f"{d} {name} {year}", f"{name} {d}, {year}"))
    text = text.replace(question, " ") if question else text
    pattern = "|".join(re.escape(form).replace(r"\ ", r"\s+") for form in sorted(forms))
    return bool(re.search(rf"(?<!\w)(?:{pattern})(?!\w)", text, re.IGNORECASE | re.ASCII))


def limit_of(count, room, limit, name):
    left = room - count
    need = min(AT_LEAST, limit)
    if left < need:
        raise Unusable(f"Use a larger context or omit {name.split('-')[0]} because {name} has fewer than {need} free tokens.")
    return min(limit, left)


def allowance(row, tokens):
    if row["set"] == "long":
        return min(tokens or TOKENS, TOKENS)
    if row["set"] in CHATS:
        return tokens or CHAT_TOKENS
    return tokens or (COPY_TOKENS if row["set"] == "copies" else TOKENS)


def plan_of(settings, count, room):
    from .questions import copies, questions

    by_name = dict(settings["fixed"])
    if "copies" in settings["sets"]:
        by_name["copies"] = questions(["copies"], settings["first"], copies=copies(count, room))
    return [row for name in settings["sets"] for row in by_name[name]]


def for_replies(row):
    from .questions import kind_of

    fields = {key: row[key] for key in ("id", "set", "answer")}
    if kind := kind_of(row):
        fields["kind"] = kind
    return fields


def override_for(template, think):
    """Give an override the same form of user content on both paths."""
    from .chat_template import FRONT, TemplateError, needs_parts, with_first_space

    try:
        return template if needs_parts(template, {"enable_thinking": think}) else FRONT + with_first_space(template)
    except TemplateError:
        raise Unusable(BAD_TEMPLATE) from None


def messages(row):
    return row.get("messages") or [row["question"]]


def follow_up(row, turn, text, count, room, tokens):
    if row["messages"][turn] not in text:
        raise Unusable(f"The template dropped message {turn + 1} of {row['id']}. {BAD_CHAT}")
    return limit_of(count, room, allowance(row, tokens), f"{row['id']} message {turn + 1}")


def finish(replies):
    """Keep the plan for the first prompt and grade only the final answer."""
    last = replies[-1]
    if len(replies) == 1:
        return last
    return last | {"history": replies[:-1], "last_limit": last["limit"], "limit": replies[0]["limit"]}


def planned(row, text, prompt, room, tokens):
    if row["question"] not in text or not prompt["prompt_tokens"]:
        raise Unusable(f"The template may have changed or omitted {row['id']}. Use one that prints the question verbatim.")
    limit = limit_of(prompt["prompt_tokens"], room, allowance(row, tokens), row["id"])
    return for_replies(row) | prompt | {"limit": limit}

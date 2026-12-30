"""Which fields a saved reply has, and of which type. A line that fails here is not graded."""
import json
import re
from pathlib import Path

from .ask_engine import REPLY_COUNTS
from .errors import Unusable
from .questions import KINDS, kind_of
from .recall import CHATS, chats


def failed(row):
    return "error" in row or row.get("tokens", 0) is None


def positive(value):
    return type(value) is int and value > 0


def check_draft_fields(row, path):
    if not isinstance(row, dict):
        return
    for key in REPLY_COUNTS:
        if key in row and (type(row[key]) is not int or row[key] < 0):
            raise Unusable(f"The field {key} in {path} must be a nonnegative integer.")
    if row.get("drafts") is not None and type(row["drafts"]) is not bool:
        raise Unusable(f"The field drafts in {path} must be a boolean or null.")


def output_ok(row):
    return isinstance(row, dict) and (
        all(isinstance(row.get(k), str) for k in ("text", "thought"))
        and type(row.get("cut")) is bool
        and "tokens" in row and (row["tokens"] is None or type(row["tokens"]) is int and row["tokens"] >= 0)
        and all(k not in row or type(row[k]) is int and row[k] >= 0 for k in REPLY_COUNTS)
        and ("limit" not in row or positive(row["limit"]))
        and ("calls" not in row or isinstance(row["calls"], list) and all(isinstance(name, str) for name in row["calls"]))
        and ("error" not in row or isinstance(row["error"], str) and len(row["error"]) <= 200)
    )


def history_ok(row):
    if row["set"] not in CHATS:
        return "history" not in row and "last_limit" not in row
    if "history" not in row:
        return failed(row) and "last_limit" not in row
    history = row["history"]
    if not isinstance(history, list) or not history or not positive(row.get("last_limit")):
        return False
    if any(not output_ok(turn) or failed(turn) or "limit" not in turn for turn in history):
        return False
    chat = chats(row["set"]).get(row["id"])
    if not chat or row.get("limit") != history[0]["limit"]:
        return False
    last = len(chat["messages"]) - 1
    return len(history) == last or failed(row) and len(history) < last


def reply_line(line):
    """Check field types before grading the text again."""
    return output_ok(line) and (
        all(isinstance(line.get(k), str) for k in ("id", "set", "answer", "prompt_sha256"))
        and re.fullmatch(r"[0-9a-f]{64}", line["prompt_sha256"]) is not None
        and type(line.get("prompt_tokens")) is int and line["prompt_tokens"] >= 0
        and all(type(line.get(k)) is bool for k in ("right", "broken"))
        and "said" in line and (line["said"] is None or isinstance(line["said"], str))
        and ("starts" not in line or positive(line["starts"]))
        and ("end_day" not in line or isinstance(line["end_day"], str))
        and ("kind" not in line or line["kind"] in KINDS or line["set"] in CHATS and line["kind"] == kind_of(line))
        and history_ok(line)
    )


def is_replies(path):
    """Whether the first line names the replies format. Readings can be spread across lines."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return str(json.loads(stream.readline()).get("format")).startswith("replies ")
    except (ValueError, AttributeError, OSError):
        return False

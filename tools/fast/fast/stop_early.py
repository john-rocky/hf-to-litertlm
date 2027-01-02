"""Only stop for a loss that survives every possible completion.

Count every possible remaining win before applying the sign test and the limits in points.
"""
import json
from collections import Counter

from .beside import by_signs
from .questions import ARITHMETIC, effective_first, kind_of
from .right import CHANCE, COPY_ENOUGH, COPY_LOSS, ENOUGH, LOSS, _check, _complete, load, repeat_p
from .recall import CHATS
from .errors import Unusable

FIRST = "three digits"


def order(plan):
    """The places of the questions in the order of asking. Nothing else changes: `compare` pairs the replies by their names."""
    return sorted(range(len(plan)), key=lambda i: not (plan[i]["set"] in ARITHMETIC and kind_of(plan[i]) == FIRST))


def possible_win(row):
    return "right" not in row or not row["right"] and (row["set"] != "long" or _complete(row))


class Against:
    def __init__(self, path, sets, first, reference=None):
        about, rows = reference or load(path)
        if about["sets"] != list(sets) or effective_first(about) != effective_first(dict(sets=sets, first=first)):
            raise Unusable(f"Give --against the replies to the same sets and the same number of questions. {path} has others.")
        self.reference = about, rows
        self.missing, self.unanswered = set(), set()
        self.before = {row["id"]: row for row in rows}
        self.counts = Counter(row["set"] for row in rows)
        self.pool = {name: name.removesuffix("2") if name.removesuffix("2") in sets else name for name in sets
                     if name in (*ARITHMETIC, "problems", "copies", "long")}
        self.left, self.won, self.lost = (dict.fromkeys(self.pool.values(), 0) for _ in range(3))
        for row in rows:
            if name := self.pool.get(row["set"]):
                self.left[name] += possible_win(row)

    def check(self, header, plan):
        """Use compare's pairing rules. Later turns and unequal caps can still make a pair void."""
        details = dict(look_at=[], prompt_differences=0, prompt_token_differences=0, asked_first={})
        planned = [r | {"tokens": 0, "cut": False} for r in plan]
        fields, pairs = _check(self.reference, (header, planned), details)
        self.missing = {old["set"] for old, _ in pairs}
        if "copies" not in self.missing:
            self.pool.pop("copies", None)
        self.unanswered = self.missing - {old["set"] for old, _ in pairs if "right" in old and _complete(old)}
        if (fields or self.missing.intersection(CHATS)
                or any(old.get("limit", self.reference[0]["tokens"]) != new.get("limit", header["tokens"]) for old, new in pairs)):
            self.pool.clear()

    def sees(self, row, old=None):
        """An unknown reference answer counts as a possible win until both replies arrive."""
        waiting = bool(self.missing or self.unanswered)
        before = self.before.get(row["id"])
        reference = old or before
        answered = row["set"] != "long" or reference and _complete(reference) and _complete(row)
        if self.missing and answered and _complete(row):
            self.missing.discard(row["set"])
        if self.unanswered and old and _complete(old):
            self.unanswered.discard(old["set"])
        name = self.pool.get(row["set"])
        if name:
            self.left[name] -= possible_win(before)
            if answered:
                self.won[name] += row["right"] and not reference["right"]
                self.lost[name] += reference["right"] and not row["right"]
        if self.missing or self.unanswered:
            return None
        if waiting and self.pool:
            for group in self.left:
                if why := self.reason(group):
                    return why
            return None
        return self.reason(name) if name else None

    def reason(self, name):
        won, lost = self.won[name] + self.left[name], self.lost[name]
        if name == "long":
            if won < lost and repeat_p(lost, won) < CHANCE:
                return (f"NEW repeated itself on more long replies (only NEW {lost}, only reference {self.won[name]}). "
                        f"Even with {self.left[name]} more repeats only in the reference, compare would say BELOW.")
            return None
        n = self.counts[name]
        points = (name == "problems" and n >= ENOUGH and 100 * (lost - won) > LOSS * n
                  or name == "copies" and n >= COPY_ENOUGH and 100 * (lost - won) > COPY_LOSS * n)
        if points or won < lost and by_signs([1] * won + [-1] * lost) < CHANCE:
            return (f"NEW lost {lost} answers of the reference in the set {name}, and won {self.won[name]}. "
                    f"Even with {self.left[name]} more possible wins, compare would say BELOW.")


class Together:
    """The two orders meet at the word problems or long replies. Exchange only durable replies, including those from an earlier start."""
    def __init__(self, reader, writer, candidate):
        self.reader, self.writer, self.candidate = reader, writer, candidate
        self.sent = None
        self.watch = self.loss = None

    def send(self, value):
        data = memoryview(json.dumps(value).encode() + b"\n")
        while data:
            data = data[self.writer.write(data):]
        self.writer.flush()

    def receive(self):
        line = self.reader.readline()
        if not line.endswith(b"\n"):
            raise EOFError
        return json.loads(line)

    def begin(self, header, plan, rows):
        self.sent = next(i for i, row in enumerate(plan) if row["set"] in ("problems", "long"))
        if not self.candidate:
            self.send([header, rows[:self.sent], plan[self.sent:], len(rows)])
            return
        about, previous, rest, count = self.receive()
        pending = [r | {"tokens": 0, "cut": False} for r in rest]
        self.watch = Against(None, header["sets"], header["first"], (about, previous + pending))
        self.watch.check(header, plan)
        self.until = max(count, len(rows))
        for row in rows[:self.sent]:
            self.watch.sees(row)

    def problem(self, row):
        if not self.candidate:
            self.send(row)
            return self.receive()
        old = self.receive()
        if row["id"] != old["id"]:
            self.watch.pool.clear()
            self.loss = None
        self.loss = self.loss or self.watch.sees(row, old)
        # Keep an earlier start's longer prefix intact.
        why = self.loss if self.sent >= self.until else None
        self.send(why)
        return why

    def check(self, header, plan, rows):
        if not self.reader or not rows or rows[-1]["set"] not in ("problems", "long"):
            return None
        try:
            if self.sent is None:
                self.begin(header, plan, rows)
            while self.sent < len(rows):
                self.sent += 1
                if why := self.problem(rows[self.sent - 1]):
                    return why
        except (BrokenPipeError, EOFError):
            # The other child failed. A complete run can still be reused on retry.
            self.reader = None
        return None

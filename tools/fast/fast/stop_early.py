"""When `ask` can stop: the file has lost to a reference for certain, whatever it answers to the questions that are left.

`compare` calls a file BELOW when one wording of the calculations has more losses than wins and a two-sided sign test gives p < 0.05. Here every question
that the reference got wrong and that is still to come counts as a win in advance. When that does not help any more, no reply can. So no file stops that
`compare` would not have called BELOW. The calculations with three digits come first, because rounded files lose those first."""
from .beside import by_signs
from .questions import ARITHMETIC, kind_of
from .right import CHANCE, _check, _complete, load
from .recall import CHATS
from .errors import Unusable

FIRST = "three digits"


def order(plan):
    """The places of the questions in the order of asking. Nothing else changes: `compare` pairs the replies by their names."""
    return sorted(range(len(plan)), key=lambda i: not (plan[i]["set"] in ARITHMETIC and kind_of(plan[i]) == FIRST))


class Against:
    def __init__(self, path, sets, first):
        about, rows = load(path)
        if about["sets"] != list(sets) or about["first"] != first:
            raise Unusable(f"Give --against the replies to the same sets and the same number of questions. {path} has others.")
        self.reference = about, rows
        self.missing = set()
        self.path = str(path)
        self.right = {row["id"]: row["right"] for row in rows}
        self.pool = {name: name.removesuffix("2") if name.removesuffix("2") in sets else name for name in sets if name in ARITHMETIC}
        self.left, self.won, self.lost = (dict.fromkeys(self.pool.values(), 0) for _ in range(3))
        for row in rows:
            if name := self.pool.get(row["set"]):
                self.left[name] += not row["right"]

    def check(self, header, plan):
        """Use compare's pairing rules. Later turns and unequal caps can still make a pair void."""
        details = dict(look_at=[], prompt_differences=0, prompt_token_differences=0, asked_first={})
        planned = [r | {"tokens": 0, "cut": False} for r in plan]
        fields, pairs = _check(self.reference, (header, planned), details)
        self.missing = {old["set"] for old, _ in pairs}
        answered = {old["set"] for old, _ in pairs if _complete(old)}
        if (fields or self.missing != answered or self.missing.intersection(CHATS)
                or any(old.get("limit", self.reference[0]["tokens"]) != new.get("limit", header["tokens"]) for old, new in pairs)):
            self.pool.clear()

    def sees(self, row):
        """Why the rest need not be asked, or None."""
        if self.missing and _complete(row):
            self.missing.discard(row["set"])
        name = self.pool.get(row["set"])
        if not name:
            return None
        before = self.right[row["id"]]
        self.left[name] -= not before
        self.won[name] += row["right"] and not before
        self.lost[name] += before and not row["right"]
        won, lost = self.won[name] + self.left[name], self.lost[name]
        if not self.missing and won < lost and by_signs([1] * won + [-1] * lost) < CHANCE:
            return (f"{name} lost {lost} answers of the reference and won {self.won[name]}. "
                    f"Even with the {self.left[name]} that are left and that the reference got wrong, compare would say BELOW.")
        return None

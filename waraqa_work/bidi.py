# Adapted from Waraqa src/waraqa/bidi.py (Apache-2.0, see NOTICE).
"""Reading order for mixed right-to-left / left-to-right text.

The model reads a line left to right, so its output is in visual order. ``logical_from_visual``
turns that back into the order the text is read and stored in (Unicode BiDi, UAX #9).
``visual_label`` does the opposite and is used both in training and to verify candidates.

Note on Quranic ornate parentheses ``﴾`` (U+FD3E) and ``﴿`` (U+FD3F): per UAX #9 they are
NOT mirrored characters (``unicodedata.mirrored == 0``), so they intentionally stay out of
``MIRROR`` and round-trip identically with HarfBuzz/FriBidi.
"""

from __future__ import annotations

import unicodedata

MIRROR = {
    "(": ")",
    ")": "(",
    "[": "]",
    "]": "[",
    "{": "}",
    "}": "{",
    "<": ">",
    ">": "<",
    "«": "»",
    "»": "«",
    "‹": "›",
    "›": "‹",
}
BRACKETS = {"(": ")", "[": "]", "{": "}"}


def logical_from_visual(visual: str) -> str:
    """Visual (left-to-right) string -> logical reading order."""
    if not _has_rtl(visual):
        return visual
    candidates = [_islands(visual, digits_join=True), _reverse_runs(visual), _islands(visual, digits_join=False)]
    for base in (1, 0):  # right-to-left paragraph first, then left-to-right
        for candidate in candidates:
            if visual_label(candidate, base) == visual:
                return candidate
    return candidates[0]


def visual_label(text: str, base: int = 1) -> str:
    """Logical text -> the left-to-right order it is displayed in (base 1 = right-to-left paragraph)."""
    levels = bidi_levels(text, base)
    return "".join(MIRROR.get(text[i], text[i]) if levels[i] % 2 else text[i] for i in visual_order(levels))


def bidi_levels(text: str, base: int = 1) -> list[int]:
    """Embedding level per character, following the UAX #9 rules named in the comments."""
    n = len(text)
    types = [unicodedata.bidirectional(c) or "ON" for c in text]
    real = [i for i in range(n) if types[i] != "BN"]  # X9: boundary neutrals (e.g. ZWNJ) are skipped
    t = [types[i] for i in real]
    sos = "R" if base % 2 else "L"
    embedding = sos

    for k, x in enumerate(t):  # W1
        if x == "NSM":
            t[k] = t[k - 1] if k else sos
    last = sos
    for k, x in enumerate(t):  # W2
        if x in ("R", "L", "AL"):
            last = x
        elif x == "EN" and last == "AL":
            t[k] = "AN"
    t = ["R" if x == "AL" else x for x in t]  # W3
    for k in range(1, len(t) - 1):  # W4
        if t[k] == "ES" and t[k - 1] == "EN" and t[k + 1] == "EN":
            t[k] = "EN"
        elif t[k] == "CS" and t[k - 1] == t[k + 1] and t[k - 1] in ("EN", "AN"):
            t[k] = t[k - 1]
    for start, end in _runs(t, lambda x: x == "ET"):  # W5
        if (start > 0 and t[start - 1] == "EN") or (end < len(t) and t[end] == "EN"):
            t[start:end] = ["EN"] * (end - start)
    t = ["ON" if x in ("ES", "ET", "CS") else x for x in t]  # W6
    last = sos
    for k, x in enumerate(t):  # W7
        if x in ("R", "L"):
            last = x
        elif x == "EN" and last == "L":
            t[k] = "L"

    # N0: a bracket pair takes the direction of the text inside it
    chars = [text[i] for i in real]
    for open_, close in sorted(_bracket_pairs(chars, t)):
        inside = {_strong(x) for x in t[open_ + 1 : close]} - {None}
        if not inside:
            continue
        if embedding in inside:
            direction = embedding
        else:
            before = next((_strong(t[q]) for q in range(open_ - 1, -1, -1) if _strong(t[q])), sos)
            direction = before
        t[open_] = t[close] = direction

    neutral = ("B", "S", "WS", "ON")  # N1, N2
    for start, end in _runs(t, lambda x: x in neutral):
        before = _as_strong(t[start - 1]) if start > 0 else sos
        after = _as_strong(t[end]) if end < len(t) else sos
        t[start:end] = [before if before == after else embedding] * (end - start)

    resolved = []
    for x in t:  # I1, I2
        if base % 2 == 0:
            resolved.append(base + (1 if x == "R" else 2 if x in ("AN", "EN") else 0))
        else:
            resolved.append(base + (1 if x in ("L", "EN", "AN") else 0))
    levels = [base] * n
    for i, level in zip(real, resolved):
        levels[i] = level
    for i in range(n):  # boundary neutrals take their neighbour's level
        if types[i] == "BN":
            levels[i] = levels[i - 1] if i else (levels[i + 1] if i + 1 < n else base)
    i = n - 1
    while i >= 0 and types[i] in ("WS", "BN"):  # L1: trailing white space goes to the base level
        levels[i] = base
        i -= 1
    return levels


def visual_order(levels: list[int]) -> list[int]:
    """L2: character indices in left-to-right display order."""
    order = list(range(len(levels)))
    odd = [level for level in levels if level % 2]
    if not odd:
        return order
    for level in range(max(levels), min(odd) - 1, -1):
        for start, end in _runs(order, lambda i, level=level: levels[i] >= level):
            order[start:end] = order[start:end][::-1]
    return order


def _strong(x: str) -> str | None:
    return "R" if x in ("R", "EN", "AN") else "L" if x == "L" else None


def _as_strong(x: str) -> str:
    """N1: numbers count as right-to-left."""
    return "R" if x in ("R", "EN", "AN") else x


def _runs(items: list, test) -> list[tuple[int, int]]:
    """(start, end) of each maximal stretch of items passing `test`."""
    runs, start = [], None
    for k, item in enumerate(items):
        if test(item):
            start = k if start is None else start
        elif start is not None:
            runs.append((start, k))
            start = None
    if start is not None:
        runs.append((start, len(items)))
    return runs


def _bracket_pairs(chars: list[str], types: list[str]) -> list[tuple[int, int]]:
    stack, pairs = [], []
    for k, ch in enumerate(chars):
        if types[k] != "ON":
            continue
        if ch in BRACKETS:
            if len(stack) < 63:
                stack.append((BRACKETS[ch], k))
        elif ch in BRACKETS.values():
            for depth in range(len(stack) - 1, -1, -1):
                if stack[depth][0] == ch:
                    pairs.append((stack[depth][1], k))
                    del stack[depth:]
                    break
    return pairs


ARABIC_PUNCT = frozenset("،؛؟«»")


def _has_rtl(s: str) -> bool:
    if any(unicodedata.bidirectional(c) in ("R", "AL") for c in s):
        return True
    if any(unicodedata.bidirectional(c) == "L" for c in s):
        return False
    return any(unicodedata.bidirectional(c) == "AN" or c in ARABIC_PUNCT for c in s)


def _reverse_runs(visual: str) -> str:
    """Candidate: reverse the whole line, then restore the order of its left-to-right runs."""
    reversed_ = [MIRROR.get(c, c) for c in visual[::-1]]
    levels = bidi_levels("".join(reversed_), 1)
    out, i = [], 0
    while i < len(reversed_):
        if levels[i] % 2 == 0:
            j = i
            while j < len(reversed_) and levels[j] % 2 == 0:
                j += 1
            out += [MIRROR.get(c, c) for c in reversed_[i:j][::-1]]
            i = j
        else:
            out.append(reversed_[i])
            i += 1
    return "".join(out)


def _islands(visual: str, digits_join: bool = True) -> str:
    """Candidate: reverse the line but keep each left-to-right stretch (Latin words, numbers and
    the punctuation between them) together and in its own order."""

    def kind(c: str) -> str:
        b = unicodedata.bidirectional(c)
        if b == "L" or (digits_join and b in ("EN", "AN")):
            return "ltr"
        if b in ("R", "AL"):
            return "rtl"
        return "digit" if b in ("EN", "AN") else "neutral"

    kinds = [kind(c) for c in visual]
    tokens, i = [], 0
    while i < len(visual):
        if kinds[i] in ("ltr", "digit"):
            k, j, last = kinds[i], i, i
            while j < len(visual) and kinds[j] != "rtl" and not (kinds[j] in ("ltr", "digit") and kinds[j] != k):
                if kinds[j] == k:
                    last = j
                j += 1
            # a stretch that opens a bracket also takes its closing bracket
            while last + 1 < len(visual) and visual[last + 1] in ")]}" and _open_brackets(visual[i : last + 1]) > 0:
                last += 1
            tokens.append(visual[i : last + 1])
            i = last + 1
        else:
            tokens.append(MIRROR.get(visual[i], visual[i]))
            i += 1
    return "".join(reversed(tokens))


def _open_brackets(s: str) -> int:
    return sum(s.count(o) - s.count(c) for o, c in ("()", "[]", "{}"))

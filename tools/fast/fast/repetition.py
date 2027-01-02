"""Conservative checks for loops in a possibly unfinished reply.

Compare whole items before looking for local runs. Keep numbers, punctuation
and identifiers in the content. In particular, a shared sentence at the end
of otherwise different items, or a refrain between verses, is weak evidence.
"""
import re
import unicodedata
from collections import Counter
from itertools import groupby


# A complete tag can be followed by a cut one. Don't count tags in quoted code.
_TAGS = re.compile(r"(?:(?:<\|[\w.-]+\|>\s*){4,}|(</?[\w.-]+>)(?:\s*\1){3,}\s*)(?:<[^<>\s]*)?")
_LABEL = (
    r"(?:\*{0,2}(?:\d{1,5}[.)、:](?!\d)|[一二三四五六七八九十]+、|\(\d+\)|\[\d+\]|第\d+項)"
    r"|(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|\w+teenth|twentieth) (?:thing|item|point):"
    r")[ \t]*")
_MARK = re.compile(r"^[ \t]*(?:" + _LABEL + r"|[-+*•][ \t]+)", re.M)
_INLINE = re.compile(r"(?<!\S)" + _LABEL)
_PLACEHOLDER = re.compile(r"\[item\s+\d+\]")
_CJK = r"\u3040-\u30ff\u3400-\u9fff"
_TOKEN = re.compile(fr"[{_CJK}]|[^\W{_CJK}]+|[^\w\s]")
_GLUE = re.compile(r"(\S{1,40}?)\1{7,}")
_END = re.compile(r"(?<=[.!?。])\s+|(?<=[。!?])(?=\S)")
_DAMAGE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\uf8ff\ufffd]")


def unreadable(reply: str) -> str | None:
    """Strong evidence of damaged output. An occasional bad byte is harmless."""
    text = reply.strip()
    if _TAGS.fullmatch(text):
        return "only repeated control tags"
    bad = len(_DAMAGE.findall(text))
    if bad >= 5 and bad * 8 >= len(text):
        return f"{bad} broken or control characters"
    if len(text) >= 12 and len(set(text)) == 1:
        return f"one character {len(text)} times"
    # Restrict the spelling check to plain Latin words. Identifiers, math,
    # sequences of capitals and a single long opaque string are left alone.
    if len(text) >= 60 and re.fullmatch("[a-zA-Z .,!?\n]+", text):
        words = re.findall("[a-zA-Z]+", text)
        if len(words) >= 6 and sum(bool(re.search("[bcdfghjklmnpqrstvwxz]{6}", w))
                                   for w in words) > len(words) * .7:
            return "most words have long strings of consonants"
    return None


def _items(text, cut):
    parts = _MARK.split(text)[1:]
    if len(parts) < 2:
        parts = _INLINE.split(text)[1:]
    if len(parts) < 2:
        return None
    entries = [" ".join(part.strip().lstrip("*").split()) for part in parts]
    last = entries[-1]
    if cut and len(last.partition("**")[2].strip()) >= 100 and any(len(s) > len(last) and s.startswith(last) for s in entries[:-1]):
        return "the final explanation copies an earlier one up to the cut"
    placeholders = sum(bool(_PLACEHOLDER.fullmatch(s)) for s in entries)
    if placeholders >= 4:
        return f"{placeholders} numbered placeholders"
    for item, group in groupby(entries):
        count = sum(1 for _ in group)
        if count >= 3 and any(c.isalpha() for c in item):
            return f"the same item or heading {count} times in a row"
    # Two successive old items mean the list has restarted, even if they
    # come back in a different order or the next entry is cut off.
    seen = set()
    previous = False
    for item in entries:
        old = item in seen and len(item) >= 4 and any(c.isalpha() for c in item)
        if previous and old:
            return "two successive list entries repeat earlier ones"
        previous = old
        seen.add(item)
    return None


def _sentences(line):
    sentences = _END.split(line)
    for sentence, group in groupby(sentences):
        count = sum(1 for _ in group)
        if (count >= 2 and len(sentence) >= 22) or (count >= 3 and len(sentence) >= 5):
            return f"the same sentence {count} times in a row"
    for i, sentence in enumerate(sentences):
        if i and len(sentence) >= 22:
            before = sentences[i - 1]
            # A change of connective alone does not advance the answer.
            tail = sentence.partition(", ")[2]
            if len(tail) >= 40 and tail == before.partition(", ")[2] and len(sentence) - len(tail) < 12:
                return "successive sentences repeat the same clause"
            if i >= 2 and sentence == sentences[i - 2] and len(sentence) >= 60:
                return "a long sentence repeated after one interruption"
    return None


def _runs(text):
    # At offset p, k consecutive equal pairs give 1 + k // p copies.
    # Bound p so the work stays linear even on a long, almost periodic input.
    tokens = _TOKEN.findall(text)
    for p in range(1, min(64, len(tokens) // 2) + 1):
        equal = 0
        for j in range(p, len(tokens)):
            if tokens[j] != tokens[j - p]:
                equal = 0
                continue
            equal += 1
            if equal < p or (j + 1 < len(tokens) and tokens[j + 1] == tokens[j + 1 - p]):
                continue
            copies = 1 + equal // p
            block = tokens[j - p + 1:j + 1]
            words = sum(s[0].isalnum() for s in block)
            if p == 1 and copies >= (7 if words else 16):
                return f"one token {copies} times in a row"
            if p > 1 and ((copies >= 4 and words) or (copies >= 3 and words >= 2)
                          or (words >= 12 and block.count(".") >= 2)
                          or (words >= 4 and equal * 2 >= 3 * p)):
                return f"the same phrase {copies} times in a row"
    return None


def _blocks(parts, unit):
    """Two block lengths of equal pairs at distance p mean three copies."""
    for p in range(1, len(parts) // 3 + 1):
        equal = 0
        for i in range(p, len(parts)):
            equal = equal + 1 if parts[i] == parts[i - p] else 0
            if equal == 2 * p and any(c.isalnum() for s in parts[i - p + 1:i + 1] for c in s):
                block = unit if p == 1 else f"{p} {unit}s"
                return f"the same {block} at least three times in a row"


def _cycle(reply, cut):
    lines = [s.rstrip() for s in reply.splitlines() if s.strip() not in ("", "```", "~~~")]
    for p in range(1, len(lines) // 2 + 1):
        start = len(lines) - p * (3 if p <= 2 else 2)
        last = lines[-p - 1]
        if start < 0 or lines[-1] != last and not (cut and last.startswith(lines[-1])):
            continue
        if lines[start:-p - 1] == lines[start + p:-1] and any(c.isalnum() for s in lines[-p:] for c in s):
            return "the same line repeats at the end" if p == 1 else f"the last {p} lines repeat"
    sentences = _END.split(reply.strip())
    if why := _blocks(lines, "line") or _blocks(sentences, "sentence"):
        return why
    # A two-line refrain at the end can be deliberate.
    for i in range(1, len(sentences) - 4):
        pair = sentences[i:i + 2]
        if pair == sentences[i + 2:i + 4] and min(map(len, pair)) >= 5:
            return "the same two sentences twice in a row"


def reason(reply: str, cut=False) -> str | None:
    """Return one short reason for review, or None for insufficient evidence."""
    if why := unreadable(reply) or _cycle(reply, cut):
        return why
    text = unicodedata.normalize("NFKC", reply).casefold().strip()
    for match in _GLUE.finditer(text):
        if len(match[0]) >= 24 and (match[1].isalnum() or len(match[0]) > len(text) / 2):
            return f"one fragment joined together {len(match[0]) // len(match[1])} times"
    items = _items(text, cut)
    if items:
        return items
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    for line, group in groupby(lines):
        count = sum(1 for _ in group)
        if count >= 3 and any(c.isalpha() for c in line):
            return f"the same line {count} times in a row"
    for line in lines:
        # A table separator, a row of numbers, or a line of code can
        # legitimately have a short period. Still check a stuck symbol.
        if re.search(r"([^\w\s])(?: \1){15,}", line):
            return "one symbol repeated at least 16 times"
        if re.search(r"[{}=]|^\[|^\x60|\|[^|]+\|", line) or re.fullmatch(r"[-_*#]{3,}", line):
            for prose in re.split(r"[\d_{}=\[\]`|]", line):
                if re.search(r"[^\W\d_] [^\W\d_]", prose) and (hit := _runs(prose)):
                    return hit
            continue
        if re.fullmatch(r"[\d .,]+", line) and len(set(line.split())) > 1:
            continue
        if re.search(r"\b((?:[^\W\d_]{2,} ){3,6})\1", line):
            return "a phrase repeated immediately without punctuation"
        hit = _sentences(line) or _runs(line)
        if hit:
            return hit
        # Several clauses return in a shuffled order, with no fixed period.
        clauses = [s.strip() for s in re.split("[,;、。]", line)]
        counts = Counter(s for s in clauses if len(s) >= 12)
        if sum(n - 1 for n in counts.values()) >= 5 and max(counts.values()) >= 3:
            return "several long clauses recur at least five extra times"
    return None

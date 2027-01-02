"""The fixed questions for ask, and the long prompts made with the file's tokenizer."""
import hashlib
import json
import random
from itertools import islice

from .errors import Unusable
from .long_questions import LONG
from .pieces import fetch
from .recall import BATCH, CHATS, NAMES, PER_FRAME, chats

SHORT = "sums", "only", "copies", "problems"
DEFAULTS = *SHORT, "long"
EXTRA = "sums2", "only2"
SETS = *DEFAULTS, *EXTRA, *CHATS
ARITHMETIC = "sums", "only", *EXTRA
KINDS = "two digits", "three digits", "differences", "products"
FIRST_PER_KIND, NEXT_PER_KIND = 100, 150
FIRST_BATCH = FIRST_PER_KIND * len(KINDS)
SIZES = dict.fromkeys(ARITHMETIC, (FIRST_PER_KIND + NEXT_PER_KIND) * len(KINDS)) | {"copies": 57, "problems": 300, "long": len(LONG)}
SIZES.update(dict.fromkeys(NAMES, BATCH * PER_FRAME), facts=240)
SOURCE = (
    "openai/grade-school-math", "3101c7d5072418e28b9008a6636bde82a006892c", "grade_school_math/data/test.jsonl",
    "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
)
PROBLEM_END = "\n\nSolve this step by step. After your reasoning, write the final answer on its own line in the exact form:\n#### <number>"
COPY_END = "\n\nIgnore the text above. Write the serial number again as one unbroken string of digits, and nothing else."


def question(name, n, text, answer):
    row = {"id": f"{name}-{n}", "set": name, "question": text, "answer": str(answer)}
    if kind := kind_of(row):
        row["kind"] = kind
    return row


def kind_of(row):
    """Recover a kind from the fixed chats or arithmetic batches."""
    if row["set"] in CHATS:
        chat = chats(row["set"]).get(row["id"])
        return chat and chat["kind"]
    if row["set"] not in ARITHMETIC:
        return None
    if "kind" in row:
        return row["kind"]
    number = row["id"].removeprefix(row["set"] + "-")
    if len(number) <= len(str(SIZES[row["set"]])) and number.isascii() and number.isdecimal():
        index = int(number) - 1
        if 0 <= index < FIRST_BATCH:
            return KINDS[index // (FIRST_PER_KIND)]
        if FIRST_BATCH <= index < SIZES[row["set"]]:
            return KINDS[(index - FIRST_BATCH) // NEXT_PER_KIND]
    return None


def _sums():
    x = 20261228

    def draw(lo, hi):
        nonlocal x
        x = (x * 1103515245 + 12345) % (1 << 31)
        return lo + ((x >> 8) % (hi - lo + 1))

    seen = {("+", 17, 25)}
    yield "17 + 25", 42
    ranges = (("+", 11, 89), ("+", 101, 899), ("-", 31, 99), ("times", 12, 49))
    # Keep the draws and seen calculations across both thousands. Widen only the later products.
    later = ranges[:-1] + (("times", 12, 149),)
    counts = ([FIRST_PER_KIND] * len(ranges) + [NEXT_PER_KIND] * len(ranges)) * 2
    counts[0] -= 1  # The first question is fixed.
    for (op, low, high), count in zip(ranges * 2 + later * 2, counts, strict=True):
        while count:
            a = draw(low, high)
            b = draw(low, high) if op == "+" else draw(11, a - 10) if op == "-" else draw(3, 9)
            key = (op, *sorted((a, b))) if op == "+" else (op, a, b)
            if key in seen:
                continue
            seen.add(key)
            count -= 1
            answer = a + b if op == "+" else a - b if op == "-" else a * b
            yield f"{a} {op} {b}", answer


def _calculations(name):
    size = SIZES[name]
    return islice(_sums(), size, 2 * size) if name in EXTRA else islice(_sums(), size)


def _problems(first):
    from .right import norm

    try:
        text = fetch(*SOURCE)
    except Unusable as why:
        raise Unusable(f"Try again with access to the pinned GSM8K file ({why}).") from None
    size = SIZES["problems"]
    for n, line in enumerate(text.splitlines()[:min(size, first or size)], 1):
        row = json.loads(line)
        yield question("problems", n, row["question"] + PROBLEM_END, norm(row["answer"].rsplit("####", 1)[1].strip()))


def effective_first(header):
    first = header["first"]
    if type(first) is int and all(first >= SIZES[name] for name in header["sets"]):
        return None
    return first


def questions(names, first=None, *, copies=None):
    """One list of questions, in the order of the sets, with first taken from each set."""
    if isinstance(names, str):
        names = names.split(",")
    rows = []
    for name in names:
        if name in ("sums", "sums2"):
            found = (question(name, i, f"What is {text}? Answer briefly.", answer) for i, (text, answer) in enumerate(_calculations(name), 1))
        elif name in ("only", "only2"):
            found = (question(name, i, f"My cat is called Biscuit. What is {text}? Reply with the number only.", answer)
                     for i, (text, answer) in enumerate(_calculations(name), 1))
        elif name in CHATS:
            found = (chat | {"set": name, "question": chat["messages"][0], "answer": chat["answers"][0]} for chat in chats(name).values())
        elif name == "long":
            found = (question(name, i, text, "") for i, text in enumerate(LONG, 1))
        elif name == "problems":
            found = _problems(first)
        elif name == "copies" and copies is not None:
            found = copies
        else:
            raise Unusable(f"Choose a question set from {', '.join(SETS)}.")
        rows.extend(found if first is None else islice(found, min(first, SIZES[name])))
    return rows


def digest(rows):
    # The kind labels are descriptive, so they do not affect the question digest.
    fixed = [{key: value for key, value in row.items() if key != "kind"} for row in rows]
    return hashlib.sha256(json.dumps(fixed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def digests(rows):
    by_set = {}
    for row in rows:
        by_set.setdefault(row["set"], []).append(row)
    return {"questions_sha256": digest(rows), "set_sha256": {name: digest(group) for name, group in by_set.items()}}


def _with_words(words, target, count, end=""):
    """Add as many words in front of end as fit, counting the whole text."""
    if end and count(end) > target:
        raise Unusable(f"The fixed copy instructions alone exceed the target of {target} tokens.")
    low, high = 0, len(words)
    while low < high:
        n = (low + high + 1) // 2
        text = " ".join(words[:n]) + end
        if count(text) > target:
            high = n - 1
        else:
            low = n
    return " ".join(words[:low]) + end


def serial(n):
    return "".join(random.Random(n).choices("0123456789", k=48))


COPY_ROOM = 4000  # so that files with room for 4,032 and 4,096 tokens get the same questions


def copies(count, room):
    """Three serial numbers at each of 19 targets before chat formatting. Lengths can repeat."""
    from .check_text import TEXT

    words = TEXT.split()
    room = min(room, COPY_ROOM)
    if room < 400:
        raise Unusable("Use a file with room for at least 400 tokens to ask the copy questions.")
    for step in range(19):
        length = 200 + (room - 400) * step // 18
        for n in range(step * 3 + 1, step * 3 + 4):
            number = serial(n)
            tail = _with_words(words[n + 70:] + words, 100, count)
            end = f"\n\nSerial number: {number}\n\n{tail}{COPY_END}"
            start = words[n:] + words[:n]
            front = start * (length // max(1, count(" ".join(start))) + 2)
            text = _with_words(front, length, count, end).lstrip()
            yield question("copies", n, text, number)


# Final fields of the first 300 rows of SOURCE. Checking replies needs no download.
PROBLEM_ANSWERS = """
18 3 70000 540 20 64 260 160 45 460 366 694 13 18 60 125 230 57500 7 6
15 14 7 8 26 2 243 16 25 104 109 80 35 70 23 9 75 2 10 18
8 200 26 48 20 104 163 800 8 30 294 5 15 40 40 14 3 83 57 187
17 1430 25000 1596 300 36 48 595 36 60 7425 60 221 255 88 60 5 100 6 70
10 17 623 600 15 44 22 9360 8000 24 225 28 4 36 348 40 3 12 5 58
175 6 26 140 500 20 72 3 50 28 45 16 24 25 6 90 42 360 4 95200
240 27 48 50 10 10 82 120 880 10000 30 940 60 13 720 40 6 29 105 70
20 400 140 16 20 4000 2125 75 30 16 4 5 4 48 272 280 1400 80 34 15
16 32 92 50 15 77 5 16 18 120 150 1210 51 18000 95 15 100 350 122 130
20 160 23 2 25 30 5 106 50 34 360 5 91 24 10 12 120 6277 320 7500
55 114200 100 31 98 98 860 2600 76 145 10 4 5 250 8 44 220 15 45 54
70 90 140 20000 180 9 33 9 1 21 276000 50 75 12 21 10 31 90 68 280
21 6 3 250 20 7 27000 32 300 5600 17 70 73 18 84 192 45 5600 6 168
11 62 270 8 400 9500 118000 91 1375 4 762 20 5 315 3200 138 9 4 40 6
7 2450 195 68 360 21 90 8 3 16 390 2 75 83 3 370 3 55 500 31800
""".split()


def answers(name, first):
    count = min(first or SIZES[name], SIZES[name])
    if name in CHATS:
        return [chat["answers"][0] for chat in islice(chats(name).values(), count)]
    if name == "long":
        return [""] * count
    if name == "problems":
        return PROBLEM_ANSWERS[:count]
    if name == "copies":
        return [serial(i) for i in range(1, count + 1)]
    return [str(answer) for _, answer in islice(_calculations(name), count)]

"""Extract a numeric answer or an uncontradicted serial from a reply."""
import re
from collections import deque
from decimal import Decimal, InvalidOperation

NUMBER = r"[+-]?\d+(?:,\d{3}(?!\d))*(?:\.\d+)?"
INVALID = re.compile(r"\d(?:[eE][+-]?\d+|,(?!\d{3}(?!\d))\d+)")
WIDE = str.maketrans("\uff10\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19\uff03\uff0e\uff0d\uff04", "0123456789#.-$")
COPY = re.compile(r"[0-9](?:(?:[\s,._/:–-]{0,2}|   )[0-9])*")


def visible(text):
    pieces, start, depth = [], 0, 0
    for tag in re.finditer(r"</?think>", text):
        if tag[0] == "<think>":
            if not depth:
                pieces.append(text[start:tag.start()])
            depth += 1
        elif depth:
            depth -= 1
        else:
            pieces.clear()
        start = tag.end()
    if not depth:
        pieces.append(text[start:])
    return "".join(pieces)


def norm(number):
    """Exact decimal spelling without currency, grouping or insignificant zeros."""
    if number is None:
        return None
    if "," in number and not re.fullmatch(NUMBER, number.lstrip("$")):
        return None
    number = number.replace(",", "").lstrip("$")
    try:
        value = Decimal(number)
    except InvalidOperation:
        return number
    if not value:
        return "0"
    digits = format(value, "f")
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


def _boxes(text):
    start = None
    for brace in re.finditer(r"\\boxed\{|[{}]", text):
        if start is None and brace[0] == r"\boxed{":
            start, depth = brace.end(), 1
        elif start is not None:
            depth += -1 if brace[0] == "}" else 1
            if not depth:
                yield start, text[start:brace.start()]
                start = None


OP = r"(?:\*\*|[-+*/×÷·x]|\\(?:times|cdot|div)|(?:times|plus|minus|multiplied by|divided by)\b)"
CALC = re.compile(rf"\s*(?:{OP}[\s$\\({{]*-?\d|\\d?frac\{{)", re.I)
CORRECTION = re.compile(r"\b(?:correction\s*:|no,\s*(?=(?:the )?(?:correct )?answer)|sorry,|actually,\s*+(?:it's|it is)?|I meant|"
                        r"I was wrong\.\s++(?:it is|it's)|corrected answer(?: is|:))"
                        r"\s*+(?:(?:the )?(?:correct )?answer (?:is|:)\s*+)?(?=####|\\boxed|[\s$*]*-?\d)", re.I)
GROUPS = re.compile(r"(?<!\d)\d+(?:[ \u202f\xa0]\d+)+")
CANDIDATE = r"(?:(?:\d+[.)]\s+|[-*] )(?:answer:\s*)?)?\$?[+-]?\d+(?:\.\d+)?"
CHOICES = re.compile(rf"\s*{CANDIDATE}(?:(?:\s*[,;]\s+|\s+){CANDIDATE})+\s*", re.I)


def _groups(match):
    pieces = match[0].split()
    return "".join(pieces) if all(len(p) == 3 for p in pieces[1:]) else match[0]


def _ambiguous(text):
    if not re.search(r"[A-Za-z?]", text):
        return False
    return (re.search(rf"\bbetween\s+\$?{NUMBER}\s+and\s+\$?{NUMBER}\D*\Z", text, re.I)
            or re.search(rf"\d[}}*$]*,?\s+or\s+[*$]*(?:\\boxed\{{)?{NUMBER}\D*\Z", text, re.I)
            or re.search(rf"\bI get {NUMBER} and {NUMBER}\D*\Z", text, re.I)
            or re.search(rf"\b(?:isn't|not)\s+\$?{NUMBER}\D*\Z|\d\s+(?:is|was) (?:wrong|incorrect)\b\D*\Z", text, re.I)
            or re.search(r"\d[\s*$.}]*(?:correct|right|the answer)?\?(?:\s*(?:Answer briefly|Reply with the number only)\.)?\s*\Z", text, re.I))


def _unfinished(text):
    first = re.match(rf"(?:{NUMBER}|[A-Za-z])", text)
    return first and CALC.match(text, first.end())


def _result(text):
    """Discard a rejected alternative and a parenthesized calculation of a result."""
    text = re.sub(rf"(?<=\d),?\s+\(?not\s+\$?{NUMBER}\b", "", text, flags=re.I)
    calculation = rf"{NUMBER}\s*{OP}\s*{NUMBER}"
    text = re.sub(rf"(?<=\d)\s*[(\[]\s*(?>(?:(?:=|i\.e\.)\s*)?{calculation}|for \w+\s*=\s*{NUMBER})[^()\[\]]*[)\]]", "", text, flags=re.I)
    return re.sub(rf"(?<=\d)[,.]?\s*(?:=|because|since|check:)\s*{calculation}\.?\s*\Z", "", text, flags=re.I)


STATEMENT = re.compile(r'####|\banswer(?: to (?:"[^"\n]*"|(?:(?!\banswer to )[^\n!?])*?))?(?: is\b:?|:)', re.I)
SENTENCE, BOX, LINE = range(3)  # how much a kind of statement counts
HEADING = re.compile(r"[\s$\\*(]*(\d+)[.):]\s+\**[^\W\d_]")
FRACTION = re.compile(r"\d\s*/\s*-?\d+\D*\Z|\\d?frac\{\d+\}\{\d+\}\D*\Z")
PERCENT = r"(?:\\?%|percent\b)"
RANGE = re.compile(r"[\s*$]*(?:[–—]|to\b|through\b|or\b)\s*[$*]*-?\d", re.I)


def _notation(text):
    text = visible(text).translate(WIDE).replace("€", "").replace("£", "")
    text = text.replace("٫", ".").replace("٬", ",").replace("，", ",").replace("⁄", "/")
    if text.isalnum():
        return text
    text = re.sub(r"(?<=\d)(?:['’\u2009]|\{,\}|\\[,!])(?=\d{3}(?!\d))", ",", text)
    text = GROUPS.sub(_groups, text)
    text = re.sub(r"(?<![\d.,])(\d+),(\d{2})(?!\d|[.,]\d)", r"\1.\2", text)
    text = re.sub(r"(?<![\d.])\.(?=\d)", "0.", text)
    if "^" in text:
        text = re.sub(r"\^\s*(?:\{\s*\\?circ\s*\}|\\?circ\b)", "", text)
        text = re.sub(r"(?<=\d)\s*([a-zA-Z]+(?:/[a-zA-Z]+)*)\s*\^\s*(?:\{-?\d+\}|-?\d+)", r" \1", text)
    # A line of a list can start with the same dash as a separated sign.
    if "\n" in text.strip():
        text = re.sub(r"(?m)^[ \t]*- (?=\d)", "", text)
    text = text.replace("−", "-")
    text = re.sub(r"(?<!\d)-[ \t\xa0\u202f]*(?:\\?\$[ \t\xa0\u202f]*)?(?=\d)", "-", text)
    return re.sub(rf"(?<!\d)\*\*(\$?{NUMBER})\*\*", r"\1", text)


def _statements(text, percent_unit):
    """Every stated answer: its kind and place, and its number or None where it cannot be read as one."""
    start = 0
    for reverse in re.finditer(r"(?<=\s)is the answer to\b|(?<=\d)\s+is the (?:sum|difference|product|quotient) of\b", text, re.I):
        prefix = text[start:reverse.start()]
        start = reverse.end()
        yield (SENTENCE, reverse.start()), None if _ambiguous(prefix) or CHOICES.fullmatch(prefix) else _last(prefix)
    marks, steps = list(STATEMENT.finditer(text)), []
    for i, mark in enumerate(marks):
        heading = mark[0] == "####" and HEADING.match(text, mark.end())
        if heading and heading[1] == str(len(steps) + 1):
            steps.append(i)
    for i, mark in enumerate(marks):
        stop = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        kind = LINE if mark[0] == "####" else SENTENCE
        at = kind, mark.start()
        rest = text[mark.end():stop].lstrip(" \n\t$\\*(")
        if kind == LINE:  # a reply can repeat the form that the question asks for
            rest = re.sub(r"\A<(?:number>)?[ \n\t$\\*(]*", "", rest)
        if rest.startswith(("frac{", "dfrac{")):
            yield at, None
            continue
        number = re.match(NUMBER, rest)
        if not number:
            if mark[0] == "####" and _unfinished(rest) and "=" not in rest:
                yield at, None
            continue
        after = rest[number.end():].partition("\n")[0]
        # Headings that count 1, 2, 3 name steps. A single one does if an answer follows.
        if mark[0] == "####" and re.match(r"\)\s+\**[^\W\d_]", after) or i in steps and (len(steps) > 1 or stop < len(text) or r"\boxed{" in rest):
            continue
        if mark[0] != "####" and re.match(r"\s+and\s+[$*]*-?\d", after, re.I):
            yield at, None
        elif not percent_unit and re.match(rf"\s*{PERCENT}", after, re.I):
            yield at, None
        elif INVALID.match(rest, number.end() - 1) or RANGE.match(after) or re.match(r"\s*\^|\s+\d+\s*/\s*\d", after):
            yield at, None
        elif CALC.match(after):
            expression = re.split(r"\.\s", after, maxsplit=1)[0]
            _, equals, end = expression.rpartition("=")
            result = re.match(r"[\s$\\*{(]*(" + NUMBER + ")", end)
            if not equals or not result or CALC.match(end, result.end()) or INVALID.match(end, result.end() - 1):
                yield at, None
            else:
                yield at, norm(result[1])
        else:
            yield at, norm(number[0])
    for place, box in _boxes(text):
        at = BOX, place
        end = box.rpartition("=")[2].strip()
        end = re.sub(r"\\text\{([^{}]*)\}", r" \1 ", end)
        inside = re.findall(NUMBER, end)
        if _unfinished(end) or INVALID.search(end) or _ambiguous(end) or FRACTION.search(end) or re.search(r"\d" + RANGE.pattern, end, re.I):
            yield at, None
        elif len(inside) == 1 and "^" not in end:
            yield at, norm(inside[0])


def extract(text, percent_unit=None):
    """Take the line that the question asks for, else the last box, the last sentence with an answer, or the last number."""
    if not text or not re.search(r"\d", text):
        return None
    text = text.strip()
    if text.isdecimal():
        return norm(text)
    text = _notation(text)
    # A percent sign can be the unit of an earlier percentage calculation.
    if percent := re.search(rf"\d\s*{PERCENT}\D*\Z", text, re.I):
        if percent_unit is None:
            percent_unit = re.search(r"%|percent", text[:percent.start()], re.I)
        if not percent_unit:
            return None
    corrections = CORRECTION.split(text)
    text = _result(corrections[-1])
    if _ambiguous(text) or CHOICES.fullmatch(text):
        return None
    stated = list(_statements(text, percent_unit))
    if stated:
        return max(stated, key=lambda s: s[0])[1]
    if len(corrections) > 1 and "####" not in text and r"\boxed" not in text:
        value = re.match(r"[\s$*]*(" + NUMBER + ")", text)
        if value and INVALID.match(text, value.end() - 1):
            return None
        if value and RANGE.match(text, value.end()):
            return None
        if value and not CALC.match(text, value.end()):
            return norm(value[1])
    return _last(text)


def _last(text):
    if FRACTION.search(text):
        return None
    text = text.replace("$", "")
    # A count in an explanation can come after the stated result.
    stated = re.search(rf"\b(?:answer|total)(?: is|:)\s*({NUMBER})(?:\s+for (?:all )?|\.\s+I used )\d+\s+\D+\Z", text, re.I)
    if stated:
        return norm(stated[1])
    found = deque(re.finditer(NUMBER, text), maxlen=2)
    if not found or (len(found) > 1 and INVALID.match(text, found[-2].end() - 1)):
        return None
    if len(found) > 1 and (CALC.match(text, found[-2].end()) or RANGE.match(text, found[-2].end())):
        return None
    return norm(found[-1][0])


def right(text, answer, cut, percent_unit=None):
    """Numeric answers must finish before the token limit."""
    said = extract(text, percent_unit)
    if cut or said is None:
        return False, said
    try:
        return Decimal(said) == Decimal(norm(str(answer))), said
    except (InvalidOperation, TypeError):
        return False, said


def copy_numbers(text):
    """Recover complete ASCII serials, allowing punctuation and spacing between digits."""
    text = re.sub(r"(?im)^[ \t]*(?:[0-9]{1,3}[.)]|(?:copy|serial) #?[0-9]{1,3}:) +", "", text)
    for match in COPY.finditer(text):
        number = re.sub(r"\D", "", match[0])
        if len(number) == 48:
            yield number
        elif len(number) >= 96 and len(number) % 48 == 0:
            for start in range(0, len(number), 48):
                yield number[start:start + 48]


def serial(text):
    withdrawn = r"\b(?:(?:is|was|that's) (?:wrong|incorrect)|I take (?:it|that) back|scratch that|ignore (?:it|that))\b"
    text = re.split(withdrawn + r"|\bcorrection\s*:", visible(text), flags=re.I)[-1]
    numbers = set(copy_numbers(text))
    return numbers.pop() if len(numbers) == 1 else None


def begins_with_a_number(text):
    """Does the first word start with a whole number?"""
    return re.match(r"\W*\d+\b", text) is not None


def copied(text, number):
    return serial(text) == number

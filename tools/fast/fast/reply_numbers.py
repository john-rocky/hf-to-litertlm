"""Extract a numeric answer or an uncontradicted serial from a reply."""
import re
from decimal import Decimal, InvalidOperation

NUMBER = r"-?\d+(?:,\d{3}(?!\d))*(?:\.\d+)?"
INVALID = re.compile(r"\d(?:[eE][+-]?\d+|,(?!\d{3}(?!\d))\d+)")
WIDE = str.maketrans("\uff10\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19\uff03\uff0e\uff0d\uff04", "0123456789#.-$")
COPY = re.compile(r"[0-9](?:(?:[\s,._/:–-]{0,2}|   )[0-9])*")


def visible(text):
    """An unfinished thought has no answer behind it."""
    return text.rpartition("</think>")[2].partition("<think>")[0]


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


def _last_box(text):
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    start += len(r"\boxed{")
    depth = 1
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if not depth:
            return text[start:end]
    return None


OP = r"(?:[-+*/×÷·x]|\\(?:times|cdot|div)|(?:times|plus|minus|multiplied by|divided by)\b)"
CALC = re.compile(rf"\s*{OP}[\s$\\({{]*-?\d", re.I)
CORRECTION = re.compile(r"\b(?:correction\s*:|no,\s*(?=(?:the )?(?:correct )?answer)|sorry,|actually,\s*(?:it's|it is)?|I meant|corrected answer(?: is|:))"
                        r"\s*(?:(?:the )?(?:correct )?answer (?:is|:)\s*)?(?=####|\\boxed|[\s$*]*-?\d)", re.I)
GROUPS = re.compile(r"\d+(?:[ \u202f\xa0]\d+)+")
CANDIDATE = r"(?:\d+[.)]\s+|[-*] )?(?:answer:\s*)?\$?-?\d+(?:\.\d+)?"
CHOICES = re.compile(rf"\s*{CANDIDATE}(?:(?:\s*[,;]\s+|\s+){CANDIDATE})+\s*", re.I)


def _groups(match):
    pieces = match[0].split()
    return "".join(pieces) if all(len(p) == 3 for p in pieces[1:]) else match[0]


def _ambiguous(text):
    return (re.search(rf"\d[}}*$]*,?\s+or\s+[*$]*(?:\\boxed\{{)?{NUMBER}\D*\Z", text, re.I)
            or re.search(rf"\bI get {NUMBER} and {NUMBER}\D*\Z", text, re.I)
            or re.search(rf"\b(?:isn't|not)\s+\$?{NUMBER}\D*\Z|\d\s+(?:is|was) (?:wrong|incorrect)\b\D*\Z", text, re.I)
            or re.search(r"\d[\s*$.}]*(?:correct|right|the answer)?\?(?:\s*(?:Answer briefly|Reply with the number only)\.)?\s*\Z", text, re.I)
            or re.search(r"\d\s*/\s*-?\d+\D*\Z|\\frac\{\d+\}\{\d+\}\D*\Z", text))


def _unfinished(text):
    first = re.match(rf"(?:{NUMBER}|[A-Za-z])", text)
    return first and CALC.match(text, first.end())


def _result(text):
    """Discard a rejected alternative and a parenthesized calculation of a result."""
    text = re.sub(rf"(?<=\d),?\s+\(?not\s+\$?{NUMBER}\b", "", text, flags=re.I)
    calculation = rf"{NUMBER}\s*{OP}\s*{NUMBER}"
    text = re.sub(rf"(?<=\d)\**\s*[(\[]\s*(?:(?:=|i\.e\.)?\s*{calculation}|for \w+\s*=\s*{NUMBER})[^()\[\]]*[)\]]", "", text, flags=re.I)
    return re.sub(rf"(?<=\d)[,.]?\s*(?:=|because|since|check:)\s*{calculation}\.?\s*\Z", "", text, flags=re.I)


def extract(text, percent_unit=None):
    """Prefer a corrected answer, a result behind #### or a box to the last number."""
    if not text:
        return None
    text = visible(text).translate(WIDE).replace("−", "-").replace("€", "").replace("£", "")
    text = re.sub(r"(?<=\d)[，'’\u2009](?=\d{3}(?!\d))", ",", text)
    text = re.sub(r"(?<=\d)(?:\{,\}|\\[,!])(?=\d{3}(?!\d))", ",", text)
    text = GROUPS.sub(_groups, text)
    # A line of a list can start with the same dash as a separated sign.
    if "\n" in text.strip():
        text = re.sub(r"(?m)^[ \t]*- (?=\d)", "", text)
    text = re.sub(r"(?<!\d)- (?=\d)", "-", text)
    # A percent sign can be the unit of an earlier percentage calculation.
    if percent := re.search(r"\d\s*(?:\\?%|percent\b)\D*\Z", text, re.I):
        if percent_unit is None:
            percent_unit = re.search(r"%|percent", text[:percent.start()], re.I)
        if not percent_unit:
            return None
    corrections = CORRECTION.split(text)
    text = _result(corrections[-1])
    if given := re.search(r"(" + NUMBER + r")\s+is the answer to\b", text, re.I):
        return norm(given[1])
    if _ambiguous(text) or CHOICES.fullmatch(text):
        return None
    if len(corrections) > 1 and "####" not in text and r"\boxed" not in text:
        value = re.match(r"[\s$*]*(" + NUMBER + ")", text)
        if value and INVALID.match(text, value.end() - 1):
            return None
        if value and not CALC.match(text, value.end()):
            return norm(value[1])
    mark = text.rfind("####")
    if mark >= 0:
        rest = re.sub(r"\A(?:\s|\$|\\|\*|boxed\{)+", "", text[mark + 4:])
        number = re.match(NUMBER, rest)
        if number and INVALID.match(rest, number.end() - 1):
            return None
        if number and not re.match(r"[.):][^\n]*[^\W\d_]", rest[number.end():]):
            after = rest[number.end():].split("\n")[0]
            if CALC.match(after):
                _, equals, end = after.rpartition("=")
                result = re.match(r"[\s$\\*{(]*(" + NUMBER + ")", end)
                if not equals or not result or CALC.match(end, result.end()) or INVALID.match(end, result.end() - 1):
                    return None
                return norm(result[1])
            return norm(number[0])
        if _unfinished(rest) and "=" not in rest:
            return None
    box = _last_box(text)
    if box is not None:
        end = re.sub(r"\^\s*\{?\s*\\?circ", "", box).rpartition("=")[2]
        if _unfinished(end.strip()) or INVALID.search(end):
            return None
        inside = re.findall(NUMBER, end)
        if len(inside) == 1 and "^" not in end:
            return norm(inside[0])
    text = text.replace("$", "")
    # A count in an explanation can come after the stated result.
    stated = re.search(rf"\b(?:answer|total)(?: is|:)\s*({NUMBER})(?:\s+for (?:all )?|\.\s+I used )\d+\s+\D+\Z", text, re.I)
    if stated:
        return norm(stated[1])
    found = list(re.finditer(NUMBER, text))
    if not found or (len(found) > 1 and INVALID.match(text, found[-2].end() - 1)):
        return None
    if len(found) > 1 and CALC.match(text, found[-2].end()):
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

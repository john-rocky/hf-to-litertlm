"""The line "sums" compares greedy answers to short arithmetic before and after rounding.
The right number is given to both readers. Up to the first wrong token this is just what each would write on its own. The original is asked in two forms: for the
number alone, and for the whole line. The number alone shows a loss sooner, but many small models repeat the sum first and get none right that way. The file is
read in the first form where the original gets enough of them right."""
import math
import random
from collections import Counter

from .chat_template import TemplateError, parts, render
from .check_file import KIND, TYPE, Line
from .text_inputs import DAY, FRONT

ALONE = (
    "What is {}? Reply with the number only.",
    "{} = ?  Only the number, please.",
    "Calculate {}. Answer with just the number.",
    "{} はいくつですか。数字だけで答えてください。",
)
WHOLE = (
    "What is {}?",
    "{} = ?",
    "Calculate {}.",
    "{} はいくつですか。",
)
FORMS = {"the number alone": ALONE, "the whole line": WHOLE}
KINDS = "two-digit sums", "three-digit sums", "differences", "products"
MINIMUM = 60
ENOUGH = 30
EXAMPLES = "17 + 26 = 43\n81 - 35 = 46\n"


def questions():
    """(kind, expression, right number), in the same order on every run."""
    draw = random.Random(42).randint
    seen = {"17 + 26", "81 - 35"}
    for kind in KINDS:
        count = 0
        while count < 30:
            if kind == "products":
                a, b = draw(10, 99), draw(2, 9)
                expression, answer = f"{a} * {b}", a * b
            elif kind == "differences":
                a = draw(10, 999)
                b = draw(1, a - 1)
                expression, answer = f"{a} - {b}", a - b
            else:
                low, high = (10, 99) if kind == "two-digit sums" else (100, 999)
                a, b = draw(low, high), draw(low, high)
                expression, answer = f"{a} + {b}", a + b
            if expression not in seen:
                seen.add(expression)
                count += 1
                yield kind, expression, str(answer)


def four_bits(file):
    """An 8-bit token lookup can stand beside 4-bit products or experts."""
    return any(t.type == TYPE.INT4 for t in file.decoder.subgraph("decode").tensors)


def template_of(file):
    from .metadata import LlmMetadata

    for kind, _, start, end in file.sections:
        if kind == KIND.LlmMetadataProto:
            return LlmMetadata.FromString(bytes(file.bytes[start:end])).jinja_prompt_template



def prompt(template, question, form=parts):
    """Use the generation prompt. The template can write an earlier assistant message quite differently."""
    talk = [{"role": "user", "content": question}]
    marker = "END_OF_ANSWER"

    def write(messages, ask):
        return render(template, form(messages), add_generation_prompt=ask, enable_thinking=False, strftime_now=DAY.strftime)

    before = write(talk, True)
    if len(before) > len(question) + FRONT:
        short = [{"role": "system", "content": "You are a helpful assistant."}, *talk]
        try:
            other = write(short, True)
            if question in other and len(other) < len(before):
                talk, before = short, other
        except TemplateError:
            pass
    whole = write([*talk, {"role": "assistant", "content": marker}], False)
    if question in before and marker in whole:
        return before, whole.rpartition(marker)[2]


def talks(template, cases, wordings=ALONE):
    """Keep the answer apart so that neither the prompt nor the end of the turn is judged."""
    for i, (_, expression, answer) in enumerate(cases):
        written = None
        for form in (parts, list) if template else ():
            try:
                written = prompt(template, wordings[i % len(wordings)].format(expression), form)
            except TemplateError:
                continue
            if written:
                break
        before, end = written or (EXAMPLES, "\n")
        yield before + ("" if written and wordings is ALONE else f"{expression} = "), answer, end


def enough(cut, picks):
    """Does the original get enough sums right in this form to judge the file by it?"""
    return sum(right(cut, picks)) >= ENOUGH


def cut(tokenize, front, talk):
    """Tokens and the half-open interval of the answer. A tokenizer may add a space to a number read in isolation."""
    before, answer, end = talk
    given = tokenize(before)
    through = tokenize(before + answer)
    if through[:len(given)] != given and before != before.rstrip():
        # A token for a number can include the space in front of it.
        given = tokenize(before.rstrip())
    if through[:len(given)] != given or len(through) == len(given):
        through = given + tokenize(answer)
    whole = tokenize(before + answer + end)
    if whole[:len(through)] != through:
        whole = through + (tokenize(end) if end else [])
    return [*front, *whole], len(front) + len(given), len(front) + len(through)


def right(cut, picks):
    return [start < stop and tokens[start:stop] == guessed for (tokens, start, stop), guessed in zip(cut, picks, strict=True)]


def judge(cases, original, file, by_text=False, more=""):
    if len(cases) < MINIMUM:
        return too_few(len(cases), 0)
    lost = [case for case, old, new in zip(cases, original, file, strict=True) if old and not new]
    won = sum(new and not old for old, new in zip(original, file))
    before, gone = sum(original), len(lost)
    details = dict(questions=len(cases), original=before, file=sum(file), lost=gone, won=won)
    text = f"the original gets {before} of {len(cases)} short sums right, the file lost {gone} and won {won}"
    if lost:
        kind, count = Counter(k for k, *_ in lost).most_common(1)[0]
        _, question, answer = next(case for case in lost if case[0] == kind)
        details.update(kind=kind, question=question, answer=answer)
        text += f", most lost among {kind} ({count}), for example {question} = {answer}"
    if before < ENOUGH:
        why = f"Fewer than {ENOUGH} right in the original, too few to judge the file"
        return Line(True, text + ". " + why, details | dict(shown=False, status="inconclusive", reason=why))
    if gone - won >= 6 and gone - won > 2.5 * math.sqrt(gone + won):
        advice = "give more sums and worked maths in --text" + more if by_text else "try --rounding text"
        return Line(False, text, details | {"now": advice})
    return Line(True, text, details)


def not_run(why, **details):
    return Line(None, why, dict(shown=False, status="not run", reason=why, **details))


def too_few(count, left, reason=""):
    why = f"Only {count} usable questions" if count else "No question is usable"
    return not_run(f"{why}.{reason} At least {MINIMUM} are needed.", questions=count, left_out=left)


def summary(report):
    """Keep the absence of a run separate from a weak reference."""
    skipped, weak = [], []
    notes = []
    for line in report["checks"]:
        if line.get("status") == "not run" or "runtime_bytes" in line:
            skipped.append(line["name"])
            notes.append(f"The {line['name']} did not run. {line['sentence']}")
        elif line.get("status") == "inconclusive":
            weak.append(line["name"])
            notes.append(f"The {line['name']} were inconclusive. {line.get('reason', line['sentence'])}")
    report.update(not_run=skipped, inconclusive=weak)
    return " ".join(notes)


def bounded(cases, cut, limit):
    """A prediction needs a prompt token and at least one token of the answer."""
    pairs, empty, long = [], 0, 0
    for case, row in zip(cases, cut, strict=True):
        tokens, start, stop = row
        if not 0 <= start <= stop <= len(tokens):
            raise ValueError("The answer lies outside the question's tokens.")
        if not start or start == stop:
            empty += 1
        elif len(tokens) > limit:
            long += 1
        else:
            pairs.append((case, row))
    if len(pairs) < MINIMUM:
        why = f" {long} exceed {limit} tokens." if long else ""
        if empty:
            why += f" {empty} have no answer token after the prompt."
        return [], [], too_few(len(pairs), long + empty, why)
    return [case for case, _ in pairs], [row for _, row in pairs], None


def result(cases, cut, first, second, by_text=False, more="", *, left_out=0, asked="the number alone"):
    # Equal answers are fine. Reusing the first reader's lists leaves the second reader untested.
    if any(a is b for a, b in zip(first, second, strict=True)):
        return Line(False, "The sums reuse answers from the original. Read both sets of weights independently.")
    for (_, start, stop), old, new in zip(cut, first, second, strict=True):
        if any(len(row) != stop - start or any(token < 0 for token in row) for row in (old, new)):
            return Line(False, "A reader did not give a valid token for every position in an answer.")
    line = judge(cases, right(cut, first), right(cut, second), by_text, more)
    line = line._replace(details=line.details | {"same_predictions": sum(list(a) == list(b) for a, b in zip(first, second))})
    note = f". Left out {left_out} unusable questions" if left_out else ""
    return line._replace(sentence=line.sentence + note, details=line.details | {"asked": asked, "tokens": sum(len(tokens) for tokens, _, _ in cut), "left_out": left_out})

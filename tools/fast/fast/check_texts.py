"""The lines "texts" and "sums" read their inputs together so that each layer is fetched just once per reader.
Only a file rounded with a text gets the line "texts".

Such a file can break in single texts: from some token on, many of those that stand there are far from what it expects. It can do so in 32-bit
floats as well as in 16. The other lines read far less text.

Here the original and the numbers of the file read texts.json, short texts in 14 languages and 6 kinds of code, more of them in Chinese,
Japanese and C. They were written for this check: keep them out of the text of a rounding. The plain decoder computes both in 32-bit floats. A token is lost when
the logarithm of its chance lies more than 3 below the one that the original gives it. A text is broken when, from some lost token on, 10 or more
are lost, and a fifth of all that stand there to the end: one lost token near the beginning shall not hide a loss at the end.

This is a first net: a file that breaks in few texts can still get through. Before others get a file, let it read a hundred texts or more in the
languages and for the work that it is made for.

    python -m fast.check_texts FILE      cuts the texts into tokens with the tokenizer of the file, as JSON"""
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from . import check_sums, progress
from .check_file import Line, tables
from .check_products import expert_answer
from .check_stopped import NotFinished, not_finished
from .reference import before_a_text, decoder

TEXTS = Path(__file__).with_name("texts.json")  # [language, text]
GIVEN, LONGEST = 24, 400  # tokens of a text that are not judged, and that are read
LOST, LEAST, SHARE = 3.0, 10, 0.2


class Held:
    """A whole matrix in memory, as reference.decoder wants it."""

    def __init__(self, numbers, name=None, ranges=None):
        self.name, self.ranges = name, ranges
        self.numbers = np.ascontiguousarray(numbers, "f4")

    def times(self, x):
        y = np.asarray(x, "f4") @ self.numbers.T
        if self.ranges:
            self.ranges.matrix(self.name, x, y)
        return y


class Answer:
    """The output matrix can be large. Only ask for scores that predict part of the number."""

    def __init__(self, head, start, stop):
        self.head, self.places = head, slice(start - 1, stop - 1)

    def times(self, x):
        return self.head.times(x[self.places])


def chances(original, rows, look_up, texts, pool, tell, products=None, ranges=None, *, answers=(), clipping=None):
    """For each text the logarithm of the chance of every token behind the first. rows(name) = the numbers of a matrix, look_up(tokens) = their
    vectors. All texts pass one layer together. With products, use the file's experts and its own choices.
    For the last len(answers) texts return the likeliest tokens in the answer spans instead of log chances."""
    c, here, lock = (products or ranges or original).config, {}, Lock()
    if clipping:
        from dataclasses import replace

        c = replace(c, kv_scales=clipping.steps)

    def weight(name):
        if name in original.vectors:
            return np.frombuffer(original.vectors[name].codes(0, 1), "<f4")
        with lock:
            if name not in here:
                here[name] = rows(name) if name in ("cos", "sin") else Held(rows(name), name, ranges)
            return here[name]

    ordinary = len(texts) - len(answers)

    def reading(index, tokens):
        n, places = len(tokens), np.arange(len(tokens))
        empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")

        def request(x):
            pending[index] = np.asarray(x, "f4")
            return lambda: mixtures[index]

        def own(name):
            if name == "head" and index >= ordinary:
                return Answer(weight(name), *answers[index - ordinary])
            return request if name.endswith(".moe") else weight(name)

        return decoder(c, own, look_up(tokens), places, places, np.tri(n, dtype="?"), lambda layer, q: empty.copy(), lambda layer: empty.copy(), attention=np.float32,
                       history=before_a_text(c), observe=clipping.observe if clipping else None)

    def of_tokens(pair):
        with np.errstate(over="ignore", invalid="ignore"):
            index, (step, tokens) = pair
            scores = next(step)
            if index >= ordinary:
                return np.where(np.isfinite(scores).all(1), scores.argmax(1), -1).tolist()
            scores = scores[:-1].astype("f4")
            scores -= scores.max(1, keepdims=True)
            return (scores[np.arange(len(scores)), tokens[1:]] - np.log(np.exp(scores).sum(1))).tolist()

    def advance(step):
        with np.errstate(over="ignore", invalid="ignore"):
            next(step)

    pending = [None] * len(texts)
    steps = [reading(i, tokens) for i, tokens in enumerate(texts)]
    for layer in range(c.layers):
        tell(f"layer {layer + 1} of {c.layers}")
        list(pool.map(advance, steps))
        # No reader needs these projections again after the cache update.
        here.clear()
        if layer in c.expert_layers:
            # Each decoder now runs up to its second pause. Keep the order of the texts even if they arrive out of order.
            list(pool.map(advance, steps))
            x = np.concatenate(pending)
            scores = weight(f"{layer}.expert_router").times(x)
            result, _, _ = expert_answer(original, layer, x, scores, pool, products, texts=True, ranges=ranges)
            mixtures = np.split(result, np.cumsum(list(map(len, texts)))[:-1])
            del x, scores, result
            here.clear()
    return list(pool.map(of_tokens, enumerate(zip(steps, texts))))


def broken(mine, other):
    """(is a text broken, how many tokens are lost, from which one on). A chance that is no number is lost."""
    lost = np.flatnonzero(~(np.asarray(mine) >= np.asarray(other) - LOST))
    left = len(lost) - np.arange(len(lost))  # the lost ones from each of them on
    if (bad := (left >= LEAST) & (left >= SHARE * (len(mine) - lost))).any():
        return True, int(left[bad.argmax()]), int(lost[bad.argmax()])
    return False, len(lost), int(lost[0]) if len(lost) else None


def compare_texts(path, original, products, threads, tell=progress.part, ranges=None, *, tuned=False):
    """`products` is the check_products.Products of the file: it knows where the rows of every matrix lie."""
    return next(readings(path, original, products, threads, True, False, tell, ranges, tuned))[1]


def reading_work(by_text, sums):
    return " and ".join(filter(None, ("short texts in 20 kinds" if by_text else "", "120 short sums" if sums else "")))


def readings(path, original, products, threads, by_text, sums, tell=progress.part, ranges=None, tuned=False):
    name = "texts" if by_text else "sums"
    if sums and getattr(products.file, "only_on_a_gpu", False):
        if by_text:
            yield from readings(path, original, products, threads, True, False, tell, ranges, tuned)
        yield "sums", check_sums.not_run("The file allows only a GPU.")
        return
    try:
        for item in _readings(path, original, products, threads, by_text, sums, tell, ranges, tuned):
            yield item
            name = "sums"
    except (MemoryError, NotFinished):
        raise
    except Exception as why:
        if not sums:
            raise
        yield name, Line(False, f"Could not compare the {name} ({why}).")


def _readings(path, original, products, threads, by_text, sums, tell, ranges, tuned):
    """Read the prose and code first, then the sums, in one pass over each set of weights."""
    from .check_file import File
    from .check_original import in_own_process
    from .check_rounding import finer
    from .check_run import look_up
    from .errors import Refused

    samples = json.loads(TEXTS.read_text(encoding="utf-8")) if by_text else []
    cases = list(check_sums.questions()) if sums else []
    inputs = [text for _, text in samples]
    if sums:
        template = check_sums.template_of(products.file)
        for wordings in check_sums.FORMS.values():
            inputs.extend(check_sums.talks(template, cases, wordings))
    name = "texts" if by_text else "sums"
    try:
        cut, error = in_own_process(__name__, path, data=json.dumps(inputs))
    except NotFinished as why:
        yield name, not_finished(str(why), why.again)
        return
    if error:
        yield name, Line(False, f"the released runtime does not cut {len(inputs)} texts into tokens: {error}")
        return
    long = [(kind, text, tokens) for (kind, text), tokens in zip(samples, cut) if len(tokens) >= GIVEN + LEAST]
    if by_text and not long:
        yield "texts", Line(True, "not read: the tokenizer of the file makes too few tokens of these texts", {"shown": False})
        if not sums:
            return
    questions, forms, skipped = cut[len(samples):], [], None
    if sums:
        limit = min(LONGEST, original.config.cache) if original else LONGEST
        if hasattr(products.file, "decoder"):
            limit = min(limit, products.file.decoder.slots())
        for i, form in enumerate(check_sums.FORMS):
            kept, rows, why = check_sums.bounded(cases, questions[i * len(cases) : (i + 1) * len(cases)], limit)
            skipped = skipped or why
            if not why:
                forms.append((form, kept, rows))
        if not forms and not long:
            yield "sums", skipped
            return
    asked, kept, questions = forms[0] if forms else ("", [], [])
    tokens = [t for _, _, t in long] + [t for t, _, _ in questions]
    spans = [(a, b) for _, a, b in questions]
    file = products.file if products else File(path)
    table = tables(file)[0]
    clipping = None
    if products and getattr(file, "kv_scales", None):
        from .check_cache import Clipping

        clipping = Clipping(tuple(file.kv_scales.get(i, ()) for i in range(products.config.layers)))
    if original is not None:
        # A sum needs hidden states for the whole prompt but scores only for its answer.
        c = original.config
        if any(t < 0 or t >= c.vocab for _, _, rows in forms for row, _, _ in rows for t in row):
            yield "sums", Line(False, "A question contains a token outside the checkpoint vocabulary.")
            return
        count = sum(map(len, tokens))
        lengths = [len(t) for _, _, t in long] + [b - a for a, b in spans]
        scores = sum(sorted(lengths, reverse=True)[:threads])
        memory = 4 * (count * c.hidden + (c.hidden + scores) * c.vocab)
        progress.say(f"reading   {count:,} tokens per reader, about {memory:,} bytes for the hidden state, output matrix and scores alone")

    # Each question repeats much of the same prompt. Avoid reopening the checkpoint for every occurrence.
    @lru_cache(maxsize=512)
    def vector(token):
        return original.weights["embed"].rows(token, 1)

    try:
        with ThreadPoolExecutor(threads) as pool:
            def before(tokens, spans, ranges=None):
                return chances(original, lambda name: original.weights[name].rows(0, original.weights[name].shape[0]),
                               lambda ids: np.concatenate([vector(t) for t in ids]), tokens, pool,
                               lambda where: tell(f"the original, {where}"), ranges=ranges, answers=spans)

            first = before(tokens, spans, ranges)
            for form in forms[1:]:
                if form[2] == questions or check_sums.enough(questions, first[len(long):]):
                    break  # without a chat template both forms are the same text
                asked, kept, questions = form
                rows, spans = [t for t, _, _ in questions], [(a, b) for _, a, b in questions]
                first = [*first[: len(long)], *before(rows, spans)]
                tokens = [t for _, _, t in long] + rows
            vector.cache_clear()
            if tuned:
                from .check_model import with_file_vectors

                original = with_file_vectors(original, path)
            second = chances(original, lambda name: products.rows(name, 0, original.weights[name].shape[0]),
                             lambda ids: look_up(table, np.array(ids)), tokens, pool, lambda where: tell(f"the numbers of the file, {where}"), products, answers=spans,
                             **({"clipping": clipping} if clipping else {}))
    except Refused as why:
        if not sums:
            raise
        if long:
            yield "texts", Line(False, f"Could not compare the texts ({why}).")
        yield "sums", check_sums.not_run(f"The plain reader refused the comparison. {why}")
        return
    n, more = len(long), finer(file) if by_text else ""
    if long:
        kinds, texts, _ = zip(*long)
        line = judge(kinds, texts, [x[GIVEN - 1 :] for x in first[:n]], [x[GIVEN - 1 :] for x in second[:n]], more)
        if clipping:
            sentence = ", ".join(f"{row['clipped']:,} of {row['total']:,} {name}" for name, row in clipping.counts.items())
            line = line._replace(details=line.details | {"cache_clipping": clipping.counts}, sentence=line.sentence + f". The 8-bit cache cut off {sentence}")
        yield "texts", line
    if sums:
        yield "sums", check_sums.result(kept, questions, first[n:], second[n:], by_text, more, left_out=len(cases) - len(kept), asked=asked) if forms else skipped


def judge(kinds, texts, original, file, more=""):
    """`more` is what else to try when a text is broken."""
    found, gaps = [], {}
    for kind, text, other, mine in zip(kinds, texts, original, file):
        bad, lost, at = broken(mine, other)
        gaps.setdefault(kind, []).append(float(np.mean(np.subtract(mine, other))))
        if bad:
            found.append({"kind": kind, "text": text[:80], "lost": lost, "of": len(mine) - at, "from": at + GIVEN})
    by_kind = {kind: round(float(np.mean(x)), 3) for kind, x in gaps.items()}
    details = {"texts": len(texts), "broken": found, "less_likely_a_token": by_kind}
    if found:
        first = found[0]
        return Line(False, f"the numbers of the file lose the thread in {len(found)} of {len(texts)} texts, first in one in {first['kind']} that begins {first['text'][:40]!r}: "
                    f"from token {first['from']} on, {first['lost']} of {first['of']} are far less likely than with the original. "
                    f"Give more talks in {first['kind']} with --text{more}", details)
    worst, mean = sorted(by_kind, key=by_kind.get)[:3], float(np.mean([g for x in gaps.values() for g in x]))
    return Line(True, f"the numbers of the file read {len(texts)} short texts without losing the thread; a token is {abs(mean):.2f} "
                f"{'less' if mean < 0 else 'more'} likely than with the original in the mean (logarithm), and the lowest are "
                f"{', '.join(f'{k} {by_kind[k]:+.2f}' for k in worst)}. So few texts show only gross faults: let it read more before others get it", details)


def main(path):
    import litert_lm as lm

    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), max_num_tokens=512, cache_dir=cache) as engine:
        front = [] if engine.bos_token_id is None else [engine.bos_token_id]

        def cut(text):
            if isinstance(text, list):
                return check_sums.cut(engine.tokenize, front, text)
            return [*front, *engine.tokenize(text)][:LONGEST]

        print(json.dumps([cut(text) for text in json.load(sys.stdin)]))


if __name__ == "__main__":
    main(*sys.argv[1:])

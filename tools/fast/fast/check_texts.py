"""The lines "texts" and "sums" read their inputs together so that each layer is fetched once per batch.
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

from . import check_sums, original_side, progress, tiles
from .check_scores import Scores, score
from .check_file import Line, tables
from .check_products import expert_answer
from .check_stopped import NotFinished, not_finished
from .given import opened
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


def chances(original, rows, look_up, texts, pool, tell, products=None, ranges=None, *, answers=(), clipping=None):
    """For each text the logarithm of the chance of every token behind the first. rows(name) = the numbers of a matrix, look_up(tokens) = their
    vectors. All texts pass one layer together. With products, use the file's experts and its own choices.
    For the last len(answers) texts return the likeliest tokens in the answer spans instead of log chances."""
    limit = tiles.current.get().text
    if sum(map(len, texts)) > limit and len(texts) > 1:
        results, start = [], 0
        while start < len(texts):
            stop, count = start + 1, len(texts[start])
            while stop < len(texts) and count + len(texts[stop]) <= limit:
                count += len(texts[stop])
                stop += 1
            first = len(texts) - len(answers)
            spans = answers[max(start - first, 0):max(stop - first, 0)]
            results.extend(_batch(original, rows, look_up, texts[start:stop], pool, tell, products, ranges, spans, clipping))
            start = stop
        return results
    return _batch(original, rows, look_up, texts, pool, tell, products, ranges, answers, clipping)


def questions(texts, spans):
    """Share identical prefixes within a bounded group of short sums.
    A node is a token and its entire preceding path. Its rotary position is
    its depth and its mask sees only that path, including the node itself."""
    start = 0
    while start < len(texts):
        stop, count = start + 1, len(texts[start])
        while stop < len(texts) and count + len(texts[stop]) <= LONGEST:
            count += len(texts[stop])
            stop += 1
        nodes, tokens, positions, parents, wanted = {}, [], [], [], []
        for i in range(start, stop):
            a, b = spans[i]
            parent = -1
            for position, token in enumerate(texts[i][:b - 1]):
                key = parent, token
                if key not in nodes:
                    nodes[key] = len(tokens)
                    tokens.append(token)
                    positions.append(position)
                    parents.append(parent)
                parent = nodes[key]
                if position >= a - 1:
                    wanted.append(parent)
        mask = np.eye(len(tokens), dtype=bool)
        for i, parent in enumerate(parents):
            if parent >= 0:
                mask[i, :i] = mask[parent, :i]
        yield tokens, np.array(positions), mask, Scores(span=wanted)
        start = stop


def _batch(original, rows, look_up, texts, pool, tell, products, ranges, answers, clipping):
    """Read one bounded group, sharing clipping counts with the rest of the reading."""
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
    # State updates and position windows assume consecutive tokens. Keep
    # the complete inputs for the range and cache clipping measurements.
    share = (len(answers) > 1 and not ranges and not clipping and not c.expert_layers
             and not c.conv_layers and not c.parts and not c.window_layers)
    readers = []

    def reading(index, tokens, places, mask, reader):
        readers.append(reader)

        def request(x):
            pending[index] = np.asarray(x, "f4")
            return lambda: mixtures[index]

        def own(name):
            if name == "head":
                return reader
            return request if name.endswith(".moe") else weight(name)

        return decoder(c, own, look_up(tokens), places, places, mask, None, None, attention=np.float32,
                       history=before_a_text(c), between_layers=not getattr(c, "expert_layers", ()), observe=clipping.observe if clipping else None)

    def advance(step):
        with np.errstate(over="ignore", invalid="ignore"):
            next(step)

    pending = [None] * len(texts)
    steps = []
    for i, tokens in enumerate(texts[:ordinary] if share else texts):
        if i < ordinary:
            reader = Scores(tokens[1:], slice(None, -1))
        else:
            a, b = answers[i - ordinary]
            reader = Scores(span=slice(a - 1, b - 1))
        steps.append(reading(i, tokens, np.arange(len(tokens)), np.tri(len(tokens), dtype="?"), reader))
    if share:
        for group in questions(texts[ordinary:], answers):
            steps.append(reading(len(steps), *group))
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
            if hasattr(original, "expert_answer"):
                result = original.expert_answer(layer, x, scores, pool)
            else:
                result, _, _ = expert_answer(original, layer, x, scores, pool, products, texts=True, ranges=ranges)
            mixtures = np.split(result, np.cumsum(list(map(len, texts)))[:-1])
            del x, scores, result
            here.clear()
    if not texts:
        return []
    list(pool.map(advance, steps))
    here.clear()
    if ranges:
        ranges.tokens += sum(map(len, texts))
    if hasattr(rows, "head"):
        read_head, vocab = rows.head, c.vocab
    else:
        # Callers with an in-memory matrix supply only a whole-row accessor.
        head = rows("head")
        read_head, vocab = lambda start, n: head[start:start+n], len(head)
    results = score(readers, read_head, vocab, getattr(c, "logit_scale", 1.), pool,
                    bias=weight("head_bias") if getattr(c, "head_bias", False) else None, cap=getattr(c, "logit_cap", 0.))
    if share:
        picks = np.concatenate(results[ordinary:])
        results[ordinary:] = np.split(picks, np.cumsum([b - a for a, b in answers])[:-1])
    return [v.tolist() for v in results]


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


def readings(path, original, products, threads, by_text, sums, tell=progress.part, ranges=None, tuned=False, *, tokenizer=None):
    name = "texts" if by_text else "sums"
    if sums and getattr(products.file, "only_on_a_gpu", False):
        if by_text:
            yield from readings(path, original, products, threads, True, False, tell, ranges, tuned, tokenizer=tokenizer)
        yield "sums", check_sums.not_run("The file allows only a GPU.")
        return
    try:
        for item in _readings(path, original, products, threads, by_text, sums, tell, ranges, tuned, tokenizer):
            yield item
            name = "sums"
    except (MemoryError, NotFinished):
        raise
    except Exception as why:
        if not sums:
            raise
        yield name, Line(False, f"Could not compare the {name} ({why}).")


def _readings(path, original, products, threads, by_text, sums, tell, ranges, tuned, tokenizer):
    """Read prose, code and sums in batches. The original can try a second wording."""
    from .check_file import File
    from .check_original import in_own_process
    from .check_rounding import finer
    from .check_run import look_up
    from .errors import Refused
    from .reading import PlainRefused

    samples = json.loads(TEXTS.read_text(encoding="utf-8")) if by_text else []
    cases = list(check_sums.questions()) if sums else []
    inputs = [text for _, text in samples]
    if sums:
        template = check_sums.template_of(products.file)
        for wordings in check_sums.FORMS.values():
            inputs.extend(check_sums.talks(template, cases, wordings))
    name = "texts" if by_text else "sums"
    try:
        cut, error = in_own_process(__name__, tokenizer or path, data=json.dumps(inputs))
    except NotFinished as why:
        yield name, not_finished(str(why), why.again)
        return
    if error:
        yield name, Line(False, f"the released runtime does not cut {len(inputs)} texts into tokens: {error}")
        return
    if original:
        c = original.config
        room = opened(c.cache)
        limit = room if room != c.cache else c.learned_positions
        if limit:
            cut[:len(samples)] = [tokens[:limit] for tokens in cut[:len(samples)]]
    long = [(kind, text, tokens) for (kind, text), tokens in zip(samples, cut) if len(tokens) >= GIVEN + LEAST]
    if by_text and not long:
        yield "texts", Line(True, "not read: the tokenizer of the file makes too few tokens of these texts", {"shown": False})
        if not sums:
            return
    questions, forms, skipped = cut[len(samples):], [], None
    if sums:
        limit = min(LONGEST, opened(original.config.cache)) if original else LONGEST
        if hasattr(products.file, "decoder"):
            limit = min(limit, opened(products.file.decoder.slots()))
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
        if tokenizer:
            from .check_memory import estimate

            estimate(original, threads, count, "texts and sums" if by_text and sums else name)
        tile = tiles.current.get()
        memory = 4 * (min(count, tile.text) * c.hidden + (c.hidden + threads * tile.tokens) * min(c.vocab, tile.rows(c.hidden)))
        progress.say(f"reading   {count:,} tokens per reader, about {memory:,} bytes for the hidden state, output matrix and scores alone")

    # Each question repeats much of the same prompt. Avoid reopening the checkpoint for every occurrence.
    @lru_cache(maxsize=512)
    def vector(token):
        return original.weights["embed"].rows(token, 1)

    try:
        with ThreadPoolExecutor(threads) as pool:
            def before(tokens, spans, ranges=None):
                def rows(name):
                    return original.weights[name].rows(0, original.weights[name].shape[0])

                rows.head = lambda start, n: original.weights["head"].rows(start, n)

                def read(tokens, spans):
                    return chances(original, rows,
                                   lambda ids: np.concatenate([vector(t) for t in ids]), tokens, pool,
                                   lambda where: tell(f"the original, {where}"), ranges=ranges, answers=spans)

                return read(tokens, spans) if ranges else original_side.answered(read, tokens, spans)

            first = before(tokens, spans, ranges)
            for form in forms[1:]:
                if form[2] == questions or check_sums.enough(questions, first[len(long):]):
                    break  # without a chat template both forms are the same text
                asked, kept, questions = form
                rows, spans = [t for t, _, _ in questions], [(a, b) for _, a, b in questions]
                first = [*first[: len(long)], *before(rows, spans, ranges)]
                tokens = [t for _, _, t in long] + rows
            vector.cache_clear()
            if tuned:
                from .check_model import with_file_vectors

                original = with_file_vectors(original, path)
            def stored(name):
                return products.rows(name, 0, original.weights[name].shape[0])

            stored.head = lambda start, n: products.rows("head", start, n)
            second = chances(original, stored,
                             lambda ids: look_up(table, np.array(ids)), tokens, pool, lambda where: tell(f"the numbers of the file, {where}"), products, answers=spans,
                             **({"clipping": clipping} if clipping else {}))
    except (PlainRefused, Refused) as why:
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
        if n < len(samples):
            line = line._replace(details=line.details | {"short_texts": len(samples) - n})
        yield "texts", line
    if sums:
        yield "sums", check_sums.result(kept, questions, first[n:], second[n:], by_text, more, left_out=len(cases) - len(kept), asked=asked) if forms else skipped


def judge(kinds, texts, original, file, more=""):
    """`more` is what else to try when a text is broken."""
    found, gaps = [], {}
    for kind, text, other, mine in zip(kinds, texts, original, file):
        if not np.isfinite(other).all():
            return not_finished(f"The original gave a non-finite score in {kind}. Check the checkpoint.")
        if not np.isfinite(mine).all():
            at = int(np.flatnonzero(~np.isfinite(mine))[0]) + GIVEN
            return Line(False, f"The file gave a non-finite score at token {at} in {kind}.", {"kind": kind, "token": at})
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
    from .reading import runtime_room

    room = runtime_room(path, 512)
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), max_num_tokens=room, cache_dir=cache) as engine:
        front = [] if engine.bos_token_id is None else [engine.bos_token_id]

        def cut(text):
            if isinstance(text, list):
                return check_sums.cut(engine.tokenize, front, text)
            return [*front, *engine.tokenize(text)][:LONGEST]

        print(json.dumps([cut(text) for text in json.load(sys.stdin)]))


if __name__ == "__main__":
    main(*sys.argv[1:])

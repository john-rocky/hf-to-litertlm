"""The line "texts" for a file whose weights were rounded with a text: does it lose the thread in a text that it reads?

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
from pathlib import Path
from threading import Lock

import numpy as np

from . import progress
from .check_file import Line, tables
from .check_stopped import NotFinished, not_finished
from .reference import before_a_text, decoder

TEXTS = Path(__file__).with_name("texts.json")  # [language, text]
GIVEN, LONGEST = 24, 400  # tokens of a text that are not judged, and that are read
LOST, LEAST, SHARE = 3.0, 10, 0.2


class Held:
    """A whole matrix in memory, as reference.decoder wants it."""

    def __init__(self, numbers):
        self.numbers = np.ascontiguousarray(numbers, "f4")

    def times(self, x):
        return np.asarray(x, "f4") @ self.numbers.T


def chances(original, rows, look_up, texts, pool, tell):
    """For each text the logarithm of the chance of every token behind the first. rows(name) = the numbers of a matrix, look_up(tokens) = their
    vectors. All texts pass one layer, then the matrices of the next one are read."""
    c, here, lock = original.config, {}, Lock()

    def weight(name):
        if name in original.vectors:
            return np.frombuffer(original.vectors[name].codes(0, 1), "<f4")
        with lock:
            if name not in here:
                here[name] = rows(name) if name in ("cos", "sin") else Held(rows(name))
            return here[name]

    def reading(tokens):
        n, places = len(tokens), np.arange(len(tokens))
        empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")
        return decoder(c, weight, look_up(tokens), places, places, np.tri(n, dtype="?"), lambda layer, q: empty.copy(), lambda layer: empty.copy(), attention=np.float32,
                       history=before_a_text(c))

    def of_tokens(pair):
        with np.errstate(over="ignore", invalid="ignore"):
            step, tokens = pair
            scores = next(step)[:-1].astype("f4")
            scores -= scores.max(1, keepdims=True)
            return (scores[np.arange(len(scores)), tokens[1:]] - np.log(np.exp(scores).sum(1))).tolist()

    def advance(step):
        with np.errstate(over="ignore", invalid="ignore"):
            next(step)

    steps = [reading(tokens) for tokens in texts]
    for layer in range(c.layers):
        tell(f"layer {layer + 1} of {c.layers}")
        list(pool.map(advance, steps))
        for name in [name for name in here if not name.startswith(f"{layer}.")]:
            del here[name]
    return list(pool.map(of_tokens, zip(steps, texts)))


def broken(mine, other):
    """(is a text broken, how many tokens are lost, from which one on). A chance that is no number is lost."""
    lost = np.flatnonzero(~(np.asarray(mine) >= np.asarray(other) - LOST))
    left = len(lost) - np.arange(len(lost))  # the lost ones from each of them on
    if (bad := (left >= LEAST) & (left >= SHARE * (len(mine) - lost))).any():
        return True, int(left[bad.argmax()]), int(lost[bad.argmax()])
    return False, len(lost), int(lost[0]) if len(lost) else None


def compare_texts(path, original, products, threads, tell=progress.part):
    """`products` is the check_products.Products of the file: it knows where the rows of every matrix lie."""
    from .check_file import File
    from .check_original import in_own_process
    from .check_rounding import finer
    from .check_run import look_up

    kinds, texts = zip(*json.loads(TEXTS.read_text(encoding="utf-8")))
    try:
        cut, error = in_own_process(__name__, path, data=json.dumps(texts))
    except NotFinished as why:
        return not_finished(str(why), why.again)
    if error:
        return Line(False, f"the released runtime does not cut {len(texts)} texts into tokens: {error}")
    long = [x for x in zip(kinds, texts, cut) if len(x[2]) >= GIVEN + LEAST]
    if not long:
        return Line(True, "not read: the tokenizer of the file makes too few tokens of these texts", {"shown": False})
    kinds, texts, cut = zip(*long)
    table = tables(File(path))[0]
    with ThreadPoolExecutor(threads) as pool:
        first = chances(original, lambda name: original.weights[name].rows(0, original.weights[name].shape[0]),
                        lambda tokens: np.concatenate([original.weights["embed"].rows(t, 1) for t in tokens]), cut, pool, lambda where: tell(f"the original, {where}"))
        second = chances(original, lambda name: products.rows(name, 0, original.weights[name].shape[0]),
                         lambda tokens: look_up(table, np.array(tokens)), cut, pool, lambda where: tell(f"the numbers of the file, {where}"))
    return judge(kinds, texts, [x[GIVEN - 1 :] for x in first], [x[GIVEN - 1 :] for x in second], finer(File(path)))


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
                    f"from token {first['from']} on, {first['lost']} of {first['of']} are far less likely than with the original. Give more talks in {first['kind']} with --text{more}", details)
    worst, mean = sorted(by_kind, key=by_kind.get)[:3], float(np.mean([g for x in gaps.values() for g in x]))
    return Line(True, f"the numbers of the file read {len(texts)} short texts without losing the thread; a token is {abs(mean):.2f} {'less' if mean < 0 else 'more'} likely than with the original in the "
                f"mean (logarithm), and the lowest are {', '.join(f'{k} {by_kind[k]:+.2f}' for k in worst)}. So few texts show only gross faults: let it read more before others get it", details)


def main(path):
    import litert_lm as lm

    from .check_file import File
    from .check_text import Vocabulary

    front = Vocabulary(File(path)).beginning
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), max_num_tokens=512, cache_dir=cache) as engine:
        print(json.dumps([[*front, *engine.tokenize(text)][:LONGEST] for text in json.load(sys.stdin)]))


if __name__ == "__main__":
    main(*sys.argv[1:])

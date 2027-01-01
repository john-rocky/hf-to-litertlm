"""CPU trial. Pass ready local checkpoint directories as arguments."""
import argparse
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fast import cpu_budget, tiles
from fast.check_agreement import next_scores
from fast.check_template import tokens_of
from fast.check_text import TEXT
from fast.output_bits import Trial
from fast.quantize import rounded
from fast.read_hf import read_model
from fast.reading import numbers_of

SPANISH = """Cuando llegamos a la estación ya había salido el último tren. El jefe nos explicó que el próximo saldría por la mañana, a las siete y cuarto. Decidimos buscar una habitación para pasar la noche. Al otro lado de la plaza había un pequeño hotel con ventanas azules y una terraza llena de plantas. La señora que nos recibió nos preguntó si queríamos cenar. Nos sentamos en una mesa junto a la ventana y pedimos sopa de verduras, pan y queso. Mientras comíamos empezó a llover. Al cabo de unos minutos vimos que un hombre cruzaba la plaza corriendo. Llevaba un paraguas rojo en una mano y una maleta muy pequeña en la otra."""
CODE = """from collections import defaultdict
from pathlib import Path


def index_words(folder):
    files = defaultdict(set)
    for path in Path(folder).glob("*.txt"):
        with path.open(encoding="utf-8") as source:
            for line in source:
                for word in line.lower().split():
                    files[word].add(path.name)
    return files


def common_words(first, second):
    left = index_words(first)
    right = index_words(second)
    for word in sorted(left.keys() & right.keys()):
        yield word, len(left[word]), len(right[word])


if __name__ == "__main__":
    for word, a, b in common_words("train", "test"):
        print(word, a, b)
"""


def packed_scores(x, targets, weights, matrices, scale):
    """Check the rule independently. Normalize first, then read the packed rows again for KL."""
    tile = tiles.current.get()
    vocab, width = weights.shape
    rows = tile.rows(width)
    shape = 3, len(x)
    z = np.full(shape, -np.inf)
    best = np.full(shape, -np.inf)
    winners = np.zeros(shape, int)
    actual = np.full(shape, np.nan)
    kl = np.zeros((2, len(x)))

    def projections():
        for first in range(0, vocab, rows):
            count = min(rows, vocab - first)
            options = [weights.rows(first, count), *(numbers_of(m, first, count) for m in matrices)]
            for start in range(0, len(x), tile.tokens):
                span = slice(start, start + tile.tokens)
                yield first, span, np.stack([x[span] @ w.T * scale for w in options]).astype("f8")

    for first, span, values in projections():
        high = values.max(2)
        np.copyto(winners[:, span], first + values.argmax(2), where=high > best[:, span])
        np.maximum(high, best[:, span], out=best[:, span])
        z[:, span] = np.logaddexp(z[:, span], np.logaddexp.reduce(values, axis=2))
        ids = targets[span] - first
        at = np.flatnonzero((ids >= 0) & (ids < values.shape[2]))
        actual[:, span.start + at] = values[:, at, ids[at]]
    for _, span, values in projections():
        logs = values - z[:, span, None]
        kl[:, span] += (np.exp(logs[:1]) * (logs[:1] - logs[1:])).sum(2)
    losses = z - actual
    return winners[1:] != winners[:1], losses[1:] - losses[:1], kl


def trial(original, threads):
    c = original.config
    texts = tokens_of(original.folder, c, None, [TEXT, SPANISH, CODE])
    hidden, targets = [], []
    for tokens in texts:
        if len(tokens) < 128 or c.cache < 128:
            raise ValueError("This trial needs 128 tokens per text and room for all of them.")
        start = time.monotonic()
        head = Trial([tokens])
        next_scores(original, head.tokens, threads, head=head)
        hidden.append(head.hidden[:-1])
        targets.extend(head.tokens[1:])
        print("decoder seconds", time.monotonic() - start)

    weights = original.weights["head"]
    with ThreadPoolExecutor(threads) as pool:
        matrices = [dict(rounded({"head": weights}, 4, pool, output=b))["head"] for b in (4, 8)]
        changes, loss, kl = packed_scores(np.concatenate(hidden), np.asarray(targets), weights, matrices, c.logit_scale)
    for i, bits in enumerate((4, 8)):
        for name, a in zip(("en", "es", "py"), range(0, len(targets), 127), strict=True):
            print(bits, name, "predictions, changed, loss rise, KL")
            for n in (15, 31, 63, 127):
                span = slice(a, a + n)
                print(n, changes[i, span].sum(), round(loss[i, span].mean().item(), 5), round(kl[i, span].mean().item(), 5))


def timing(original, threads):
    """Time the plain selection including its scale search, without writing a file."""
    from fast.metadata import describe

    sections = describe(original.folder, original.config)[0]
    passage, = tokens_of(original.folder, original.config, None, [TEXT])
    plan = SimpleNamespace(original=original, reader=None, sections=sections, passage=passage, form={"decode": {}})
    args = SimpleNamespace(threads=threads, no_test=True, rounding="plain", table=8, output_bits=4,
                           origin={"made_with": "model --bits 4 --output-bits 4 --table 8"})
    report = {}
    with ThreadPoolExecutor(threads) as pool:
        matrices = dict(rounded({key: original.weights[key] for key in ("embed", "head")}, 4, pool))
        start = time.process_time()
        print(Trial(None).choose(args, plan, matrices, pool, report))
        print(threads, report["output_choice"])
        print("CPU seconds", time.process_time() - start, "peak KiB (Linux)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=int, choices=range(1, 5), metavar="THREADS", help="time the actual selector instead")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for folder in args.folders:
        if (folder / "READY").is_file():
            original = read_model(folder)
            tied = original.weights["head"] is original.weights["embed"]
            print(original.kind, original.config.vocab, original.config.hidden, tied)
            plan = cpu_budget.Plan(original.config, [16], tied=tied, checking=False, auto_output=True)
            threads = cpu_budget.install(plan, args.time or 4)["threads"]
            (timing if args.time else trial)(original, threads)

"""The line "agreement" for a file that was made from an original model: at how many places of an ordinary text does the file pick the
same next word as the original?

The original is computed here, in 32-bit floats, from its own weights and with the plain decoder of reference.py. The file answers in the
released runtime on a CPU, in a process of its own, and reads the text with the tokenizer that it holds.

Rounding alone changes some of the words, and a small fault in the graph changes no more: with two heads exchanged in one layer a file
of 8 bits still agreed at 75 of 97 places, and a right one of 4 bits at 67. So this line only refuses what no rounding does, such as q
and k exchanged (36 of 97). Faults of the graph are the business of the line logits, which leaves the rounding out.

    python -m fast.check_agreement FILE THREADS LENGTH        prints the text as tokens and the file's next word at each place, as JSON"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .check_file import File, Line
from .check_stopped import not_finished, was_stopped, why_stopped
from .check_text import TEXT, Vocabulary
from .reference import decoder

PLACES = 96
FIRST = 24  # so many tokens stand in front of the first place
FEWEST = 30  # places; fewer show nothing
SPARE = 8  # places of the context that stay free
FLOOR = 0.5  # of the places: a choice, set well below what right files of small models reach
ROWS = 1024  # rows of a matrix that a thread takes at once


def compare_agreement(path, original, threads, products=None):
    """`original` is a read_hf.Original. `products`: see check_products.py."""
    from .check_original import error_line

    length = min(2 * PLACES + FIRST, original.config.cache - SPARE)
    if length < FIRST + 2 * FEWEST:
        return Line(True, f"not compared: a text of {FIRST + 2 * FEWEST} tokens has no room in this file", {"shown": False})
    command = [sys.executable, "-m", __name__, str(Path(path).resolve()), str(threads), str(length)]
    for _ in range(2):
        done = subprocess.run(command, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        if not was_stopped(done.returncode, done.stderr):
            break
    found = next((json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")), None)
    if done.returncode or not found:
        reason = error_line(done.stderr)[:200]
        text = f"the runtime does not get through the file: {reason} (exit {done.returncode})"
        return not_finished(why_stopped(done.stderr, text)) if was_stopped(done.returncode, done.stderr) else Line(False, text)
    if len(found["picks"]) < FEWEST:
        text = f"Next-token agreement was skipped. The passage has too few token-preserving split points ({len(found['picks'])} found, {FEWEST} needed)."
        return Line(True, text, {"found": len(found["picks"]), "shown": False})
    vocabulary, picks = Vocabulary(File(path)), found["picks"]
    tokens = vocabulary.beginning + found["tokens"]  # the runtime puts this one in front by itself
    places = [len(vocabulary.beginning) + place for place in found["places"]]
    wanted = next_scores(original, tokens, threads, products)[[place - 1 for place in places]].argmax(1).tolist()
    same = sum(pick.strip() == ("" if word in vocabulary.special.values() else vocabulary.text(word) or "").strip() for word, pick in zip(wanted, picks))
    details = {"places": len(places), "same": same, "floor": FLOOR}
    text = f"the file picks the same next word as the original at {same} of {len(places)} places of an English text"
    return Line(same >= FLOOR * len(places), text + ("" if same >= FLOOR * len(places) else f"; rounding alone leaves far more than {FLOOR:.0%}"), details)


class Matrix:
    """A matrix of the original as reference.decoder wants it."""

    def __init__(self, name, weight, pool, products):
        self.name, self.weight, self.pool, self.products = name, weight, pool, products

    def times(self, x):
        x, rows = np.asarray(x, "f4"), self.weight.shape[0]

        def some(start):
            weights = self.weight.rows(start, min(ROWS, rows - start))
            y = x @ weights.T
            if self.products:
                self.products.add(self.name, start, weights, x, y)
            return y

        return np.concatenate(list(self.pool.map(some, range(0, rows, ROWS))), -1)


def next_scores(original, tokens, threads, products=None):
    """The scores of the next token behind each token, [tokens, vocabulary]."""
    c, n = original.config, len(tokens)
    empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")
    with ThreadPoolExecutor(threads) as pool:

        def weight(name):
            if name in original.vectors:
                return np.frombuffer(original.vectors[name].codes(0, 1), "<f4")
            return Matrix(name, original.weights[name], pool, products)

        vectors = np.concatenate([original.weights["embed"].rows(token, 1) for token in tokens])
        places = np.arange(n)
        steps = decoder(c, weight, vectors, places, places, np.tri(n, dtype="?"), lambda layer, q: empty.copy(), lambda layer: empty.copy())
        with np.errstate(over="ignore"):  # exp of a large number, whose inverse is the 0 that is wanted
            for last in steps:
                pass
    return last


def pieces(tokenize, detokenize, tokens):
    """[(start, end)]: where a text can be cut so that each piece, read by itself, becomes the same tokens again. Some tokenizers begin every
    text as a new word; there a piece can not start in the middle of one, so what is left has to stay the same as well."""
    same = lambda start, end: start == end or tokenize(detokenize(tokens[start:end])) == tokens[start:end]
    found, start = [], 0
    for end in range(FIRST, len(tokens) + 1):
        if end >= start + 2 and same(start, end) and same(end, len(tokens)):
            found.append((start, end))
            start = end
    return found


def main(path, threads, length):
    import litert_lm as lm

    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(
        path, backend=lm.Backend.CPU(thread_count=int(threads)), max_num_tokens=512, cache_dir=cache, enable_ynnpack=False
    ) as engine:
        tokens = engine.tokenize(TEXT)[: int(length)]
        places, picks = [], []
        with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=1) as base:
            for start, end in pieces(engine.tokenize, engine.detokenize, tokens):
                base.run_prefill([engine.detokenize(tokens[start:end])])
                with base.clone() as copy:
                    picks.append(copy.run_decode().texts[0])
                places.append(end)
        print(json.dumps({"tokens": tokens, "places": places, "picks": picks}))


if __name__ == "__main__":
    main(*sys.argv[1:])

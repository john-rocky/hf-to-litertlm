"""The line "agreement" for a file that was made from an original model: at how many places of an ordinary text does the file pick the
same next-token text as the original? We strip whitespace. Special tokens can give empty text.

The original is computed here, in 32-bit floats, from its own weights and with the plain decoder of reference.py. The file answers in the
released runtime on a CPU, in a process of its own, and reads the text with the tokenizer that it holds.

Rounding alone changes some of the words, and a small fault in the graph changes no more: with two heads exchanged in one layer a file
of 8 bits still agreed at 75 of 97 places, and a right one of 4 bits at 67. So this line only refuses what no rounding does, such as q
and k exchanged (36 of 97). Faults of the graph are the business of the line logits, which leaves the rounding out.

A model with running states (a convolution, linear attention) is asked anew, from the first token on, for every place. The runtime lets a copy of a talk
work on the states of the first one until the two differ, and a state can not go back: a token that only the copy read would stay in it.

    python -m fast.check_agreement FILE THREADS LENGTH [some|others]        prints the text as tokens and the file's next-token text at each place, as JSON"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .passes import needs_ynnpack
from .check_file import File, Line
from .check_stopped import NotFinished, not_finished, run_checked
from .check_text import TEXT, Vocabulary
from .reference import before_a_text, decoder

PLACES = 96
FIRST = 24  # so many tokens stand in front of the first place
FEWEST = 30  # places; fewer show nothing
ANEW = 40  # places at which a model with running states is asked, because each of them reads the text from its beginning
SURE = 0.6  # of these places; where fewer agree, all the others are asked too, so that chance does not decide
SPARE = 8  # places of the context that stay free
FLOOR = 0.5  # of the places: a choice, set well below what right files of small models reach
ROWS = 1024  # rows of a matrix that a thread takes at once


def asked(path, threads, length, *which):
    """What the runtime picks behind so many beginnings of the text (see main), or the line that tells why it did not get through."""
    from .check_original import error_line

    try:
        done = run_checked(subprocess.run, [sys.executable, "-m", __name__, str(Path(path).absolute()), str(threads), str(length), *which],
                           repeat=True, capture_output=True, cwd=Path(__file__).resolve().parents[1])
    except NotFinished as why:
        return not_finished(str(why), why.again)
    if not done.returncode:
        if found := next((json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")), None):
            return found
    text = f"the runtime does not get through the file: {error_line(done.stderr)[:200]} (exit {done.returncode})"
    return Line(False, text)


def compare_agreement(path, original, threads, products=None):
    """`original` is a read_hf.Original. `products`: see check_products.py."""
    length = min(2 * PLACES + FIRST, original.config.cache - SPARE)
    if length < FIRST + 2 * FEWEST:
        return Line(True, f"not compared: a text of {FIRST + 2 * FEWEST} tokens has no room in this file", {"shown": False})
    states = bool(original.config.conv_layers)
    found = asked(path, threads, length, *(["some"] if states else []))
    if isinstance(found, Line):
        return found
    if len(found["picks"]) < FEWEST:
        text = f"Next-token agreement was skipped. The passage has too few token-preserving split points ({len(found['picks'])} found, {FEWEST} needed)."
        return Line(True, text, {"found": len(found["picks"]), "shown": False})
    vocabulary = Vocabulary(File(path))
    tokens = vocabulary.beginning + found["tokens"]  # the runtime puts this one in front by itself
    likeliest = next_scores(original, tokens, threads, products).argmax(1)

    def agree(found):
        wanted = [int(likeliest[len(vocabulary.beginning) + place - 1]) for place in found["places"]]
        words = ["" if word in vocabulary.special.values() else vocabulary.text(word) or "" for word in wanted]
        return sum(pick.strip() == word.strip() for word, pick in zip(words, found["picks"], strict=True))

    same, places = agree(found), len(found["places"])
    if states and same < SURE * places:
        more = asked(path, threads, length, "others")
        if isinstance(more, Line):
            return more
        same, places = same + agree(more), places + len(more["places"])
    details = {"places": places, "same": same, "floor": FLOOR}
    text = f"stripped next-token text agrees with the original at {same} of {places} places of an English text"
    return Line(same >= FLOOR * places, text + ("" if same >= FLOOR * places else f"; rounding alone leaves far more than {FLOOR:.0%}"), details)


class Matrix:
    """A matrix of the original as reference.decoder wants it."""

    def __init__(self, name, weight, pool, products):
        self.name, self.weight, self.pool, self.products = name, weight, pool, products

    def times(self, x):
        x, rows = np.asarray(x, "f4"), self.weight.shape[0]
        shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])

        def some(start):
            weights = self.weight.rows(start, min(ROWS, rows - start))
            y = x @ weights.T
            if self.products:
                self.products.add(self.name, start, weights, x, y)
            return y

        return np.concatenate(list(self.pool.map(some, range(0, rows, ROWS))), -1).reshape(*shape, rows)


def next_scores(original, tokens, threads, products=None):
    """The scores of the next token behind each token, [tokens, vocabulary]."""
    from .check_products import expert_answer

    c, n = products.config if products else original.config, len(tokens)
    empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")
    with ThreadPoolExecutor(threads) as pool:

        def mixture(layer, x):
            p = layer + ".expert_"
            x = x.astype("f4")
            scores = weight(p + "router").times(x)
            if products:
                return products.experts(int(layer), x, scores, pool)
            return expert_answer(original, int(layer), x, scores, pool)[0]

        def weight(name):
            if name.endswith(".moe"):
                return lambda x: mixture(name.removesuffix(".moe"), x)
            if name in original.vectors:
                return np.frombuffer(original.vectors[name].codes(0, 1), "<f4")
            return Matrix(name, original.weights[name], pool, products)

        vectors = np.concatenate([original.weights["embed"].rows(token, 1) for token in tokens])
        places = np.arange(n)
        steps = decoder(c, weight, vectors, places, places, np.tri(n, dtype="?"), lambda layer, q: empty.copy(), lambda layer: empty.copy(),
                        history=before_a_text(c), between_norm="between_norm" if "between_norm" in original.vectors else "norm")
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


def some(ends):
    """At most ANEW of them, evenly spread."""
    n = min(len(ends), ANEW)
    return [ends[i * len(ends) // n] for i in range(n)]


def main(path, threads, length, which=None):
    """`which`: a model with running states reads the text anew for each place; "some" of them, or all the "others"."""
    import litert_lm as lm
    from .prompt_graphs import Pace, opened, room_for, sizes_of

    sizes, slots = sizes_of(path)
    room = room_for(sizes, opened(slots) if slots else None, 512)
    shortest, work = min(sizes.values()), Pace(sizes, room).work
    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(
        path, backend=lm.Backend.CPU(thread_count=int(threads)), max_num_tokens=room,
        cache_dir=cache, enable_ynnpack=needs_ynnpack(path)
    ) as engine:
        tokens = engine.tokenize(TEXT)[: int(length)]
        places, picks, cuts = [], [], pieces(engine.tokenize, engine.detokenize, tokens)
        session = lambda: engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=1)
        text = lambda a, b: engine.detokenize(tokens[a:b])
        same = lambda a, b: engine.tokenize(text(a, b)) == tokens[a:b]

        def anew(end):
            # Even the padding must fit. Leave room for the last call and a possible start token.
            with session() as own:
                if max(work(end), work(end + 1)) <= room and same(0, end):
                    own.run_prefill([text(0, end)])
                else:
                    low, high = max(1, end - shortest), min(end - 1, room - shortest - 1)
                    for at in range(high, low - 1, -1):
                        if same(0, at) and same(at, end):
                            own.run_prefill([text(0, at)])
                            own.run_prefill([text(at, end)])
                            break
                    else:  # keep the token boundaries even if no two pieces suffice
                        for a, b in cuts:
                            own.run_prefill([text(a, b)])
                            if b == end:
                                break
                return own.run_decode().texts[0]

        ends = [end for _, end in cuts if same(0, end)] if which else []
        first = some(ends)
        for end in first if which == "some" else [end for end in ends if end not in first]:
            picks.append(anew(end))
            places.append(end)
        with session() as base:
            replay = False
            for start, end in () if which else cuts:
                if replay or start + 1 + work(end - start) > room:
                    replay = True
                    picks.append(anew(end))
                else:
                    base.run_prefill([text(start, end)])
                    with base.clone() as copy:
                        picks.append(copy.run_decode().texts[0])
                places.append(end)
        print(json.dumps({"tokens": tokens, "places": places, "picks": picks}))


if __name__ == "__main__":
    main(*sys.argv[1:])

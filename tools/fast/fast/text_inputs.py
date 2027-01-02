"""Sum the outer products of clipped input vectors for each projection group.

This sum says which columns of a matrix are used much, and which of them move together. A rounding needs no more than that to know what an
error in one column costs, and how the columns behind it can make it good (see by_inputs.py).

The original goes through memory layer by layer: all pieces of the text pass one layer, then the next one is read. The text is in
sample_text.json: questions and first answers of people, about a third of them with code, from the data set OpenAssistant oasst2 (Apache
License 2.0); sample_text_source.json names each message. They are read in the chat template of the model, because that is how the file will be
used. A user can give other talks (--text). sample_text_ko_ar.json is such a file: the same talks and 42 more, in Korean and in Arabic, from oasst2
and from CohereLabs aya_dataset (Apache License 2.0 too); sample_text_ko_ar_source.json names them.

With one scale a row the file can lose more in languages that the text does not hold, and talks in all languages are not always enough. One
scale for 128 weights can be the better choice there."""
import json
import time
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import BoundedSemaphore, Event, Lock

import numpy as np

from .chat_template import TemplateError
from .errors import Unusable
from .expert_inputs import LAYERS, Layer
from .quantize import finite_rows
from .reference import before_a_text, decoder

SAMPLE = Path(__file__).with_name("sample_text.json")
LONG, PIECES = 512, 96  # tokens of a piece, and how many pieces are read
MOST, MANY = 192, 1152  # pieces of a text that the user gives; many for a model with experts, where each expert sees only the tokens that choose it
FEWEST = 24  # minimum number of complete pieces
ENOUGH = 4  # tokens for every input of the widest matrix; with fewer there is a warning
TEXT = f"{FEWEST} to {PIECES} pieces of {LONG} tokens"
DAY = datetime(2026, 12, 26)  # some chat templates write today's date; the text has one fixed day instead, so that a command writes the same file on any day

GROUPS = {  # which matrices get the same input; a layer has those that its kind needs
    "qa": "qkv", "kv": "qkv", "q": "qkv", "k": "qkv", "v": "qkv", "channel_gate": "qkv", "abc": "abc", "channels": "channels", "z": "channels", "o": "o", "gate": "gate up", "up": "gate up", "down": "down",
    "dt": "channels", "head": "head",
    "kva": "qkv", "qb": "qb", "forget": "qkv", "output_gate": "qkv",
}  # fmt: skip
WATCH = {"qa", "qb", "q", "abc", "channels", "o", "gate", "down", "head"}  # of each group, the one that is asked first
FIRST = 32  # the first input counts as this many ordinary tokens
LARGE = 3.0  # clip the other inputs at this multiple of the usual size
RUN = 512  # columns of the sum that are added at once
PANEL = 320  # one full OpenBLAS column panel for the float32 products
FRONT = 600  # after a template first adds more characters than this, use a short explicit system message in subsequent conversations


def projection_groups(original):
    if not getattr(original, "config", None) or not original.config.parts:
        c = getattr(original, "config", None)
        query = {"q": "query"} if getattr(c, "latent", None) and c.latent.query else {}
        first = "qkv" if getattr(c, "channels_apart", False) else GROUPS["z"]  # the group of the matrices that read what z reads
        gates = dict.fromkeys(("b", "a"), first) if getattr(c, "gate_groups", ()) == ("zba",) else {}
        if getattr(c, "mamba_heads", 0) and not c.blocks:
            return GROUPS | {"mamba": "mamba"}, WATCH | {"mamba"}
        return GROUPS | query | {"z": first} | gates, WATCH
    # The three input projections of a linear layer all see the same rows.
    first = "qkv vkq out o up down reduce expand update head".split()
    return {name: name for name in first} | {"ab": "vkq", "z": "vkq"}, set(first)


def read_talks(path):
    """[[question, answer]] of a file that the user gives, or of the one that lies here."""
    try:
        talks = json.loads(Path(path or SAMPLE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as why:
        raise Unusable(f"{path} cannot be read as JSON ({why}).") from None
    if not isinstance(talks, list) or not talks or not all(isinstance(t, list) and len(t) == 2 and all(isinstance(x, str) for x in t) for t in talks):
        raise Unusable(f"{path} has to be a JSON list of talks, each of them [\"question\", \"answer\"].")
    if empty := [n for n, talk in enumerate(talks, 1) if not all(x.strip() for x in talk)]:
        raise Unusable(f"{path}: talk {empty[0]:,} has no question or no answer ({len(empty):,} such talks). Leave it out.")
    return talks


def sample_talks(chat, path=None, places=None):
    """The talks of the text, as `chat` writes them: all, or those at these places."""
    found, front, written, talks = [], [], 0, read_talks(path)
    prompt = partial(chat.prompt, add_generation_prompt=False, strftime_now=DAY.strftime)
    for question, answer in talks if places is None else [talks[place] for place in places]:
        talk = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        if front:
            try:
                found.append(prompt([*front, *talk]))
                written += 1
                continue
            except TemplateError:
                front = None
        try:
            found.append(prompt(talk))
            written += 1
        except TemplateError:
            found.append(f"{question}\n\n{answer}\n\n")
            continue
        if front is not None and len(found[-1]) > len(question) + len(answer) + FRONT:
            front = [{"role": "system", "content": "You are a helpful assistant."}]
    if not written:
        raise Unusable("The template cannot write a question and an answer. Take --rounding plain.")
    return found


def chosen(talks, most=None):
    """The numbers of the talks that there is room for, in the order in which they are read. Of more talks, `most` takes some from everywhere, because a
    file may be sorted by language. Of the last one only a part may be read."""
    room, numbers = 1 + (most or PIECES) * (LONG - 1), range(len(talks))
    if most and sum(map(len, talks)) > room + LONG:
        numbers = sorted(numbers, key=lambda n: n * 0.6180339887498949 % 1)
    found = []
    for n in numbers:
        if room <= 0:
            break
        found.append(n)
        room -= len(talks[n])
    return found


def most_pieces(config):
    if getattr(config, "sinks", False) or getattr(config, "query_rank", 0):
        return MOST
    return MANY if config.mixture else MOST


def in_pieces(talks, most=None, positions=0):
    """The tokens of the talks behind each other, with the conversation opener at the start of every piece."""
    tokens = [token for n in chosen(talks, most) for token in talks[n]][: 1 + (most or PIECES) * (LONG - 1)]
    # Keep the sample but start a new piece before a learned position table runs out.
    length = min(LONG, positions or LONG)
    pieces = [[tokens[0], *tokens[at : at + length - 1]] for at in range(1, len(tokens) - length + 2, length - 1)]
    if len(pieces) < FEWEST:
        raise Unusable(f"The text for the rounding has only {len(tokens):,} tokens with this tokenizer, and {1 + FEWEST * (length - 1):,} are needed. "
                       "Give more talks with --text, or take --rounding plain.")
    return pieces


class Sum:
    """The sum of x * x^T, its upper half. Several threads may add to it."""

    def __init__(self, columns):
        self.half, self.lock = np.zeros((columns, columns), "f4"), Lock()
        self.unit, self.weight = None, 0.0
        self.started = False

    def add(self, x):
        x = self.clipped(x)
        if x is not None:
            for a in range(0, x.shape[1], RUN):
                self.add_columns([x], a)

    def clipped(self, x):
        squares = np.square(x)
        size = np.sqrt(squares.mean(1, keepdims=True))
        median = np.median(size)
        if median == 0:
            # A silent majority gives no bound for the tokens that did reach this matrix.
            if not size.any():
                return
            median = np.median(size[size != 0])
        if size[0, 0] > 0:
            unit = x[0] / size[0, 0]
            with self.lock:
                if self.unit is not None and np.abs(self.unit - unit).max() > 0.05:
                    raise RuntimeError("The first token has different input directions in two pieces of the text.")
                if self.unit is None:
                    self.unit = unit
                self.weight += float(median) ** 2
        usual = LARGE * median
        factor = np.minimum(1, usual / np.maximum(size[1:], usual))
        return np.multiply(x[1:], factor, out=squares[1:] if squares.dtype == factor.dtype else None)

    def add_columns(self, inputs, a):
        for x in inputs:
            part = x[:, a : a + RUN].T @ x[:, a:]
            with self.lock:
                self.started = True
                self.half[a : a + RUN, a:] += part

    def strips(self, inputs):
        """One writer per strip, with the pieces in text order. The first
        product can go straight into the sum, without a temporary or a lock."""
        first, self.started = not self.started, True
        for a in range(0, len(self.half), RUN):
            # Skip a rectangle below the diagonal. Keep both edges on full
            # BLAS panels (12 rows and 320 columns on Haswell). The final
            # eight rows use a different kernel, so keep their original width.
            # Leave the square last block intact for NumPy's symmetric product.
            if len(self.half) - a >= 3 * PANEL:
                split = a + (PANEL + 11) // 12 * 12
                tail = a + RUN // 12 * 12
                yield self.half[a:split, a:], inputs, a, a, first
                yield self.half[split:tail, a + PANEL:], inputs, split, a + PANEL, first
                yield self.half[tail:a + RUN, a:], inputs, tail, a, first
            else:
                yield self.half[a:a + RUN, a:], inputs, a, a, first

    @staticmethod
    def collect(job):
        dest, inputs, i, j, first = job
        scratch = None
        for x in inputs:
            left, right = x[:, i:i + len(dest)].T, x[:, j:]
            if first:
                np.matmul(left, right, out=dest)
                first = False
            else:
                if scratch is None:
                    scratch = np.empty(dest.shape, "f4")
                np.matmul(left, right, out=scratch)
                dest += scratch

    def runs(self):
        return [self.half[a : a + RUN, a:] for a in range(0, len(self.half), RUN)]

    def save(self, file, at):
        file.seek(at)
        # A later pass through the same weights can have a different first input.
        for a, part in zip(range(0, len(self.half), RUN), self.runs()):
            if self.unit is not None:
                part = part + np.float32(FIRST * self.weight) * np.outer(self.unit[a : a + RUN], self.unit[a:])
            np.ascontiguousarray(part).tofile(file)

    def add_saved(self, file, at):
        file.seek(at)
        for part in self.runs():
            part += np.fromfile(file, "f4", part.size).reshape(part.shape)

    def diagonal(self):
        size = self.half.diagonal()
        if self.unit is not None:
            size = size + np.float32(FIRST * self.weight) * np.square(self.unit)
        return size

    def part(self, rows, columns):
        """A tile in any order. Only the upper half has the sums of every piece."""
        i, j = rows[:, None], columns[None, :]
        part = self.half[np.minimum(i, j), np.maximum(i, j)]
        if self.unit is not None:
            part += np.float32(FIRST * self.weight) * np.outer(self.unit[rows], self.unit[columns])
        return part

    def whole(self):
        upper = np.triu(self.half)
        h = upper + np.triu(upper, 1).T
        if self.unit is not None:
            h += np.float32(FIRST * self.weight) * np.outer(self.unit, self.unit)
        return h


class Watched:
    """A matrix of the original as reference.decoder wants it. It tells the sum of its group what it is multiplied with."""

    def __init__(self, numbers, group, seen, capture=None):
        self.capture = capture
        self.numbers, self.group, self.seen = numbers, group, seen

    def times(self, x):
        x = np.asarray(x, "f4")
        if self.capture:
            self.capture(x)
        if self.group:
            self.seen.append((self.group, x))
        # Nothing reads the scores while gathering the inputs to the head.
        return x @ self.numbers.T if self.numbers is not None else np.empty((len(x), 0), "f4")


class Reading:
    """`original` is a read_hf.Original, `pieces` are lists of tokens. Gives (layer or None, group, sum) as soon as a sum is whole, that of the
    output matrix only with `head`. So many pieces are read `together`; the sums do not depend on that.
    For a routed layer without a dense path or with calibrated expert rows, give the two sums over selected expert inputs weighted by their shares.
    With `scratch`, give the individual experts' inputs and common sum instead. The rounding gives back a place in `room` when it removes those inputs.
    The matrices `without` a sum are rounded number by number."""

    def __init__(self, original, pieces, pool, tell, head=True, together=8, scratch=None, threads=1, head_only=False, without=frozenset(), routed=False):
        self.capture = None
        self.head_only, self.without, self.routed = head_only, without, routed
        self.observe = None
        if head_only:
            scratch = None
        self.original, self.pieces, self.pool, self.tell, self.head, self.together = original, pieces, pool, tell, head, together
        self.scratch, self.threads = scratch, threads
        self.room, self.counts, self.expert_seconds = BoundedSemaphore(LAYERS), [], 0.
        self.unwanted = Event()
        self.groups, self.watch = projection_groups(original)
        self.here, self.sums, self.lock = {}, {}, Lock()
        self.forward_seconds, self.sum_seconds, self.ended = 0., 0., 0.

    def routed_sums(self, layer):
        """Collect the inputs of gate/up and down before the layer releases them, in expert order."""
        front = self.sums[layer, "expert gate up"] = Sum(self.original.config.hidden)
        down = self.sums[layer, "expert down"] = Sum(self.original.config.mixture.width)

        def observe(x, hidden, shares):
            for total, rows in ((front, x * shares), (down, hidden * shares)):
                for start in range(0, rows.shape[1], RUN):
                    total.add_columns([rows], start)

        return observe

    def __iter__(self):
        c = self.original.config
        seen = [[] for _ in self.pieces]
        table = self.original.weights["embed"]
        table.pass_over()
        rows = {token: finite_rows(table, token, 1) for token in dict.fromkeys(token for piece in self.pieces for token in piece)}
        steps = [
            self.steps(np.concatenate([rows[token] for token in tokens]), None, part, i)
            for i, (tokens, part) in enumerate(zip(self.pieces, seen, strict=True))
        ]
        rows.clear()

        def advance(step):
            if next(step, False) is False:
                raise Unusable("The original stopped before it read all the layers.")

        def clip(job):
            total, inputs = job
            return total, [part for x in inputs if (part := total.clipped(x)) is not None]

        def advance_all():
            # Float32 sums depend on order. Add each column in text order, with
            # different columns and groups on different threads.
            for at in range(0, len(steps), self.together):
                if self.unwanted.is_set():
                    return False
                began = time.monotonic()
                list(self.pool.map(advance, steps[at : at + self.together]))
                self.forward_seconds += time.monotonic() - began
                began = time.monotonic()
                groups = {}
                for part in seen[at : at + self.together]:
                    for total, x in part:
                        groups.setdefault(total, []).append(x)
                    part.clear()
                clipped = list(self.pool.map(clip, groups.items()))
                groups.clear()
                jobs = (job for total, xs in clipped if xs for job in total.strips(xs))
                list(self.pool.map(Sum.collect, jobs))
                clipped.clear()
                self.sum_seconds += time.monotonic() - began
            return True

        for layer in range(c.layers + 1):
            # Pause between whole layers so only one batch holds its queries and caches.
            self.tell(f"the original reads the text, layer {min(layer + 1, c.layers)} of {c.layers}")
            if layer - 1 in c.expert_layers:
                if self.scratch:
                    while not self.room.acquire(timeout=0.2):
                        if self.unwanted.is_set():
                            return
                self.experts = Layer(self.original, layer - 1, self.pieces, self.scratch)
                if not advance_all():  # every piece waits at the extra yield
                    return
                began = time.monotonic()
                collect_routed = self.routed or layer - 1 not in c.shared_layers
                observe = self.routed_sums(layer - 1) if not self.scratch and collect_routed else None
                self.experts.answer(self.pool, self.threads, observe)
                self.expert_seconds += time.monotonic() - began
                self.counts.extend(len(tokens) for tokens, _ in self.experts.selected)
            if not advance_all():
                return
            for key in [k for k in self.sums if k[1] != "head"]:
                total = self.sums.pop(key)
                yield *key, (self.experts, total) if key[1] == "experts" else total
            self.here = {} if c.parts else {name: x for name, x in self.here.items() if name.startswith(f"{layer}.")}
        self.ended = time.monotonic()
        if self.head:
            yield None, "head", self.sums.pop((None, "head"))

    def steps(self, vectors, empty, seen, piece=0):
        """A whole piece supplies its own keys and values. The empty cache
        argument remains for readers that override this method."""
        c, n = self.original.config, len(vectors)
        places = np.arange(n)
        if c.mixture and c.mixture.inside:
            # The checkpoint still has a single dense matrix across all pieces.
            c = replace(c, mixture=replace(c.mixture, inside=0))
        return decoder(
            c, lambda name: self.weight(name, seen, piece), vectors, places, places, np.tri(n, dtype="?"), None, None,
            history=before_a_text(c), attention=np.float32, between_layers=True, stored=False, observe=self.observe,
            between_norm="between_norm" if "between_norm" in self.original.vectors else "norm",
        )  # fmt: skip

    def weight(self, name, seen, piece=0):
        if name.endswith(".moe"):
            router = self.weight(name.removesuffix("moe") + "expert_router", seen, piece)
            return partial(self.experts.ask, piece, router)
        if name in self.original.vectors:
            return np.frombuffer(self.original.vectors[name].codes(0, 1), "<f4")
        with self.lock:
            if name not in self.here:
                w = self.original.weights[name]
                layer, _, role = name.rpartition(".")
                latent = getattr(self.original.config, "latent", None)
                group = "query" if role == "q" and latent and latent.query else self.groups.get(role)
                key = (int(layer) if layer else None, group)
                watch = role in self.watch or role == "up" and layer + ".gate" not in self.original.weights
                watch = self.head if role == "head" else watch and not self.head_only and name not in self.without
                group = self.sums.setdefault(key, Sum(w.shape[1])) if watch else None
                if role == "expert_router" and self.scratch:
                    group = self.sums.setdefault((int(layer), "experts"), Sum(w.shape[1]))
                self.here[name] = (None if role == "head" else np.ascontiguousarray(finite_rows(w, 0, w.shape[0]))), group
            return Watched(*self.here[name], seen, self.capture if name == "head" and piece == 0 else None)

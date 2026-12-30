"""The checks of a file whose hidden state was spread (see spread.py): is the original in the new coordinates still the same model, and which
numbers does the file have to hold then?

The line "spread" answers the first question, for some rows or columns of every matrix and with the whole model: both compute the scores behind some
tokens. The matrices are held against the formulas at the head of spread.py, with the rotation written out number by number here. For the second, the
tensors come from the reader of check_rounding.py, as for every other file, and the rotation is the writer's own."""
import hashlib

import numpy as np

from . import progress, spread
from .check_agreement import next_scores
from .check_file import Line

SOME = 24  # tokens that both read
SAME = 0.01  # of the spread of the scores; numbers of 32 bits leave far less
NEAR = 1e-4  # of the length of a row; numbers of 32 bits leave far less
CLOSE = 2e-5  # of a row's usual size. Between two processors it was 4e-6 at most
AT_ONCE = 32  # rows or columns of a matrix that are computed once more, beside the first and the last
NORMS = "first norm", "second norm", "last norm"
READS = dict.fromkeys(("q", "k", "v", "q k v", "head gate", "channel_gate", "a b c", "channels", "z", "a", "b"), 0) | {"gate": 1, "up": 1, "gate up": 1}  # which of these norms stands in front of a matrix


class Asked:
    """A tensor of check_rounding.py, with the names that spread.py uses."""

    name = path = None

    def __init__(self, tensor):
        self.tensor, self.shape = tensor, tensor.data.shape

    def rows(self, start, count):
        return self.tensor.floats(start, start + count)


def computed_alike(x, y):
    """Whether two rows agree that were computed apart. Sums and exponentials end differently on another processor."""
    return bool((np.abs(x - y) <= CLOSE * np.sqrt(np.square(x).mean(-1, keepdims=True))).all())


def same_rows(tensor, x, y):
    """Whether y holds the rows x of a tensor. A copied row is exact."""
    return np.array_equal(x, y) or getattr(tensor, "computed", False) and computed_alike(x, y)


class Turned:
    """The way back: weights of spread.py with the names of check_rounding.py. `data` has the shape alone."""

    computed = True

    def __init__(self, weights):
        self.weights, self.data = weights, np.broadcast_to(np.float32(0), weights.shape)

    def floats(self, start, stop):
        return self.weights.rows(start, stop - start)


class Mean:
    """What a gain is behind the rotation: its mean, for every channel."""

    def __init__(self, width, mean):
        self.shape, self.mean = (width, 1), mean

    def rows(self, start, count):
        return np.full((count, 1), self.mean, "f4")


def in_the_coordinates_of_the_file(original, tied, groups, blocks=(), between=False):
    """{(layer, part): Tensor}, as a file with a spread hidden state has to hold them. `groups`: so many groups of channels have a norm of their own."""
    found, gains = dict(original), {}
    for (layer, part), t in original.items():
        if part in NORMS:
            x = t.floats(0, len(t.data)).ravel()
            mean = np.float32(np.abs(x).mean())
            gains[layer, part], found[layer, part] = x / mean, Turned(Mean(len(x), mean))
    last = gains[None, "last norm"]
    for (layer, part), t in original.items():
        if part in spread.BEHIND:
            found[layer, part] = Turned(spread.Writes(Asked(t), groups))
        elif part in READS or blocks and part == "dt":
            norm = "first norm" if blocks else NORMS[READS[part]]
            found[layer, part] = Turned(spread.Reads(Asked(t), groups, gains[layer, norm]))
        elif part in ("table", "head"):
            found[layer, part] = Turned(spread.Reads(Asked(t), groups, last if part == "head" and not tied else None))
    if tied or between:
        found[None, "back"] = Turned(spread.Back(last - 1, groups, Asked(original[None, "table"])))
    return found


def rotation(width, groups=1):
    """R, number by number: the orthonormal cosine transform of every group of channels, behind a row of fixed signs."""
    bits, n = np.unpackbits(np.frombuffer(hashlib.shake_256(spread.KIND.encode()).digest(width // 8 + 1), "u1"))[:width], width // groups
    row, column = np.arange(n)[:, None], np.arange(n)[None]
    r = np.sqrt(2 / n) * np.cos(np.pi * ((2 * row + 1) * column % (4 * n)) / (2 * n))
    r[:, 0] = np.sqrt(1 / n)
    return np.where(bits[:, None] == 1, -1.0, 1.0) * np.kron(np.eye(groups), r)


def wrong_matrices(author, original):
    """The names of the matrices and gains of `original` that are not the author's in the new coordinates. Some rows of every matrix that reads the
    state, and some columns of every one that writes into it, are computed once more with the rotation as a matrix. A rotation keeps the length of
    a row, so the difference is held against that length."""
    r, random = rotation(author.config.hidden, author.config.norm_groups), np.random.default_rng(1)
    gain = {name: np.frombuffer(row.codes(0, 1), "<f4") for name, row in author.vectors.items() if name == "norm" or name.endswith((".in_norm", ".post_norm"))}
    tied = author.weights["head"] is author.weights["embed"]
    size = {name: np.float32(np.abs(x).mean()) for name, x in gain.items()}
    wrong = [name for name in gain if not np.all(np.frombuffer(original.vectors[name].codes(0, 1), "<f4") == size[name])]
    some = lambda many: np.unique(np.concatenate([[0, many - 1], random.choice(many, min(many, AT_ONCE), replace=False)]))
    rows = lambda weight, places: np.concatenate([weight.rows(int(i), 1) for i in places]).astype("f8")
    for name, weight in original.weights.items():
        layer, _, role = name.rpartition(".")
        places = some(weight.shape[role in spread.BEHIND])
        if role in spread.BEHIND:
            mine, before = (w.rows(0, weight.shape[0])[:, places].T.astype("f8") for w in (weight, author.weights[name]))
        elif role == "back":
            small = gain["norm"] / size["norm"] - np.float32(1)  # in 32 bits, as the file has it: with gains that are nearly even most digits are gone here
            mine, before = rows(weight, places), r[:, places].T * small.astype("f8")
        else:
            norm = "norm" if role == "head" and not tied else None
            if layer:
                norm = f"{layer}.{'in_norm' if author.config.blocks else spread.FRONT[role]}"
            mine, before = rows(weight, places), rows(author.weights[name], places) * (gain[norm].astype("f8") / size[norm] if norm else 1)
        if not (np.abs(mine - before @ r) <= NEAR * np.sqrt(np.square(before).sum(1, keepdims=True))).all():
            wrong.append(name)
    return wrong


def same_model(author, original, threads):
    """The line "spread": every matrix alone, then the whole model. `original` is `author` with its hidden state spread."""
    progress.step("the check spread: the original reads some tokens in both coordinates", progress.BY_SIZE)
    if wrong := wrong_matrices(author, original):
        return Line(False, f"in the coordinates of its spread hidden state the original has other weights: {len(wrong)} matrices or gains are not the author's in the new coordinates, first of all {wrong[0]}", {"faults": wrong})
    return same_scores(author, original, threads)


def same_scores(author, original, threads):
    """The scores of the next token behind some tokens, in numbers of 32 bits, by both."""
    tokens = np.random.default_rng(0).integers(0, author.weights["embed"].shape[0], SOME).tolist()
    mine, other = (next_scores(x, tokens, threads) for x in (original, author))
    off = float(np.abs(mine - other).max() / np.std(other))
    if off <= SAME:
        text = f"in the coordinates of its spread hidden state the original has the same numbers, looked at in up to {AT_ONCE + 2} rows or columns of every matrix, and the same scores behind {SOME} tokens: these differ by at most {off:.1e} of their standard deviation"
    else:
        text = f"in the coordinates of its spread hidden state the original gives other scores: they differ by {off:.1e} of their standard deviation (allowed: {SAME:g})"
    return Line(off <= SAME, text, {"largest_difference": off})

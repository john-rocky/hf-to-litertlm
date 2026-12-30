"""The line "products" for a file whose weights were rounded with a text: does every matrix still give the products of the original?

Such a rounding may leave a large error in a column that hardly any input uses, and it moves one weight to make up for another. The numbers of
a matrix alone do not tell that from a fault in a column that matters. Its products do: while the original reads an English text for the line
"agreement", each matrix of the file is multiplied by the same inputs. The squared error of these products, over the whole matrix, is held
against that of plain rounding in the same form (check_rounding.plain).

The limit leaves room above what right files gave. The text is short, so an error in a direction that it does not use stays unseen here; the numbers themselves
(check_rounding.WHOLE) bound that, and the line "texts" reads more. Plain rounding itself passes: how much the text brought stands in the line."""
import numpy as np

from .check_file import Line
from .check_rounding import model_places, plain, stored_by_place

LIMIT = 1.2  # times the squared error of plain rounding, for the products of a matrix
HARDLY = 0.85  # the median of a part, such as all matrices `down`: a choice between files that a text had rounded and plain ones
TOKENS = 216  # of the text, where the line agreement had none


class Products:
    """Takes part in the reading of the original (check_agreement.next_scores), and then has the line."""

    inputs = "the inputs of an English text"

    def __init__(self, file, original):
        self.file, self.original, self.stacks, self.sums = file, original, {}, {}
        stored = stored_by_place(file.decoder, "decode")
        for i, parts, place in model_places(original.config):
            at = 0
            for part in parts:
                name = part if i is None else f"{i}.{part}"
                if name in original.weights:
                    self.stacks[name], self.sums[name] = (stored[place], at), np.zeros((2, original.weights[name].shape[0]))
                    at += original.weights[name].shape[0]

    def read(self, threads):
        """For a file without room for the text of the line agreement: the original reads it for this line alone."""
        from .check_agreement import next_scores
        from .check_text import TEXT, Vocabulary

        if any(sums.any() for sums in self.sums.values()):
            return
        vocabulary = Vocabulary(self.file)
        tokens = [*vocabulary.beginning, *vocabulary.cut(TEXT)][:TOKENS]
        if len(tokens) < TOKENS:  # an unknown tokenizer: any tokens show more than none
            tokens, self.inputs = np.random.default_rng(0).integers(0, self.original.weights["embed"].shape[0], TOKENS).tolist(), "the inputs of random tokens"
        next_scores(self.original, tokens, threads, self)

    def rows(self, name, start, count):
        stack, at = self.stacks[name]
        first, found = at + start, []
        for m in stack:
            low, high = max(first, 0), min(first + count, m.rows)
            if low < high:
                found.append(m.floats(low, high))
            first -= m.rows
        return np.concatenate(found)

    def add(self, name, start, weights, x, products):
        """x [tokens, columns] came into these rows of the original, and they gave `products`."""
        x, products = x.reshape(-1, x.shape[-1]), products.reshape(-1, products.shape[-1])
        other, scales = plain(weights, self.stacks[name][0][0].block, name == "back")
        error, allowed = (np.square(np.subtract(x @ w.T, products, dtype="f8")).sum(0) for w in (self.rows(name, start, len(weights)), other))
        used = np.square(x, dtype="f8").sum(0).reshape(scales.shape[1], -1).sum(1)
        self.sums[name][:, start : start + len(weights)] += error, np.maximum(allowed, np.square(scales, dtype="f8") @ used / 12)

    def line(self):
        times, empty = {}, []
        for name, (error, allowed) in self.sums.items():
            off, room = float(error.sum()), float(allowed.sum())
            if not off and not room:
                empty.append(name)
                continue
            ratio = off / room if room and np.isfinite(room) else float("inf")
            times[name] = ratio if np.isfinite(ratio) else float("inf")
        if not times:
            first = words(empty[0]) if empty else "any matrix"
            return Line(True, f"not compared: nothing comes into {first} while the original reads the text", {"shown": False})
        worst, many = max(times, key=times.get), sum(not t <= LIMIT for t in times.values())
        parts = {part: float(np.median([t for name, t in times.items() if name.rpartition(".")[2] == part])) for part in dict.fromkeys(name.rpartition(".")[2] for name in times)}
        least = max(parts, key=parts.get)
        text = f"with {self.inputs} the products of {len(times)} matrices are at most {times[worst]:.1f} times as far off (squared) as with plain rounding"
        if not np.isfinite(times[worst]):
            text = f"with {self.inputs} the products of {len(times)} matrices were compared; the error in {words(worst)} has no finite ratio"
        if np.isfinite(parts[least]):
            text += f"; the text helped the matrices {least!r} least: at least half of them are {parts[least]:.2f} times as far off or more"
            text += ", which is hardly any help" if parts[least] > HARDLY else ""
        text += f"; allowed is {LIMIT:g}, and {many} are beyond it, first of all {words(worst)}" if many else ""
        text += f"; {len(empty)} more got no input, first of all {words(empty[0])}" if empty else ""
        rounded = lambda t: round(t, 3) if np.isfinite(t) else None
        return Line(not many, text, {"matrices": len(times), "worst": worst, "times_plain": rounded(times[worst]), "middle": {part: rounded(t) for part, t in parts.items()}})


def words(name):
    layer, _, part = name.rpartition(".")
    return f"{part} of layer {layer}" if layer else "the correction of the last norm" if part == "back" else "the matrix that gives the scores"

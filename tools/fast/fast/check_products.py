"""The line "products" for a file whose weights were rounded with a text: does every matrix still give the products of the original?

Such a rounding may leave a large error in a column that hardly any input uses, and it moves one weight to make up for another. The numbers of
a matrix alone do not tell that from a fault in a column that matters. Its products do: while the original reads an English text for the line
"agreement", each matrix of the file is multiplied by the same inputs. The squared error of these products, over the whole matrix, is held
against that of plain rounding in the same form (check_rounding.plain). For experts the comparison is of the chosen answers
before adding them together, with the shares of the original. Each expert also answers on its own, without shares. A few loud inputs can make
the answers of a right expert short, so its stored numbers decide whether its scales are wrong.

The limit leaves room above what right files gave. The text is short, so an error in a direction that it does not use stays unseen here; the numbers themselves
(check_rounding.WHOLE) bound that, and the line "texts" reads more. Plain rounding itself passes: how much the text brought stands in the line."""
from threading import Lock

import numpy as np

from .check_activation import Activation, energy
from .check_expert_weights import PARTS, placement, tables_by_layer
from .check_file import Line
from .check_rounding import plain
from .check_one_block import text_bounds
from .expert_inputs import correction
from .grouped_experts import choice, with_dense
from .product_places import product_rows
from .reference import ACTIVATIONS

LIMIT = 1.2  # times the squared error of plain rounding, for the products of a matrix
# One expert can have as few as 32 examples. Allow twice the layer ratio for that noisier estimate.
ENOUGH, EXPERT_LIMIT = 32, 2 * LIMIT
GAIN_LIMIT, GAIN_MULTIPLE = .10, 3
HARDLY = 0.85  # the median of a part, such as all matrices `down`: a choice between files that a text had rounded and plain ones
BATCH = 16  # how many experts may have answers waiting for addition
TOKENS = 216  # of the text, where the line agreement had none


def additional(scores, own):
    """Highest scores outside the original choices, earliest token first on a tie."""
    if len(own) >= ENOUGH:
        return np.empty(0, dtype=int)
    available = np.ones(len(scores), dtype=bool)
    available[own] = False
    indices = np.flatnonzero(available)
    return indices[np.argsort(-scores[indices], kind="stable")[:ENOUGH - len(own)]]


def finite(value):
    return float(value) if np.isfinite(value) else None


class Samples:
    """Keep row errors, never the answers, after each expert's down projection."""

    def __init__(self, layer, n, width, length):
        self.layer, self.minimum = layer, min(length, ENOUGH)
        self.ratio, self.gain, self.plain = np.empty((3, n))
        self.rows = np.empty((n, width))

    def record(self, e, y, p, f, hidden, scales):
        error, allowed = (np.square(a - y, dtype="f8").sum(0) for a in (f, p))
        used = np.square(hidden, dtype="f8").sum(0).reshape(scales.shape[1], -1).sum(1)
        floor = .01 * (np.square(scales, dtype="f8") @ used) / 12
        tiny = np.finfo("f4").tiny
        self.ratio[e] = error.sum() / max(allowed.sum(), floor.sum(), tiny)
        self.rows[e] = error / np.maximum(np.maximum(allowed, floor), tiny)
        reference = energy(y)
        # When the original is silent there is no direction along which to measure gain.
        self.gain[e], self.plain[e] = (np.einsum("ij,ij->", a, y, dtype="f8") / reference if reference else 1. for a in (f, p))

    def report(self, counts, stored=None):
        """`stored` gives (the words for a matrix of an expert, the length of its numbers beside the original's), furthest from 1."""
        rows = self.rows.max(1)
        distance = np.abs(self.gain - 1)
        tolerance = np.maximum(GAIN_LIMIT, GAIN_MULTIPLE * np.abs(self.plain - 1))
        ratio, gain, row = (int(np.argmax(a)) for a in (self.ratio, distance, rows))

        def case(e, values):
            return dict(expert=e, value=finite(values[e]), own=int(counts[e]))

        details = dict(worst_expert=ratio, tokens=int(counts[ratio]), expert_times_plain=finite(self.ratio[ratio]),
                       ratio=case(ratio, self.ratio), gain=case(gain, self.gain) | dict(gain_p=finite(self.plain[gain])),
                       row=case(row, rows) | dict(index=int(self.rows[row].argmax())))
        invalid = np.flatnonzero(~np.isfinite([self.ratio, self.gain, self.plain]).all(0))
        if len(invalid):
            return details, f"expert {invalid[0]} of layer {self.layer} has answers that are not finite"
        beyond = sorted(np.flatnonzero(distance > tolerance).tolist(), key=lambda e: -distance[e])
        lengths = {e: stored(e) for e in beyond} if stored else {}
        details["looked_up"] = {str(e): (part, round(length, 4)) for e, (part, length) in lengths.items()}
        wrong = [e for e in beyond if not stored or not abs(lengths[e][1] - 1) <= GAIN_LIMIT]
        if wrong:
            e = wrong[0]
            why = (f"gives answers {self.gain[e]:.2f} times as long as the original's "
                   f"(allowed: {1 - tolerance[e]:.2f} to {1 + tolerance[e]:.2f})")
            if stored:
                part, length = lengths[e]
                why += f", and the numbers of its matrix {part} are {length:.2f} times as long"
        elif self.ratio[ratio] > EXPERT_LIMIT:
            e = ratio
            why = f"has {self.ratio[e]:.3g} times the squared error of plain rounding (allowed: {EXPERT_LIMIT:g})"
        else:
            return details, None
        return details, f"expert {e} of layer {self.layer} {why}"


def summary(layers):
    def percentiles(data, points):
        return list(map(finite, np.percentile(data, points, overwrite_input=True)))

    rows = np.concatenate([s.rows.ravel() for s in layers])
    return dict(judged=sum(len(s.ratio) for s in layers),
                limits=dict(ratio=EXPERT_LIMIT, gain=GAIN_LIMIT, gain_multiple=GAIN_MULTIPLE),
                ratio=percentiles(np.concatenate([s.ratio for s in layers]), [50, 99, 99.9, 100]),
                gain=percentiles(np.concatenate([s.gain for s in layers]), [0, .1, 50, 99.9, 100]),
                row=percentiles(rows, [50, 99.99, 100]),
                rows_above={str(t): int(np.count_nonzero(rows > t)) for t in (3, 6, 12)})


class Stacks:
    def __init__(self, stacks):
        self.stacks = stacks

    def pieces(self, name, start, count):
        stack, at = self.stacks[name]
        first = at + start
        for m in stack:
            low, high = max(first, 0), min(first + count, m.rows)
            if low < high:
                yield m, low, high
            first -= m.rows

    def rows(self, name, start, count):
        # Unpack the output matrix in batches. Joining full pieces would hold it twice.
        result, at = None, 0
        for m, low, high in self.pieces(name, start, count):
            step = max(1, (1 << 20) // m.columns)
            if high - low == count and count <= step:
                return m.floats(low, high)
            if result is None:
                result = np.empty((count, m.columns), "f4")
            for first in range(low, high, step):
                last = min(first + step, high)
                result[at:at + last - first] = m.floats(first, last)
                at += last - first
        if at != count:
            raise ValueError(f"Missing rows of {name}.")
        return result


class Products(Stacks):
    """Takes part in the reading of the original (check_agreement.next_scores), and then has the line."""

    inputs = "the inputs of an English text"
    activation_only = False
    activation = None
    samples = None
    silent_with_input = frozenset()

    def __init__(self, file, original, *, activation_only=False):
        self.file, self.original, self.stacks, self.sums = file, original, {}, {}
        self.tables = tables_by_layer(file.decoder, "decode", rebuild=True, mixture=original.config.mixture) if original.config.expert_layers else {}
        self.config = placement(original.config, self.tables)
        self.reached, self.samples = {}, {}
        self.activation = Activation()
        self.activation_only = activation_only
        if activation_only:
            return
        for name, stack, first, rows in product_rows(file.decoder, original, self.config, self.tables):
            self.stacks[name], self.sums[name] = (stack, first), np.zeros((2, rows))

    def read(self, threads):
        """For a file without room for the text of the line agreement: the original reads it for this line alone."""
        from .check_agreement import next_scores
        from .check_text import TEXT, Vocabulary

        if self.reached or any(sums.any() for sums in self.sums.values()):
            return
        vocabulary = Vocabulary(self.file)
        tokens = [*vocabulary.beginning, *vocabulary.cut(TEXT)][:TOKENS]
        if len(tokens) < TOKENS:  # an unknown tokenizer: any tokens show more than none
            tokens, self.inputs = np.random.default_rng(0).integers(0, self.original.weights["embed"].shape[0], TOKENS).tolist(), "the inputs of random tokens"
        next_scores(self.original, tokens, threads, self, picks=True)

    def add(self, name, start, weights, x, products):
        """x [tokens, columns] came into these rows of the original, and they gave `products`."""
        if self.activation_only:
            return
        x, products = x.reshape(-1, x.shape[-1]), products.reshape(-1, products.shape[-1])
        at = 0
        for m, low, high in self.pieces(name, start, len(weights)):
            rows = slice(at, at + high - low)
            w, y = weights[rows], m.floats(low, high)
            minimum = None
            if m.block or m.bits == 4:
                stored = getattr(m, "scales", None) if not m.block or m.block == w.shape[1] else None
                stored = None if stored is None else stored[low:high]
                minimum, silent, wrong = text_bounds(m.block, w, y, stored)
            other, scales = plain(w, m.block, m.bits == 8, minimum)
            error, allowed = (np.square(np.subtract(x @ a.T, products[:, rows], dtype="f8")).sum(0) for a in (y, other))
            if minimum is not None:
                scales[silent] = 0  # Only the error of the zero product is allowed here.
                error[wrong] = np.inf
            used = np.square(x, dtype="f8").sum(0).reshape(scales.shape[1], -1).sum(1)
            if minimum is not None and silent.all() and used.any():
                self.silent_with_input |= {name}
            self.sums[name][:, start + at : start + rows.stop] += error, np.maximum(allowed, np.square(scales, dtype="f8") @ used / 12)
            at = rows.stop

    def experts(self, layer, x, scores, pool, ranges=None):
        name = f"{layer}.experts"
        y, errors, reached = expert_answer(self.original, layer, x, scores, pool, self, ranges=ranges)
        n = self.config.mixture.experts
        if errors.shape[1] > n:
            self.sums[f"{layer}.dense"] = errors[:, n:]
        self.sums[name] = errors[:, :n]
        self.reached[name] = reached
        return y

    def length(self, layer, e):
        """The matrix of expert `e` whose stored numbers are furthest from the length of the original's, along the original's direction."""
        m, found = self.config.mixture, []
        for part in PARTS if m.gate else PARTS[1:]:
            x, y = self.original.weights[f"{layer}.expert_{part}"].expert(e), self.tables[layer][part].floats(e)
            factor = m.square.up if part == "up" and not m.gate else 1.
            found.append((part, np.einsum("ij,ij->", x, y, dtype="f8") / (energy(x) or 1.) / factor))
        return max(found, key=lambda item: abs(item[1] - 1))

    def line(self):
        if self.activation_only:
            return self.activation.line()
        line = self.rounding()
        return self.activation.line(line) if self.activation else line

    def rounding(self):
        times, empty = {}, []
        for name, (error, allowed) in self.sums.items():
            off, room = float(error.sum()), float(allowed.sum())
            if not off and not room:
                if name in self.silent_with_input:
                    times[name] = 0.
                else:
                    empty.append(name)
                continue
            ratio = off / room if room and np.isfinite(room) else float("inf")
            times[name] = ratio if np.isfinite(ratio) else float("inf")
        details, failed = {}, []
        for name, counts in getattr(self, "reached", {}).items():
            layer = dict(reached=int(np.count_nonzero(counts)), total=len(counts), expert_limit=EXPERT_LIMIT,
                         times_plain=round(times[name], 5) if np.isfinite(times.get(name, np.inf)) else None)
            details.setdefault("experts", {})[name] = layer
            if self.samples:
                sample = self.samples[name]
                stats, fault = sample.report(counts, lambda e, layer=sample.layer: self.length(layer, e))
                layer.update(stats, minimum_tokens=sample.minimum)
                if fault:
                    failed.append(fault)
            else:
                # With only the layer sums, a short sample has no individual comparison.
                error, allowed = self.sums[name]
                eligible = np.flatnonzero(counts >= ENOUGH)
                if len(eligible):
                    ratios = np.divide(error, allowed, out=np.where(error == 0, 0., np.inf), where=allowed > 0)
                    e = layer["worst_expert"] = int(eligible[ratios[eligible].argmax()])
                    if not ratios[e] <= EXPERT_LIMIT:
                        failed.append(f"expert {e} of layer {name.partition('.')[0]} exceeds the limit of {EXPERT_LIMIT:g} times plain rounding")
        coverage = ""
        if self.samples:
            stats = details["expert_summary"] = summary(self.samples.values())
            minimum = min(s.minimum for s in self.samples.values())
            coverage = f"; each of the {stats['judged']:,} experts answered at least {minimum} inputs of its layer"
        if failed:
            coverage += ". The comparison failed because " + failed[0]
        if not times:
            first = words(empty[0]) if empty else "any matrix"
            return Line(not failed, f"not compared: nothing comes into {first} while the original reads the text" + coverage, details | {"shown": bool(coverage)})
        worst, many = max(times, key=times.get), sum(not t <= LIMIT for t in times.values())
        parts = {part: float(np.median([t for name, t in times.items() if name.rpartition(".")[2] == part])) for part in dict.fromkeys(name.rpartition(".")[2] for name in times)}
        # Only the four-bit matrices were fitted to the text.
        fitted = {name.rpartition(".")[2] for name in times if name not in getattr(self, "stacks", {})
                  or any(m.bits == 4 for m, _, _ in self.pieces(name, 0, self.sums[name].shape[1]))}
        least = max((part for part in parts if part in fitted), key=parts.get, default=None)
        text = f"with {self.inputs} the products of {len(times)} matrices are at most {times[worst]:.1f} times as far off (squared) as with plain rounding"
        if not np.isfinite(times[worst]):
            text = f"with {self.inputs} the products of {len(times)} matrices were compared; the error in {words(worst)} has no finite ratio"
        if least is not None and np.isfinite(parts[least]):
            text += f"; the text helped the matrices {least!r} least: at least half of them are {parts[least]:.2f} times as far off or more"
            text += ", which is hardly any help" if parts[least] > HARDLY else ""
        text += f"; allowed is {LIMIT:g}, and {many} are beyond it, first of all {words(worst)}" if many else ""
        text += f"; {len(empty)} more got no input, first of all {words(empty[0])}" if empty else ""
        rounded = lambda t: round(t, 3) if np.isfinite(t) else None
        details.update(matrices=len(times), worst=worst, times_plain=rounded(times[worst]), middle={part: rounded(t) for part, t in parts.items()})
        return Line(not many and not failed, text + coverage, details)


def words(name):
    layer, _, part = name.rpartition(".")
    return f"{part} of layer {layer}" if layer else "the correction of the last norm" if part == "back" else "the matrix that gives the scores"


def expert_answer(original, layer, x, scores, pool, products=None, *, texts=False, ranges=None):
    """Run the chosen experts one bank at a time. For products keep the three paths separate until after down,
    so errors in the gate and up can compensate each other, but errors of different experts cannot."""
    c = (products or ranges or original).config
    m = c.mixture
    activate = ACTIVATIONS[c.activation]
    measure = products is not None and products.activation is not None and not texts and not m.gate
    compare = products is not None and not texts and not products.activation_only
    file_only = products is not None and texts
    bias = products.tables[layer]["up"].bias if file_only else correction(original, layer)
    order, shares = choice(scores, c.mixture, bias, stored=file_only, exact=bool(getattr(c, "blocks", ())))
    if m.inside:
        gate = None
        if layer in c.gated_shared:
            key = f"{layer}.shared_gate"
            w = products.rows(key, 0, 1) if file_only else original.weights[key].rows(0, 1)
            gate = x @ w.T
            if compare:
                products.add(key, 0, w, x, gate)
        order, shares = with_dense(order, shares, m, gate)
    selected = {e: np.nonzero(order == e) for e in map(int, np.unique(order))}
    result, errors, hidden = np.zeros_like(x), np.zeros((2, m.experts + m.inside)), {}
    lock = Lock()
    trials = ranges.trials(layer, x, selected) if ranges and not texts else {}
    empty = np.empty(0, dtype=int)
    extra = {}
    judge = compare and products.samples is not None
    if compare or measure:
        for e in range(m.experts):
            own, _ = selected.get(e, (empty, empty))
            if len(own) < ENOUGH:
                extra[e] = additional(scores[:, e], own)
    if judge:
        samples = products.samples[f"{layer}.experts"] = Samples(layer, m.experts, x.shape[1], len(x))
    if measure:
        true, differences = {}, np.zeros_like(errors)
        individual = np.zeros((2, m.experts))
    if ranges:
        measured, total = {}, np.zeros_like(x)
    invalid = np.zeros(errors.shape[1], bool)

    def project(_):
        # Take the next expert under the same lock as the read. Jobs need not start in submission order.
        with lock:
            e = next(waiting)
            if not file_only:
                w = bank.expert(e) if e < m.experts else dense[e - m.experts]
        if e in trials:
            ranges.probe(trials, e, part, w)
            if e not in selected and e not in extra:
                return e, None
        tokens, places = selected.get(e, (empty, empty))
        n = len(tokens)
        more = extra.get(e, empty)
        rows = np.concatenate((tokens, more)) if len(more) else tokens
        inputs = hidden[e] if part == "down" else [x[rows]] * (3 if compare else 1)

        def multiply(a, matrix):
            # A different batch size can change the last bit of the chosen answers.
            if n and len(more):
                return np.concatenate((a[:n] @ matrix.T, a[n:] @ matrix.T))
            return a @ matrix.T

        values = []
        with np.errstate(over="ignore", invalid="ignore"):
            if not file_only:
                values.append(multiply(inputs[0], w))
                if ranges and n:
                    kind = "shared" if m.gate and e >= m.experts else "routed"
                    if part == "gate":
                        measured[e] = values[0][:n]
                    elif part == "up":
                        measured[e] = ranges.up(inputs[0][:n], values[0][:n], measured.get(e), kind)
                    else:
                        product = measured.pop(e)
                        y = values[0][:n] if m.gate else product @ w.T
                        measured[e], scale = ranges.down(kind, product, y, shares[tokens, places, None])
                        if not texts:
                            ranges.small(layer, "dense" if not m.gate and e >= m.experts else kind, product, w, y, scale)
                if compare:
                    minimum = m.square.minimum if part == "up" and not m.gate else None
                    rounded, scales = plain(w, table.block, table.bits == 8, minimum)
                    values.append(multiply(inputs[1], rounded))
                    del rounded
            if products:
                matrix = table.floats(e)
                if compare and table.bits == 4:
                    steps = table.steps(e) if table.block == w.shape[1] else None
                    if minimum is not None and steps is not None:
                        steps = steps / m.square.up
                    _, silent, wrong = text_bounds(table.block, w, matrix, steps, minimum or table.minimum)
                    invalid[e] |= wrong.any()
                    scales[silent] = 0
                values.append(multiply(inputs[-1], matrix))
                if measure and part == "down":
                    exact = multiply(true.pop(e), matrix)
                    diff = values[-1] - exact
                    scale = shares[tokens, places, None]
                    differences[:, e] = energy(diff[:n] * scale), energy(exact[:n] * scale)
                    if e < m.experts:
                        individual[:, e] = energy(diff), energy(exact)
                del matrix
            if not file_only:
                del w
            if part == "gate":
                hidden[e] = [activate(y) for y in values]
            elif part == "up" and not c.mixture.gate:
                hidden[e] = [] if file_only else [activate(values[0])]
                gelu = ACTIVATIONS["gelu_tanh"]
                f = m.square
                if compare:
                    hidden[e].append(f.weight * gelu(f.gate * values[1]) * (values[1] * f.up))
                if products:
                    u = values[-1] / f.up
                    if measure:
                        true[e] = activate(u)
                    hidden[e].append(f.weight * gelu(f.gate * u) * values[-1])
            elif part == "up":
                for gate, up in zip(hidden[e], values):
                    gate *= up
            else:
                del hidden[e]
                if judge and e < m.experts:
                    samples.record(e, *values, inputs[0], scales)
                if not n:
                    return e, None
                share = shares[tokens, places, None]
                if compare:
                    errors[:, e] = [np.square(share * (values[j][:n] - values[0][:n]), dtype="f8").sum() for j in (2, 1)]
                    # Propagate the noise of down through the original hidden products and router shares.
                    # One tenth of the usual RMS noise is ample for half scales. The full floor hides wrong inputs on nearly exact grids.
                    used = np.square(share * inputs[0][:n], dtype="f8").sum(0).reshape(scales.shape[1], -1).sum(1)
                    floor = np.square(scales, dtype="f8").sum(0) @ used / 12
                    errors[1, e] = max(errors[1, e], .01 * floor, np.finfo("f4").tiny if errors[0, e] else 0.)
                return e, values[0][:n] * share

    for part in PARTS if c.mixture.gate else PARTS[1:]:
        bank = original.weights[f"{layer}.expert_{part}"]
        table = products.tables[layer][part] if products else None
        if table:
            table.warm()
        needed = selected.keys() | trials.keys() | extra.keys()
        experts = [e for e in getattr(bank, "order", needed) if e < m.experts and e in needed]
        if m.inside:
            experts.extend(range(m.experts, m.experts + m.inside))
            if not file_only:
                weight = original.weights[f"{layer}.{part}"]
                dense = np.split(weight.rows(0, weight.shape[0]), m.inside, axis=int(part == "down"))
        # Agreement adds in expert order even when the checkpoint has another order.
        # With many long texts bound the number of full-width answers waiting for addition.
        step = BATCH if texts and part == "down" else max(1, len(experts))
        for start in range(0, len(experts), step):
            batch = experts[start:start + step]
            waiting = iter(batch)
            done = list(pool.map(project, batch))
            if part == "down":
                for e, y in sorted(done):
                    if y is None:
                        continue
                    tokens = selected[e][0]
                    result[tokens] += y
                    if ranges:
                        total[tokens] += measured.pop(e)
        if table:
            table.release(products.file)
            if part == "up" and not m.gate:
                products.tables[layer]["gate"].release(products.file)
    if ranges:
        ranges.record("routed down", write=total)
    counts = np.bincount(order[:, :m.chosen].ravel(), minlength=m.experts)
    if measure:
        products.activation.record(layer, differences, individual, np.maximum(counts, min(ENOUGH, len(x))))
    errors[0, invalid] = np.inf
    return result, errors, counts

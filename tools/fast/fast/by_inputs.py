"""Rounds a matrix to 4 bits by its inputs: not the numbers of the matrix shall change little, but its products with the inputs of a real text.

Process blocks in descending summed input energy. Round each column in turn and use the input statistics to compensate for its error
in later columns. For each scale candidate, round the whole block and measure the effect of the error on the matrix product.

Factor the regularized input statistics H as R * R^T with R upper triangular. The row error is the squared norm of d * R, where d is the
rounded row minus the original. Entry j depends only on the columns up to j, so each column can be rounded to minimize its entry.
Rows do not depend on each other. With the same blocks the file has the form and the size that any other search gives."""
import mmap
import signal
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, closing, contextmanager, nullcontext
from copy import copy
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from threading import Lock

import numpy as np

from . import expert_inputs, pack, progress, row_limits, spread
from .blocks import finer_block
from .cores import Cores, ahead, several
from .errors import Unusable
from .expert_weights import Bank
from .names import waiting_name
from .quantize import LEAST_COMMON_SCALE
from .quantize import LEAST, LEAST_BLOCK_SCALE, Rounded, as_stored, check_width, finite_rows, rounded, weights_per_scale
from .record import Matrix
from .text_inputs import ENOUGH, RUN, Reading, Sum, projection_groups

# Fractions of the largest adjusted weight magnitude divided by seven, with a floor on the magnitude.
PARTS = np.array([1.0, 0.94, 0.88, 0.82, 0.76, 0.7, 0.64, 0.58, 0.52], "f4")
FITS = 2  # refit attempts, each kept only if it lowers the error
BATCH = 4  # blocks whose losses are passed on together to the columns behind them
ROWS = 512  # rows that a worker takes at once by default
STEP = 8  # use a matrix product to pass the losses of these columns to the rest
STRIP = 96  # three panels, also a multiple of the 12 columns of a full BLAS tile
CLIPS = np.linspace(1.0, 0.3, 29, dtype="f4")
FACTORS = np.array([0.9, 1.0, 1.1], "f4")
# Fraction of the mean diagonal added to each diagonal entry of H: at least, at most.
DOUBT = 0.1, 1.0
PROCESS_ROWS = 4 * ROWS  # a smaller vocabulary seldom pays for starting processes
AT_ONCE = 4  # groups of matrices that are rounded at the same time
TILE = 384  # the same at every thread count: it sets the order of the sums


def lower(tiles):
    return ((i, j) for i in tiles for j in tiles if j.start <= i.start)


def cholesky(a, tiles, each):
    """Replace the lower half of a with its factor. Finish one column of tiles before subtracting its products from the rest."""

    def diagonal(k):
        a[k, k] = np.linalg.cholesky(a[k, k])
        if k.stop < len(a):
            return np.linalg.inv(a[k, k]).T

    def panel(i):
        a[i, k] = a[i, k] @ back

    def behind(pair):
        i, j = pair
        a[i, j] -= a[i, k] @ a[j, k].T

    for at, k in enumerate(tiles):
        back = next(each(diagonal, [k]))
        rest = tiles[at + 1 :]
        list(each(panel, rest))
        list(each(behind, lower(rest)))


def reversed_root(a, tiles, each, root_file):
    """Reverse both axes. The diagonal tiles already have zeros above the diagonal, the tiles above them were never touched."""
    n = len(a)

    def copy(i):
        root[n - i.stop : n - i.start, n - i.stop :] = a[i, : i.stop][::-1, ::-1]

    if root_file is None:
        root = np.zeros((n, n), "f4")
        list(each(copy, tiles))
        return root

    def write(i):
        rows = np.zeros((i.stop - i.start, n), "f4")
        rows[:, n - i.stop :] = a[i, : i.stop][::-1, ::-1]
        rows.tofile(file)

    with root_file.open("wb") as file:
        for i in reversed(tiles):
            next(each(write, [i]))


class Inputs:
    """What the rounding needs to know about the inputs of a group of matrices: the order of the columns, and R."""

    def __init__(self, h, block, doubt, pool=None, root_file=None, half=False, minimum=LEAST_BLOCK_SCALE):
        each = pool.map if pool is not None else map
        self.block, self.half, self.minimum = block, half, minimum
        raised = next(each(self.arrange, [h], [doubt]))
        n, order = len(raised), self.order[::-1]
        tiles = [slice(i, min(i + TILE, n)) for i in range(0, n, TILE)]
        a = np.empty((n, n), "f8")

        def fill(pair):
            i, j = pair
            rows, columns = order[i], order[j]
            a[i, j] = h.part(rows, columns) if isinstance(h, Sum) else h[np.ix_(rows, columns)]
            if i == j:
                np.fill_diagonal(a[i, i], raised[::-1][i])

        list(each(fill, lower(tiles)))
        if isinstance(h, Sum):
            h.half = None
        try:
            cholesky(a, tiles, each)
        except np.linalg.LinAlgError:
            raise Unusable("Could not factor the matrix of input statistics for text rounding. Retry with --rounding plain.") from None
        self.root = reversed_root(a, tiles, each, root_file)

    def arrange(self, h, doubt):
        """Keep the original precision and order when raising the diagonal."""
        return self.arrange_diagonal(h.diagonal(), doubt)

    def arrange_diagonal(self, size, doubt):
        width = self.block or 1
        blocks = np.argsort(-size.reshape(-1, width).sum(1), kind="stable")
        self.blocks, self.order = blocks, (blocks[:, None] * width + np.arange(width)).ravel()
        size = size[self.order]
        size[size <= 0] = 1  # a column that never got an input
        self.size = size
        return size + np.float32(doubt) * size.mean()


def try_scales(w, owed, root, scale, step=STEP):
    """Rounds a block, column by column, with every scale. w and owed are [columns, 1, rows], scale [tries, rows].
    `owed` is what the columns before have left in the entries of this block. Returns codes [columns, tries, rows] and the error of each try."""
    n = len(w)
    strip = STRIP if step == 32 and not n % 32 and scale.shape == (3, 512) and owed.dtype == np.float32 else n
    left = np.empty((n, *scale.shape), owed.dtype)
    codes = np.empty((n + (12 if strip < n else 0), *scale.shape), owed.dtype)
    error, codes_error = np.zeros_like(scale), np.empty_like(scale)
    lost = np.empty((min(n, step), *scale.shape), "f4")
    for a in range(0, n, step):
        z = min(a + step, n)
        if a % strip == 0:
            # Earlier panels left their errors in the space they no longer need.
            # Apply their products in the same order to just this strip.
            end = min(a + strip, n)
            left[a:end] = owed[a:end]
            for i in range(0, a, step):
                # Keep both edges on the original BLAS tile boundaries. Even
                # inside a tile, a shift can change the order of a dot product.
                # Only the strip ending at n may use the short final kernel.
                skip = (a - i - step) % 12
                stop = end if end == n else end + (a - skip - end) % 12
                out = codes[a:stop + skip]
                np.matmul(root[i:i + step, a - skip:stop].T, left[i:i + step].reshape(step, -1), out=out.reshape(len(out), -1))
                left[a:end] += out[skip:skip + end - a]
        for j in range(a, z):
            q = np.divide(left[j], -root[j, j], out=codes[j])
            q += w[j]
            q /= scale
            np.rint(q, out=q)
            q.clip(-8, 7, out=q)
            d = np.multiply(q, scale, out=lost[j - a])
            d -= w[j]
            np.multiply(d, root[j, j], out=codes_error)
            codes_error += left[j]
            codes_error *= codes_error
            error += codes_error
            if j + 1 < z:
                # The columns behind this one have no codes yet. Use their space for the products.
                part = codes[j + 1 : z]
                np.multiply(d, root[j, j + 1 : z, None, None], out=part)
                left[j + 1 : z] += part
        if z < end:
            # Extend to a full tile here too. Only the first end - z rows count.
            stop = end if end == n else end + (z - end) % 12
            np.matmul(root[a:z, z:stop].T, lost.reshape(step, -1), out=codes[z:stop].reshape(stop - z, -1))
            left[z:end] += codes[z:end]
        if end < n:
            left[a:z] = lost
    return codes[:n], error


def round_block(w, owed, root, minimum=LEAST_BLOCK_SCALE):
    """codes [columns, rows] and scales [rows] of a block, w and owed [columns, rows]."""
    rows = np.arange(w.shape[1])
    wanted = np.abs(w - owed / root.diagonal()[:, None]).max(0)
    tried = np.maximum(as_stored(np.maximum(wanted, LEAST) / np.float32(7) * PARTS[:, None]), minimum)
    codes, error = try_scales(w[:, None], owed[:, None], root, tried)
    best = error.argmin(0)
    codes, scale, least = codes[:, best, rows], tried[best, rows], error[best, rows]
    goal = root.T @ w - owed
    for _ in range(FITS):
        seen = root.T @ codes
        size = (seen * seen).sum(0)
        fitted = as_stored(np.where(size > 0, (seen * goal).sum(0) / np.maximum(size, LEAST), scale).astype("f4"))
        fitted = np.maximum(fitted, minimum)
        others, error = try_scales(w[:, None], owed[:, None], root, fitted[None])
        better = error[0] < least
        codes[:, better], scale, least = others[:, 0, better], np.where(better, fitted, scale), np.where(better, error[0], least)
    return codes, scale


def round_rows(w, inputs, taken=None):
    codes, scales = search_rows(w, inputs)
    count = row_limits.protect(w, codes, scales, inputs)
    if taken is not None:
        taken.append(count)
    return codes, scales


def search_rows(w, inputs):
    """codes [rows, columns] as signed bytes and scales [rows, blocks] of some rows of a matrix."""
    # A short BLAS kernel can change the last bit at a rounding tie.
    parts = []
    for start in range(0, len(w), ROWS):
        x = w[start : start + ROWS]
        count = len(x)
        if count < ROWS:
            x = np.pad(x, ((0, ROWS - count), (0, 0)))
        codes, scales = rows_in_order(x, inputs)
        parts.append((codes[:count], scales[:count]))
    if len(parts) == 1:
        return parts[0]
    codes, scales = zip(*parts)
    return np.concatenate(codes), np.concatenate(scales)


def rows_in_order(w, inputs):
    block, root = inputs.block, inputs.root
    if not block:
        return whole_rows(w, inputs)
    w = w[:, inputs.order]
    owed, codes = np.zeros(w.shape, "f4"), np.empty(w.shape, "i1")
    scales = np.empty((len(w), len(inputs.blocks)), "f4")
    step = BATCH * block
    for a in range(0, w.shape[1], step):
        z = min(a + step, w.shape[1])
        lost = np.empty((len(w), z - a), "f4")
        for i in range(a, z, block):
            here, n = slice(i, i + block), i // block
            q, s = round_block(w[:, here].T, owed[:, here].T.copy(), root[here, here], inputs.minimum)
            codes[:, inputs.order[here]], scales[:, inputs.blocks[n]] = q.T, s
            d = lost[:, i - a : i - a + block] = q.T * s[:, None] - w[:, here]
            owed[:, i + block : z] += d @ root[here, i + block : z]
        owed[:, z:] += lost @ root[a:z, z:]
    return codes, scales


def whole_rows(w, inputs):
    """Choose one scale for a row in column order, by the errors in the diagonal and then in the whole product."""
    w = np.ascontiguousarray(w[:, inputs.order].T)
    plain = np.maximum(np.abs(w).max(0) / np.float32(7), LEAST_BLOCK_SCALE)
    best, least = plain, np.full(len(plain), np.inf, "f4")
    d = np.empty_like(w)
    for clip in CLIPS:
        scale = np.maximum(as_stored(plain * clip), inputs.minimum) if inputs.half else np.maximum(plain * clip, LEAST_BLOCK_SCALE)
        np.divide(w, scale, out=d)
        np.clip(np.rint(d, out=d), -8, 7, out=d)
        d *= scale
        d -= w
        d *= d
        loss = inputs.size @ d
        better = loss < least
        best, least = np.where(better, scale, best), np.where(better, loss, least)
    tried = best[None] * FACTORS[:, None]
    tried = np.maximum(as_stored(tried), inputs.minimum) if inputs.half else np.maximum(tried, LEAST_BLOCK_SCALE)
    del d
    owed = np.broadcast_to(np.float32(0), w[:, None].shape)
    codes, error = try_scales(w[:, None], owed, inputs.root, tried, step=32)
    choice, rows = error.argmin(0), np.arange(w.shape[1])
    out = np.empty(w.T.shape, "i1")
    out[:, inputs.order] = codes[:, choice, rows].T
    return out, tried[choice, rows, None]


def some_rows(start, weights, inputs, batch, root_file=None):
    w = finite_rows(weights, start, min(batch, weights.shape[0] - start))
    if root_file is None:
        codes, scales = search_rows(w, inputs)
    else:
        # Map the same factor in every worker. Only the small arrays of column information go through the pool.
        with root_file.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as root:
            inputs.root = np.ndarray((len(inputs.order), len(inputs.order)), "f4", buffer=root)
            try:
                codes, scales = search_rows(w, inputs)
            finally:
                inputs.root = None
    packed = row_limits.pack(codes).view("u1")
    return row_limits.run(w, packed, row_limits.stored_scales(scales, inputs, weights.name), inputs)


def round_matrix(weights, inputs, pool, batch=None, root_file=None):
    """(codes, two values a byte; scales as they are stored) of a whole matrix. `weights` has a shape and rows(start, count)."""
    return next(round_group([weights], inputs, pool, batch, root_file))[:2]


def round_group(weights, inputs, pool, batch=None, root_file=None, *, taken=None, pieces=1, down=False):
    """Keep the workers busy even when several small matrices have the same inputs."""
    batch = batch or ROWS
    some = partial(some_rows, inputs=inputs, batch=batch, root_file=root_file)
    runs = [range(0, w.shape[0], batch) for w in weights]
    parts = iter(pool.map(some, (start for run in runs for start in run), (w for w, run in zip(weights, runs) for _ in run)))
    for run in runs:
        q, s, floors, count = row_limits.finish((next(parts) for _ in run), inputs, pieces, down)
        if taken is not None:
            taken.append(count)
        yield q, s, floors


class Kept(Matrix):
    """A rounded matrix. `stored` are its codes, a part of a file without a name that goes away with the command."""

    bits = 4

    def __init__(self, stored, scales, block, counts):
        self.floor_counts = counts
        self.shape, self.stored, self.found = (len(stored), 2 * stored.shape[1]), stored, scales
        self.block, self.scale_bits = block, 16 if block else 32

    def codes(self, start, count):
        return self.stored[start : start + count].tobytes()

    def scales(self, start, count):
        return self.found[start : start + count].tobytes()


@contextmanager
def own_workers(threads):
    """Python processes for the rounding. Ctrl-C reaches them too, but only this process answers it."""
    with ProcessPoolExecutor(threads, mp_context=get_context("spawn"), initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN)) as jobs:
        try:
            yield jobs
        except BrokenProcessPool:
            raise Unusable("The system ended a process that rounded the weights, often because memory ran out. Try fewer threads.") from None
        except BaseException:
            jobs.shutdown(cancel_futures=True)
            raise


def doubt(inputs, tokens):
    """A wide matrix learns little about each input from a short text, so its numbers are trusted less."""
    least, most = DOUBT
    return min(most, max(least, (4 * inputs / tokens) ** 2))


def need_room(a, original, pieces, groups, head_only):
    """Check scratch space before reading the text."""
    weights = original.weights
    if head_only:
        rows, inputs = weights["head"].shape
        pack.need_room(waiting_name(a.new), rows * inputs // 2 + 4 * inputs**2)
        print(f"text      rounding only the output matrix using {len(pieces)} pieces of {len(pieces[0])} tokens", flush=True)
        return
    size = sum(w.shape[0] * w.shape[1] for w in {id(w): w for w in weights.values()}.values()) // 2
    tokens, inputs = len(pieces) * len(pieces[0]), max(w.shape[1] for w in weights.values())
    _, watch = projection_groups(original)
    uses = Counter(id(w) for name, w in weights.items() if name.rpartition(".")[2] in watch)
    twice = [w.shape[1] for w in {id(w): w for w in weights.values()}.values() if uses[id(w)] > 1]  # layers that run twice: their sums wait for the second time
    sums = sum(2 * width * (width + RUN) for width in twice)
    if any(isinstance(w, Bank) for w in weights.values()):
        # A second round overwrites the same tables. Allow for finer scales in every layer that could need them.
        block = weights_per_scale(a.scales, "expert_gate") or finer_block(original.config)
        m = original.config.mixture
        for name, bank in weights.items():
            if isinstance(bank, Bank):
                rows, width = bank.each
                copies = 2 if not m.gate and name.endswith(".expert_up") else 1
                size += rows * (m.padded - m.experts) * width // 2
                size += copies * 2 * rows * (m.padded + m.inside) * (width // (block or width))
        if not m.gate:
            sums += 4 * m.experts * m.width**2
        h = original.config.hidden
        sums += 4 * h * (min(expert_inputs.LAYERS, len(original.config.expert_layers)) * tokens + 2 * h)
        if any(w.order != sorted(w.order) for name, w in weights.items() if name.endswith(".expert_down")):
            sums += 4 * tokens * h * original.config.mixture.chosen
    path = waiting_name(a.new)
    pack.need_room(path, size + sums + groups * 4 * inputs**2)  # the codes, the sums and some factors; the last two are gone before the new file is written
    pack.need_room(path, 2 * size, 0 if a.no_test else size)
    print(f"text      rounding projection weights using {len(pieces)} pieces of {len(pieces[0])} tokens; the widest matrix has {inputs:,} inputs", flush=True)
    if tokens < ENOUGH * inputs:
        print(f"warning   {tokens:,} tokens are few for a matrix with {inputs:,} inputs: "
              "a file rounded with fewer tokens than inputs can lose the thread in the middle of texts. Give talks with "
              f"{ENOUGH * inputs:,} tokens or more with --text", flush=True)


def layer_of(what, layer, layers, seconds, rounded=None):
    """What is rounded now. The layers that are done show how long the others will take. `rounded`: where some run several times, the passes that are rounded."""
    rounded = rounded or range(layers)
    done = sum(i < layer for i in rounded)
    left = seconds / done * (len(rounded) - done) if done else 0
    return f"rounding {what} of layer {layer + 1} of {layers}" + (f", about {progress.in_words(left)} left for the layers" if left >= 60 else "")


def rounded_by_inputs(original, pieces, pool, folder, tell, scales="32", table=8, timings=None, threads=1, reader=None, output=4, counts=None, *, head_only=False,
                      eight=frozenset(), coarse=None, blocks=None, balance=None, capture=None, taken=None):
    """Round the products by their inputs and keep their codes in `folder` until the new file is written. An output matrix of 8 bits is rounded
    number by number, and so are the matrices in `eight`.

    `reader`: the model that reads the text, where the hidden state of `original` was spread (see spread.py).
    With `head_only` the layers already have their codes. Only the output matrix needs a sum."""
    weights, made, waiting = {name: w for name, w in original.weights.items() if name != "back" and not isinstance(w, Bank)}, {}, {}
    banks, expert_lock, expert_seconds = {}, Lock(), 0.
    if head_only:
        weights = {"head": weights["head"]}
    mixture = None if head_only else original.config.mixture
    packed = set(original.config.expert_layers) if mixture and mixture.inside else set()
    dense = {f"{i}.{part}" for i in packed for part in expert_inputs.PARTS}
    if mixture:
        expert_block = weights_per_scale(scales, "expert_gate")
        for width in (original.config.hidden, original.config.mixture.width):
            check_width(width, expert_block)
    last = {id(w): name for name, w in weights.items() if name != "embed"}  # some models run their layers several times: where a matrix comes last
    roles, _ = projection_groups(original)
    alone = {name: w for name, w in weights.items()
             if name != "embed" and (name.rpartition(".")[2] not in roles or name in eight or name == "head" and output == 8)}
    for name, w in weights.items():
        if name not in dense and name not in alone and (name != "embed" or table == 4):
            check_width(w.shape[1], weights_per_scale(scales, name))
    tokens, cores, began, factor = sum(map(len, pieces)), Cores(threads), time.monotonic(), Lock()
    starts, own = {}, {int(i) for i, dot, _ in (name.partition(".") for name in last.values()) if dot and i.isdigit()}
    # Separate interpreters can run the little steps of the column loop at the same time.
    # A persistent pool of spawned workers also works on systems that cannot fork.
    workers = own_workers(threads) if threads > 1 and weights["head"].shape[0] >= PROCESS_ROWS else nullcontext(pool)

    def whole_sums():
        """Of each group (its layer, its name, its matrices, the sum). Where the layers run twice, the first sum waits for the second."""
        sums_by_layer = {}
        with closing(ahead(reading)) as ready:
            for layer, group, total in ready:
                if layer in packed and group in ("gate up", "down", "experts"):
                    groups = sums_by_layer.setdefault(layer, {})
                    groups[group] = total
                    if len(groups) == 3:
                        del sums_by_layer[layer]
                        routed = groups.pop("experts")
                        yield layer, "experts", groups, routed
                    continue
                if group == "experts":
                    yield layer, group, {}, total
                    continue
                front = "" if layer is None else f"{layer}."
                names = [front + role for role, of in roles.items() if of == group and front + role in weights]
                first = id(weights[names[0]])
                if first in waiting:
                    total.add_saved(sums, waiting[first])
                if last[first] != names[0]:
                    total.save(sums, waiting.setdefault(first, sums.seek(0, 2)))
                elif group == "vkq" and len({weights_per_scale(scales, n) for n in names}) > 1:
                    # Different block widths need different column orders. Share only the sum.
                    for name in names:
                        yield layer, name.split(".")[-1], [name], copy(total)
                else:
                    yield layer, group, names, total

    def turned(total):
        h, total.half = total.whole(), None
        return spread.spread_sums(h, original.config.norm_groups)

    def factored(group, name, total, root_file, size):
        passes = sum(w is weights[name] for other, w in weights.items() if other != "embed")  # more than one where the layers run twice
        amount = doubt(len(total.half), tokens * passes)
        shared = cores.of(pool)
        if reader and group not in spread.BEHIND:  # what goes into o and down is the same as before
            total = next(shared.map(turned, [total]))
        # The caller waits for the tiles without holding a core, even when there is only one.
        if name not in dense:
            return Inputs(total, weights_per_scale(scales, name), amount, shared, root_file)
        # Factor all columns together. Even with row scales each down piece has its own scale.
        block = size or (mixture.width if group == "down" and mixture.inside > 1 else 0)
        least = LEAST_COMMON_SCALE if not mixture.gate and group == "gate up" else LEAST_BLOCK_SCALE
        # The factoring takes the sum with it. A layer whose experts may need finer scales comes here a second time.
        return Inputs(copy(total) if blocks is not None and not size else total, block, amount, shared, root_file, half=True, minimum=least)

    def place(what, layer):
        starts.setdefault(layer, time.monotonic())
        return layer_of(what, layer, original.config.layers, starts[layer] - min(starts.values()), own)

    def round_matrices(layer, group, names, total, size=None):
        sources = [weights[name] for name in names]
        root_file = Path(scratch) / f"root.{layer}.{group}" if jobs is not pool else None
        with factor:  # one at a time: it takes several times the memory of the sum
            tell(place(group, layer) if layer is not None else "rounding the matrix that gives the scores")
            inputs = factored(group, names[0], total, root_file, size)
        changed = []
        pieces = mixture.inside if names[0] in dense else 1
        products = list(round_group(sources, inputs, cores.of(jobs), root_file=root_file, taken=changed, pieces=pieces, down=group == "down"))
        if root_file is not None:
            root_file.unlink()
        return names, inputs.block, products, Counter({name: n for name, n in zip(names, changed) if n})

    def release_layer(kind, error, traceback):
        if error is not None and not cores.unwanted.is_set():
            def first_failure(kind, later, traceback):
                if isinstance(later, Exception) and later is not error:
                    raise error from None
            errors.push(first_failure)
            cores.unwanted.set()
        reading.room.release()
    def round_one(found):
        nonlocal expert_seconds
        layer, group, names, total = found
        if group != "experts":
            return round_matrices(*found)
        with expert_lock, ExitStack() as done:  # only one layer of packed tables in memory
            done.push(release_layer)
            began = time.monotonic()

            changed = Counter()

            def pieces(size):
                changed.clear()
                made = {}
                for key, saved in names.items():
                    roles = [f"{layer}.{part}" for part in key.split() if f"{layer}.{part}" in weights]
                    _, _, parts, rows = round_matrices(layer, key, roles, saved, size)
                    changed.update(rows)
                    made.update(zip(roles, parts, strict=True))
                return made

            size = dict(mixture.blocks).get(layer, expert_block)
            finer = finer_block(original.config) if blocks is not None and not size else None
            ready = {size: pieces(size)}
            name = place("the experts", layer)
            tell(name)
            banks.update(expert_inputs.rounded(*total, size, cores.of(jobs), threads, expert_file, lambda size: ready.pop(size, None) or pieces(size),
                                               lambda place: tell(f"{name}: {place}"), finer, coarse, changed))
            if blocks is not None and total[0].block != expert_block:
                blocks[layer] = total[0].block
            names.clear()
            expert_seconds += time.monotonic() - began
        return (), None, (), changed

    def stop():
        cores.unwanted.set()
        if jobs is not pool:
            jobs.shutdown(wait=False, cancel_futures=True)

    with (
        spread.Writes.in_use(), tempfile.TemporaryDirectory(dir=folder) as scratch, tempfile.TemporaryFile(dir=folder) as file, tempfile.TemporaryFile(dir=folder) as sums,
        (tempfile.TemporaryFile(dir=folder) if mixture else nullcontext()) as expert_file, workers as jobs, ExitStack() as errors,
    ):  # fmt: skip
        reading = Reading(reader or original, pieces, cores.of(pool), tell, output == 4, max(8, threads), scratch, threads, head_only, eight)
        if balance:
            reading.observe = balance.observe
        reading.capture = capture
        with closing(whole_sums()) as found, closing(several(found, round_one, AT_ONCE if threads > 1 else 1, stop)) as groups:
            for names, width, products, changed in groups:
                if taken is not None:
                    taken.update(changed)
                for name, (codes, scales_found, floors) in zip(names, products, strict=True):
                    made[id(weights[name])] = file.tell(), codes.shape, scales_found, width, floors
                    codes.tofile(file)
        if banks:
            expert_file.flush()
            banks = expert_inputs.tables(banks, np.memmap(expert_file, "u1", "r"))
            if counts is not None:
                counts.extend(reading.counts)
        file.flush()
        stored = np.memmap(file, "u1", "r")
    if timings is not None:
        ended = time.monotonic()  # most matrices are rounded while the text is read; this tells how long the last ones took behind it
        timings.update(reading_text=round(reading.ended - began, 1), rounding_matrices=round(ended - reading.ended, 1),
                       decoder=round(reading.forward_seconds, 1), input_sums=round(reading.sum_seconds, 1))
        if banks:
            timings.update(reading_experts=round(reading.expert_seconds, 3), rounding_experts=round(expert_seconds, 3))
    made = {key: Kept(stored[at : at + shape[0] * shape[1]].reshape(shape), found, block, floors) for key, (at, shape, found, block, floors) in made.items()}
    return assembled(original, weights, made, alone, dense, banks, pool, scales, table, output, head_only, eight)


def assembled(original, weights, made, alone, dense, banks, pool, scales, table, output, head_only, eight=frozenset()):
    """Add the tables and the few projections rounded without a sum."""
    if head_only:
        head = made[id(weights["head"])]
        return {"head": head, "embed": head} if table == 4 and original.weights["head"] is original.weights["embed"] else {"head": head}
    embed = weights["embed"]
    token_table = made[id(embed)] if table == 4 and embed is weights["head"] else Rounded(embed, table, pool, weights_per_scale(scales, "embed") if table == 4 else 0, "error", LEAST_BLOCK_SCALE)
    back = {"back": Rounded(original.weights["back"], 8, pool, least=LEAST_BLOCK_SCALE)} if original.config.back else {}
    others = dict(rounded(alone, 4, pool, output=output, eight=eight, mixture=original.config.mixture))
    if table == output == 8 and embed is weights["head"]:
        others["head"] = token_table
    return {name: token_table if name == "embed" else others[name] if name in others else made[id(w)] for name, w in weights.items() if name not in dense} | back | banks

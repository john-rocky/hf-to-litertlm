"""Where the tokens of a picture stand, told by four more numbers behind the vector of every token.

A runtime counts the tokens of a talk one by one. Qwen 3.5 and its relatives turn the heads of a picture's tokens by three positions instead, a
time, a row and a column, and behind a picture they go on as if it had taken fewer tokens than it did. What makes the vectors of a picture
knows all of that. So a prompt graph takes one or four vectors and four numbers per token, and the last four of a token are

    u           its number among the tokens of its picture, from 0
    down, right its row and its column, counted from the first token of the picture
    fewer       on the last token of a picture: how many positions fewer than tokens the picture takes; 0 on all others

All four are 0 in a text. With `gone`, the sum of `fewer` over the tokens that this one sees, its own number included, it stands at

    time = position - gone - (u - fewer),    row = time + down,    column = time + right

The sum needs a memory from call to call. It is a cache like those of the layers, one more behind the last layer, with one head of four numbers:
the runtime keeps it, and the mask hides what an earlier talk left there. A running total would have to be a state that only a few operators
of a GPU may write in place. Whole numbers above 2,048 get lost where a GPU computes in 16 bits, so the cache holds `fewer` in two parts, a
multiple of 16 and the rest, and everything that counts tokens is in 32-bit whole numbers.

    known(c)                 raises a ValueError for a decoder that can not have this
    begin(call, vectors)     the inputs, the cache and the positions of one graph; returns the vectors of the tokens alone
    Trial(c, ...)            numbers for the proof: four for each token, what the cache holds before, and by which angles the heads turn
    apart(flow), sections(signature)     the small cache and the shares of the three positions, read out of a finished file
"""
import re

import numpy as np

from . import convolutions
from .errors import Refused
from .graph import INT32, OP
from .operators import cache_update, own_frequencies, runtime_bmm, turned_width
from .precision import LARGEST
from .rotation import waves

COLUMNS = 4  # numbers behind the vector of a token
PART = 16  # the cache holds a multiple of this, and a rest below it
STILL = 1.0, 0.0, 0.0, 0.0  # cosine and sine for the numbers of a head that no position turns


def width(c):
    """Numbers of a token in the input `embeddings`."""
    if c.places and c.vectors_between:
        return 4*c.hidden + COLUMNS
    return c.input_width or c.hidden + COLUMNS * bool(c.places)


def cache_heads(cache, c):
    """(heads, numbers of a head) of the cache [1, J, C, D] or [1, J, D, C]: one head of four numbers in the small one."""
    if getattr(c, "dash", False) and cache.shape in ((1, 1, c.cache, c.head_dim), (1, 1, c.head_dim, c.cache)):
        return 1, c.head_dim
    return (1, COLUMNS) if c.place_ports and cache.shape in ((1, 1, c.cache, COLUMNS), (1, 1, COLUMNS, c.cache)) else (c.kv_heads, c.head_dim)


def numbers(flow, c):
    """The values of a graph that hold numbers of the hidden state or of a layer's cache. What it makes of the four columns and of the small
    cache alone are positions: there a trial uses whole numbers of their real size, so the comparison number by number shows all of it."""
    if "tokens" in flow.inputs:
        vectors = [flow.inputs["tokens"]]
    else:
        cuts = [s for s in flow.readers[flow.inputs["embeddings"]] if s.kind == "SLICE"]
        first = [s for s in cuts if not flow.values(s.inputs[1]).any()]
        vectors = [s.outputs[0] for s in cuts if flow.tensors[s.outputs[0]].shape[-1] == c.hidden]
        if len(first) != 1 or first[0].outputs[0] not in vectors:
            raise Refused("The prompt graphs do not cut the vector of a token out of the front of their input.")
    caches = [x for name, x in flow.inputs.items() if name.startswith("kv_cache_") and name not in c.place_ports]
    return flow.forward(vectors + caches)[2]


def axes(c):
    """Choose time, row or column for each pair. Qwen2 groups pairs by axis.
    Later models interleave the axes and give any remaining pairs to time."""
    if c.consecutive_places:
        return np.repeat(np.arange(3), c.places)
    count = np.count_nonzero(own_frequencies(c))
    return np.array([i % 3 if i // 3 < c.places[i % 3] else 0 for i in range(count)])


# The graph


def known(c):
    if c.places and (c.prefill_input != "embeddings" or c.tables):
        raise ValueError("picture positions need prompt vectors and the decoder's own rotary frequencies")


def extra(call, layer):
    """The token table fills these columns with zeros for text."""
    d = call.c.hidden
    return call.g.slice(call.inputs["embeddings"], [0, 0, (layer + 1)*d], [1, call.t, d])


def begin(call, vectors):
    """Only prompts carry pictures. A reply uses the word vector and clears its slot in the position cache."""
    g, c, t = call.g, call.c, call.t
    if not c.places:
        if c.place_ports:
            from .ocr_window import mark
            mark(call)
        return vectors
    line, four = [1, 1, t, 1], [1, 1, t, COLUMNS]
    if not call.told:
        if "embeddings" in call.inputs:
            vectors = g.slice(vectors, [0, 0, 0], [1, t, c.hidden])
        h = vectors
        if c.cache <= LARGEST:
            told = g.op(OP.MUL, [g.cast(g.reshape(call.input_pos, line)), g.constant([0] * COLUMNS, [1, 1, 1, COLUMNS])], four)
        else:
            zeros = g.constant([0] * COLUMNS, [1, 1, 1, COLUMNS], INT32)
            told = g.cast(g.op(OP.MUL, [g.reshape(call.input_pos, line), zeros], four, INT32))
        parts = g.multiply(told, g.number(PART))
    else:
        h = g.slice(vectors, [0, 0, 0], [1, t, c.hidden])
        call.real = convolutions.real_tokens(g, call.mask, t)
        # Rows behind the real tokens may still hold the numbers of an earlier picture.
        if c.vectors_between:
            tail = g.slice(vectors, [0, 0, width(c) - COLUMNS], [1, t, COLUMNS])
            told = g.reshape(g.multiply(tail, call.real[0]), four)
        else:
            told = g.reshape(g.multiply(g.slice(vectors, [0, 0, c.hidden], [1, t, COLUMNS]), call.real[0]), four)
        u, down, right, fewer = (g.slice(told, [0, 0, 0, i], line) for i in range(COLUMNS))
        whole = g.multiply(g.each(OP.FLOOR, g.multiply(fewer, g.number(1 / PART))), g.number(PART))
        in_column = lambda x, i: g.op(OP.MUL, [x, g.constant(np.eye(COLUMNS)[i], [1, 1, 1, COLUMNS])], four)
        parts = g.add(in_column(whole, 0), in_column(g.subtract(fewer, whole), 1))
    gone = summed(call, told, parts)
    place = g.reshape(call.input_pos, line)
    for i in (0, 1):
        place = g.subtract(place, g.cast(g.slice(gone, [0, 0, 0, i], line), INT32))
    if not call.told:
        call.positions = g.reshape(place, [1, t])
        return h
    time = g.subtract(place, g.cast(g.subtract(u, fewer), INT32))
    three = g.concat([time, *(g.add(time, g.cast(x, INT32)) for x in (down, right))], 3)
    call.waves[True] = factors(call, g.reshape(three, [3 * t]))
    return h


def summed(call, told, parts):
    """Update the small cache. Sum the four markers of each key or the visible values in each column."""
    g, c = call.g, call.c
    k_port, v_port = c.place_ports
    if call.form.cache != "operator":
        raise ValueError("a graph that is told where a picture's tokens stand needs the operator of the cache")
    k_cache = call.port(k_port, [1, 1, c.cache, COLUMNS])
    v_cache = call.port(v_port, [1, 1, COLUMNS, c.cache])
    call.starts = call.first_places(False)
    k, v = cache_update(g, told, parts, call.live, k_cache, v_cache, *call.starts, padded=call.padded_cache)
    call.result(k_port, k)
    call.result(v_port, v)
    if not c.places:
        return runtime_bmm(g, told, k, call.live, values=False) if call.decode else None
    if g.types[call.mask] == INT32 or call.form.mask != "bool":
        raise ValueError("a graph that is told where a picture's tokens stand needs a mask of yes and no")
    return runtime_bmm(g, g.cast(call.mask), v, call.live, values=True)


def factors(call, places):
    """Cosine and sine [1, 1, T, n] for the n numbers of a head that turn, from the three positions of every token, [3 T]. They are looked up: 16 bits
    hold neither the position nor the angle. Both halves of the n have the same, and a pair without a frequency gets 1 and 0."""
    g, c, t = call.g, call.c, call.t
    turned = own_frequencies(c)[: len(axis := axes(c))]
    n, rows = len(turned), c.cache + c.cache % 2
    cosine, sine = waves(turned, rows, c.rope_gain, rounded=True)
    table = np.concatenate([cosine, sine, np.tile(STILL, (rows, 1))], 1)
    found = g.op(OP.EMBEDDING_LOOKUP, [places, g.constant(table, table.shape)], [3 * t, table.shape[1]])
    found = g.reshape(found, [1, 1, t, 3 * table.shape[1]])
    pairs, half = np.arange(n) + axis * table.shape[1], turned_width(c, stretched=True) // 2
    column = lambda first, rest: np.tile(np.r_[pairs + first, np.full(half - n, 2 * n + rest)], 2)
    return tuple(g.gather(found, g.integers(column(*x)), 3) for x in ((0, 0), (n, 1)))


# A finished file


def apart(flow):
    """Whether a graph has the small cache. Its ports are then taken out of `flow`, which goes on with the caches of the layers. No layer has heads of
    four numbers: a GPU turns a head in groups of eight."""
    small = [x for name, x in flow.inputs.items() if re.fullmatch(r"kv_cache_[kv]_\d+", name) and flow.tensors[x].shape[:2] == (1, 1) and COLUMNS in flow.tensors[x].shape[2:]]
    names = {name for name, x in flow.inputs.items() if x in small}
    if names and len(names) != 2:
        raise Refused("The cache that counts the tokens of pictures needs one port for its keys and one for its values.")
    flow.inputs = {name: x for name, x in flow.inputs.items() if name not in names}
    flow.outputs = {x: name for x, name in flow.outputs.items() if name not in names}
    return bool(names)


def with_counter(prompt, decode, c):
    from dataclasses import replace
    from .ocr_window import Unlimited

    if c.expert_layers and not c.decode_causal and not c.window:
        key = decode.outputs.get(f"kv_cache_k_{c.layers}")
        if key and any(o.kind == "odml.runtime_bmm" and o.inputs[1] is key for o in decode.graph.operators):
            return Unlimited(**vars(c))
    c = replace(c, **settings(prompt, c))
    if "embeddings" in decode.inputs and decode.inputs["embeddings"].shape != (1, 1, width(c)):
        raise Refused("The reply must take a word row as wide as the picture rows.")
    return c


def settings(signature, c):
    """The prompt width distinguishes DeepStack from a single vector with places."""
    vectors = signature.inputs.get("embeddings")
    if vectors is None or vectors.shape[-1] not in (c.hidden + COLUMNS, 4*c.hidden + COLUMNS):
        raise Refused("Check the width of the picture rows in the prompt graph.")
    wide = vectors.shape[-1]
    layers = tuple(range(min(3, c.layers))) if wide == 4*c.hidden + COLUMNS else ()
    axis = position_axes(signature)
    sizes = sections_of(axis)
    consecutive = all(sizes) and np.array_equal(axis, np.repeat(np.arange(3), sizes))
    return dict(places=sizes, vectors_between=layers, consecutive_places=consecutive)


def sections(signature):
    """How many pairs of a head turn by the time, by the row and by the column, from the columns that a prompt takes out of its three rows of the table."""
    return sections_of(position_axes(signature))


def sections_of(axis):
    return tuple(int(np.count_nonzero(axis == i)) for i in range(3))


def position_axes(signature):
    ops = signature.graph.operators
    tables = {o.outputs[0]: o.inputs[1].shape[1] for o in ops if o.kind == "EMBEDDING_LOOKUP" and o.inputs[1].place}
    rows = {o.outputs[0]: tables[o.inputs[0]] for o in ops if o.kind == "RESHAPE" and o.inputs[0] in tables}
    for o in ops:
        if o.kind == "GATHER" and o.inputs[0] in rows:
            wide, count = rows[o.inputs[0]], (rows[o.inputs[0]] - len(STILL)) // 2
            taken = o.inputs[1].values().reshape(2, -1)[0]
            axis = (taken // wide)[taken % wide < count]
            return axis
    raise Refused("The prompt graphs do not look up the places of a picture's tokens as this tool writes it.")


# The proof


class Trial:
    """Four numbers for each token of a trial, at `positions`, that a real picture could bring: no position falls below 0 or behind the last row of the
    table. `allowed` [T, C] says which slots a token sees; the tokens are written into `slots`. `answers`: how many of the last tokens an
    answer graph reads, which gets no numbers. `draw`: another word gives other numbers."""

    def __init__(self, c, positions, slots, allowed, answers=0, draw=""):
        self.c, self.slots = c, slots
        count, draw = len(positions), np.random.default_rng([len(positions) + int(positions[0]), *draw.encode()])
        prompt = count - answers
        # What pictures in the slots before have taken off, and those of this call. Together they stay below the first position.
        self.held = np.zeros((c.cache, 2), "i8")
        others = np.setdiff1d(np.arange(c.cache), slots)
        room = int(positions[0])
        for part, size in ((0, PART), (1, 1)):
            for at in draw.permutation(others)[:5]:
                n = int(draw.integers(0, min(room // (2 * size), 40 if part == 0 else PART - 1) + 1))
                self.held[at, part] = n * size
                room -= n * size
        fewer = np.zeros(count, "i8")
        for i in draw.permutation(prompt)[: max(1, prompt // 4)]:
            fewer[i] = n = int(draw.integers(0, min(room, 330) + 1))
            room -= n
        self.fewer = fewer
        now = self.held.copy()
        now[slots] = np.stack([fewer // PART * PART, fewer % PART], 1)
        gone = np.array([now[seen].sum() for seen in allowed])
        place = positions - gone
        self.u = np.r_[[int(draw.integers(0, min(p + f, 340) + 1)) for p, f in zip(place[:prompt], fewer[:prompt])], [0] * answers].astype("i8")
        time = place - self.u + fewer
        last = c.cache + c.cache % 2 - 1
        beside = lambda: np.r_[[int(draw.integers(0, min(max(last - p, 0), 40) + 1)) for p in time[:prompt]], [0] * answers].astype("i8")
        self.down, self.right = beside(), beside()
        self.places = np.stack([time, time + self.down, time + self.right])
        self.seen = allowed.any(1)
        self.answers = answers
        self.extra = np.empty((count, 0))
        if c.vectors_between:
            self.extra = draw.normal(0, .03, (count, 3*c.hidden))
            if not answers:
                self.extra[1:prompt:3] = 0
            self.extra[prompt:] = 0
        if self.places.min() < 0:
            raise AssertionError("the trial takes a token in front of the first position")

    @property
    def rows(self):
        """[T, 4], as they lie behind the vectors."""
        return np.stack([self.u, self.down, self.right, self.fewer], 1).astype("f8")

    def pictures(self):
        """A causal prompt with a picture at each end when there is room."""
        n = len(self.slots) - self.answers
        images = [(0, 2, 2)] if n >= 4 else [(0, 1, n)]
        if n >= 6:
            last = min(3, n - 5)
            images.append((n - last, last, 1))
        self.held.fill(0)
        self.u, self.down, self.right, self.fewer = np.zeros((4, len(self.slots)), "i8")
        self.places[:] = self.slots
        word = np.ones(len(self.slots), bool)
        for start, height, width in images:
            count = height * width
            end = start + count
            rows = slice(start, end)
            word[rows] = False
            self.u[rows] = np.arange(count)
            self.down[rows], self.right[rows] = np.indices((height, width)).reshape(2, -1)
            self.fewer[end - 1] = count - max(height, width)
            base = self.places[0, start]
            self.places[:, rows] = base
            self.places[1, rows] += self.down[rows]
            self.places[2, rows] += self.right[rows]
            self.places[:, end:] = base + max(height, width) + np.arange(len(self.slots) - end)
        self.extra[word] = 0

    def inputs(self, vectors):
        return np.hstack([vectors, self.extra, self.rows])

    def reference(self):
        between = dict(enumerate(np.hsplit(self.extra, 3))) if self.extra.size else None
        return dict(given=self.turn(), between=between)

    def turn(self):
        """Cosine and sine [T, pairs] of every token. A prompt looks up numbers of 32 bits, an answer computes them."""
        c = self.c
        row = np.zeros(turned_width(c, stretched=True) // 2)
        # Read consecutive sections directly so an interleaved graph cannot certify itself.
        axis = np.concatenate([np.full(n, i, "i8") for i, n in enumerate(c.places)]) if c.consecutive_places else axes(c)
        row[: len(axis)] = np.asarray(own_frequencies(c)[: len(axis)], "f4")
        axis = np.r_[axis, np.zeros(len(row) - len(axis), "i8")]
        angle = self.places[axis].T * row
        found = [f(angle.astype("f4").astype("f8")) * c.rope_gain for f in (np.cos, np.sin)]
        still = row == 0
        found[0][:, still], found[1][:, still] = 1.0, 0.0
        exact = [f(angle) for f in (np.cos, np.sin)]
        prompt = len(angle) - self.answers
        return tuple(np.concatenate([a[:prompt].astype("f4").astype("f8"), b[prompt:]]) for a, b in zip(found, exact))

    def before(self, name):
        """What the cache holds before, [1, 1, C, 4] or [1, 1, 4, C]."""
        k_port, _ = self.c.place_ports
        rows = np.zeros((self.c.cache, COLUMNS))
        if name == k_port:
            rows[:] = np.arange(self.c.cache)[:, None] % 7
            return rows[None, None]
        rows[:, :2] = self.held
        return rows.T[None, None]

    def behind(self, name, count=None):
        """What it holds behind the first `count` tokens."""
        k_port, _ = self.c.place_ports
        found = self.before(name)[0, 0]
        found = found if name == k_port else found.T
        at = slice(count)
        new = self.rows if name == k_port else np.stack([self.fewer // PART * PART, self.fewer % PART, 0 * self.fewer, 0 * self.fewer], 1)
        found[self.slots[at]] = new[at]
        return found[None, None] if name == k_port else found.T[None, None]
